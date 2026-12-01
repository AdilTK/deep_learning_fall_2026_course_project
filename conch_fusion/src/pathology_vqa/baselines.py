"""Train and evaluate the text-only and global CONCH candidate-ranking heads."""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .datasets import normalize_answer
from .encoder import CONCH_SHA256, FeatureStore, FrozenEncoder, square_image
from .fusion import stream_seed
from .fusion_training import device_for, inventory, load_rows, save_selected
from .tokenize import canonicalize_text

MODELS = {"text": "T0", "global": "G1"}


class CandidateRanker(nn.Module):
    """Score candidates with a question and an optional global image embedding."""

    def __init__(
        self, kind: str, seed: int = 0, hidden_dim: int = 256, dropout: float = 0.2
    ) -> None:
        super().__init__()
        if kind not in MODELS:
            raise ValueError(f"Unknown baseline: {kind}")
        self.kind = kind

        def init(name: str, build: Callable[[], nn.Module]) -> nn.Module:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(stream_seed(seed, f"init:{name}"))
                return build()

        def projector() -> nn.Module:
            return nn.Sequential(nn.Linear(512, hidden_dim), nn.LayerNorm(hidden_dim))

        self.question_projection = init("question_projection", projector)
        self.answer_projection = init("answer_projection", projector)
        if kind == "global":
            self.image_projection = init("image_projection", projector)
            self.value = init("value", lambda: nn.Linear(hidden_dim, hidden_dim))
            self.output = init("output", lambda: nn.Linear(hidden_dim, hidden_dim))
            self.pool_norm = nn.LayerNorm(hidden_dim)
        self.scorer = init(
            "scorer",
            lambda: nn.Sequential(
                nn.Linear(5 * hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            ),
        )

    def forward(
        self,
        questions: Tensor,
        images: Tensor | None,
        candidates: Tensor,
        mask: Tensor | None = None,
        chunk: int = 256,
        *,
        projected: bool = False,
    ) -> Tensor:
        q = self.question_projection(questions)
        if self.kind == "text":
            z = torch.zeros_like(q)
        else:
            if images is None:
                raise ValueError("The global head needs one image per question")
            z = self.pool_norm(self.output(self.value(self.image_projection(images))))
        logits = []
        for part in candidates.split(chunk, dim=-2):
            a = part if projected else self.answer_projection(part)
            a = a.expand(len(q), -1, -1)
            image = z[:, None, :].expand_as(a)
            question = q[:, None, :].expand_as(a)
            features = torch.cat((image, question, a, image * a, question * a), dim=-1)
            logits.append(self.scorer(features).squeeze(-1))
        scores = torch.cat(logits, dim=1)
        return scores if mask is None else scores.masked_fill(~mask, -torch.inf)


class PooledInputs:
    """Keep one CPU vector per distinct image or text and reuse the on-device vocabulary."""

    def __init__(
        self,
        rows: list[dict],
        answers: list[str],
        kind: str,
        args: argparse.Namespace,
        device: torch.device,
    ) -> None:
        self.device = device
        self.lookup = {word: i for i, word in enumerate(answers)}
        options = (o for row in rows for o in row.get("option_bodies") or [])
        texts = dict.fromkeys(
            canonicalize_text(t) for t in ([r["question"] for r in rows] + list(options) + answers)
        )
        images = {r["image_sha256"]: r["image"] for r in rows} if kind == "global" else {}
        self.text: dict[str, Tensor] = {}
        self.images: dict[str, Tensor] = {}
        encoder = None

        def get_encoder() -> FrozenEncoder:
            nonlocal encoder
            if encoder is None:
                encoder = FrozenEncoder(args.encoder, device)
            return encoder

        root = (args.data_dir / args.dataset).resolve()
        with closing(FeatureStore(args.cache_dir)) as store:
            missing = []
            for text in texts:
                for key in ("option", "question"):
                    if store.contains(key, text):
                        self.text[text] = store.get(key, text)[0]
                        break
                else:
                    missing.append(text)
            for start in range(0, len(missing), 32):
                keys = missing[start : start + 32]
                vectors = get_encoder().texts(keys, keep_tokens=False)
                store.put_many("option", keys, vectors)
                self.text.update((k, v[0]) for k, v in zip(keys, vectors, strict=True))
            for key, filename in images.items():
                if store.contains("image_global", key):
                    self.images[key] = store.get("image_global", key)[0]
                elif store.contains("image", key):
                    self.images[key] = store.get("image", key)[0]
                else:
                    path = (root / filename).resolve()
                    if not path.is_relative_to(root):
                        raise ValueError(f"Image is outside the dataset: {filename}")
                    raw = path.read_bytes()
                    if hashlib.sha256(raw).hexdigest() != key:
                        raise ValueError(f"Incorrect image checksum: {filename}")
                    conch = get_encoder()
                    pixels = conch.preprocess(square_image(raw)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        vector = conch.model.encode_image(
                            pixels, proj_contrast=True, normalize=True
                        )[0].cpu()
                    store.put_many("image_global", [key], [(vector, None)])
                    self.images[key] = vector
        self.candidates = (
            torch.stack([self.text[a] for a in answers]).to(device) if answers else None
        )

    def batch(
        self, rows: list[dict]
    ) -> tuple[Tensor, Tensor | None, Tensor, Tensor | None, Tensor]:
        q = torch.stack([self.text[canonicalize_text(r["question"])] for r in rows]).to(self.device)
        image = (
            torch.stack([self.images[r["image_sha256"]] for r in rows]).to(self.device)
            if self.images
            else None
        )
        if self.candidates is not None:
            labels = [self.lookup.get(normalize_answer(r["answer"]), -1) for r in rows]
            candidates, mask = self.candidates, None
        else:
            groups = [
                torch.stack([self.text[canonicalize_text(o)] for o in r["option_bodies"]])
                for r in rows
            ]
            labels = [r["answer_index"] for r in rows]
            if any(
                not 0 <= label < len(group) for label, group in zip(labels, groups, strict=True)
            ):
                raise ValueError("Invalid target option index")
            candidates = pad_sequence(groups, batch_first=True).to(self.device)
            counts = torch.tensor([len(group) for group in groups], device=self.device)
            mask = torch.arange(candidates.shape[1], device=self.device)[None, :] < counts[:, None]
        return q, image, candidates, mask, torch.tensor(labels, device=self.device)


@torch.inference_mode()
def evaluate(
    model: CandidateRanker, data: PooledInputs, rows: list[dict], settings: dict
) -> tuple[dict, list[dict]]:
    """Rank all permitted answers and include uncovered PathVQA questions in the denominator."""
    model.eval()
    projected = model.answer_projection(data.candidates) if data.candidates is not None else None
    predictions = []
    micro = settings["microbatch"]
    for start in range(0, len(rows), micro):
        group = rows[start : start + micro]
        q, image, options, mask, target = data.batch(group)
        scores = model(
            q,
            image,
            projected if projected is not None else options,
            mask,
            settings["candidate_chunk"],
            projected=projected is not None,
        )
        if not torch.isfinite(scores if mask is None else scores[mask]).all():
            raise FloatingPointError("Nonfinite candidate scores")
        for row, predicted, expected in zip(
            group, scores.argmax(1).tolist(), target.tolist(), strict=True
        ):
            predictions.append(
                {
                    "id": row["id"],
                    "predicted_index": predicted,
                    "target_index": expected,
                    "correct": predicted == expected,
                }
            )
    correct = sum(p["correct"] for p in predictions)
    return {"correct": correct, "total": len(rows), "accuracy": correct / len(rows)}, predictions


def train(args: argparse.Namespace, config: dict, run: Path, device: torch.device) -> None:
    training, validation = [
        load_rows(args.data_dir, args.dataset, split) for split in ("train", "validation")
    ]
    if {r["id"] for r in training} & {r["id"] for r in validation}:
        raise ValueError("Train and validation IDs overlap")
    checkpoint, log_path = run / "best.pt", run / "train_log.jsonl"
    if checkpoint.exists() or log_path.exists():
        raise FileExistsError(f"Training outputs exist in {run}; choose a new --run-dir")
    answers = inventory(training) if args.dataset == "pathvqa" else []
    inputs = PooledInputs(training + validation, answers, args.model, args, device)
    seed = config["seed"]
    torch.manual_seed(stream_seed(seed, "dropout"))
    rng = torch.Generator().manual_seed(stream_seed(seed, "data_order"))
    model = CandidateRanker(args.model, seed, config["hidden_dim"], config["dropout"]).to(device)
    groups = [
        {"params": [p for p in model.parameters() if p.ndim == ndim], "weight_decay": decay}
        for ndim, decay in [(2, config["matrix_weight_decay"]), (1, 0.0)]
    ]
    optimizer = torch.optim.AdamW(groups, lr=config["learning_rate"], foreach=False, fused=False)
    effective, micro = config["effective_batch"], config["microbatch"]
    best, selected = -1, 0
    with log_path.open("x", encoding="utf-8") as log:
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            order = torch.randperm(len(training), generator=rng).tolist()
            losses = 0.0
            for start in range(0, len(order), effective):
                batch = order[start : start + effective]
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(batch), micro):
                    q, image, opts, mask, target = inputs.batch(
                        [training[i] for i in batch[offset : offset + micro]]
                    )
                    scores = model(q, image, opts, mask, config["candidate_chunk"])
                    loss = F.cross_entropy(scores, target, reduction="sum")
                    (loss / len(batch)).backward()
                    losses += loss.detach().item()
                nn.utils.clip_grad_norm_(
                    model.parameters(), config["gradient_clip_norm"], error_if_nonfinite=True
                )
                optimizer.step()
            metrics, _ = evaluate(model, inputs, validation, config)
            if metrics["correct"] > best:
                best, selected = metrics["correct"], epoch
                save_selected(
                    checkpoint,
                    {
                        "format": "conch-baseline-v1",
                        "model": model.state_dict(),
                        "kind": args.model,
                        "dataset": args.dataset,
                        "answers": answers,
                        "encoder_sha256": CONCH_SHA256,
                        "config": config,
                        "epoch": epoch,
                    },
                )
            record = {
                "epoch": epoch,
                "train_loss": losses / len(training),
                "validation": metrics,
                "selected_epoch": selected,
            }
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            print(f"Epoch {epoch}: validation {metrics['correct']}/{metrics['total']}", flush=True)
            if epoch - selected >= config["patience"]:
                break


def load_model(args: argparse.Namespace, run: Path) -> tuple[CandidateRanker, list[str], int]:
    path = args.checkpoint or run / "best.pt"
    rid = f"{'P' if args.dataset == 'pathvqa' else 'M'}-{MODELS[args.model]}-s0"
    manifest = Path(__file__).resolve().parents[2] / "checkpoints/manifest.json"
    records = json.loads(manifest.read_text())["baseline_checkpoints"]
    digest = next(r["sha256"] for r in records if r["run"] == rid)
    with path.open("rb") as stream:
        original = hashlib.file_digest(stream, "sha256").hexdigest() == digest
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=not original)
    if original:
        meta = state["model_config"]
        if meta["architecture"] != MODELS[args.model] or state["config"]["experiment_id"] != rid:
            raise ValueError("Archived baseline differs from the requested run")
        answers = []
        if args.dataset == "pathvqa":
            training = load_rows(args.data_dir, args.dataset, "train")
            answers = inventory(training)
            counts = Counter(normalize_answer(r["answer"]) for r in training)
            vocab = {
                "normalization": "em_v1",
                "answers": answers,
                "frequencies": dict(counts),
                "size": len(answers),
                "training_rows": len(training),
            }
            encoded = json.dumps(
                vocab, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ).encode()
            if hashlib.sha256(encoded).hexdigest() != state["identity"]["inventory_sha256"]:
                raise ValueError("Training vocabulary differs from the selected checkpoint")
    else:
        if (
            state.get("format") != "conch-baseline-v1"
            or state["kind"] != args.model
            or state["dataset"] != args.dataset
            or state["encoder_sha256"] != CONCH_SHA256
        ):
            raise ValueError("Expected a selected baseline checkpoint for this model and dataset")
        answers = state["answers"]
        meta = state["config"]
    head = CandidateRanker(args.model, meta["seed"], meta["hidden_dim"], meta["dropout"])
    head.load_state_dict(state["model"], strict=True)
    return head, answers, state["epoch"]


def main(argv: list[str] | None = None) -> None:
    """Train a baseline head or score its checkpoint on the requested dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("train", "evaluate"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dataset", required=True, choices=("pathvqa", "pathmmu"))
    parser.add_argument("--config", type=Path, default=Path("configs/baselines.json"))
    parser.add_argument("--encoder", type=Path, default=Path("checkpoints/conch/pytorch_model.bin"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/fusion"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    for key in ("epochs", "microbatch"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if (
        min(
            config[k]
            for k in ("epochs", "microbatch", "effective_batch", "candidate_chunk", "patience")
        )
        < 1
    ):
        parser.error("Epochs, batch sizes, patience and candidate chunk must be positive")
    if config["microbatch"] > config["effective_batch"]:
        parser.error("Microbatch cannot exceed the effective batch")
    if args.task == "train" and args.checkpoint:
        parser.error("--checkpoint applies to evaluation")
    run = args.run_dir or Path("runs/baselines") / args.dataset / args.model
    run.mkdir(parents=True, exist_ok=True)
    device = device_for(args.device)
    if args.task == "train":
        train(args, config, run, device)
        return
    model, answers, epoch = load_model(args, run)
    rows = load_rows(args.data_dir, args.dataset, args.split)
    inputs = PooledInputs(rows, answers, args.model, args, device)
    metrics, predictions = evaluate(model.to(device), inputs, rows, config)
    out = run / args.split
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"epoch": epoch, **metrics}, indent=2) + "\n")
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for item in predictions:
            handle.write(json.dumps(item) + "\n")
    print(f"{args.dataset} {args.split}: {metrics['correct']}/{metrics['total']}")
