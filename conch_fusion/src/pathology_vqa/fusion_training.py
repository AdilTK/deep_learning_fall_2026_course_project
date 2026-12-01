import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .datasets import normalize_answer
from .encoder import FEATURE_RECIPE, FeatureStore, joint_text, prepare_features
from .fusion import B1, B2, TokenFusionModel, make_optimizer, stream_seed
from .tokenize import canonicalize_text

ARCHITECTURES = {"pathvqa": B2, "pathmmu": B1}
LEGACY_CHECKSUMS = {
    "pathvqa": "2a0d0f6001ea9cb22d70263c0b14d3fc53ab48bac54ff5938515abfffa679b6b",
    "pathmmu": "80da8b6f981da0091a175da7eb69451b47d4bbe5405e72f5b36f3a89008f8462",
}


def inventory(rows: list[dict]) -> list[str]:
    """Build the sorted answer vocabulary from PathVQA training questions."""
    if not rows or any(r["dataset"] != "pathvqa" or r["split"] != "train" for r in rows):
        raise ValueError("A PathVQA inventory requires training records")
    answers = sorted({normalize_answer(r["answer"]) for r in rows})
    if not answers[0]:
        raise ValueError("An empty answer cannot enter the inventory")
    return answers


def load_rows(directory: Path, dataset: str, split: str) -> list[dict]:
    path = directory / dataset / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Prepare the dataset first: {path}")
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows or any(r["dataset"] != dataset or r["split"] != split for r in rows):
        raise ValueError(f"Expected a nonempty {dataset} {split} manifest")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return rows


def make_batch(
    rows: list[dict], store: FeatureStore, lookup: dict[str, int], device: torch.device
) -> tuple[dict[str, Tensor], Tensor]:
    images, regions = zip(*(store.get("image", r["image_sha256"]) for r in rows))
    questions = [canonicalize_text(r["question"]) for r in rows]
    pooled, tokens = zip(*(store.get("question", q) for q in questions))
    sequence = pad_sequence(tokens, batch_first=True)
    lengths = torch.tensor([len(t) for t in tokens])
    batch = {
        "image_tokens": torch.stack(regions),
        "global_image": torch.stack(images),
        "global_question": torch.stack(pooled),
        "question_tokens": sequence,
        "question_mask": torch.arange(sequence.shape[1])[None, :] < lengths[:, None],
    }
    if rows[0]["dataset"] == "pathvqa":
        labels = [lookup.get(normalize_answer(r["answer"]), -1) for r in rows]
    else:
        sizes = [len(r["option_bodies"]) for r in rows]
        answers, pairs = [], []
        for question, row in zip(questions, rows, strict=True):
            options = [canonicalize_text(o) for o in row["option_bodies"]]
            if not 2 <= len(options) <= 16 or not 0 <= row["answer_index"] < len(options):
                raise ValueError(f"Invalid option count or answer index: {row['id']}")
            answers.append(torch.stack([store.get("option", o)[0] for o in options]))
            pairs.append(
                torch.stack([store.get("option", joint_text(question, o))[0] for o in options])
            )
        batch.update(
            candidates=pad_sequence(answers, batch_first=True),
            joint_features=pad_sequence(pairs, batch_first=True),
            candidate_mask=torch.arange(max(sizes))[None, :] < torch.tensor(sizes)[:, None],
        )
        labels = [r["answer_index"] for r in rows]
    return {k: v.to(device) for k, v in batch.items()}, torch.tensor(
        labels, dtype=torch.long, device=device
    )


def lr_for_step(update: int, total: int, config: dict) -> float:
    warmup = max(1, math.ceil(config["warmup_fraction"] * total))
    if update <= warmup:
        return config["learning_rate"] * update / warmup
    progress = (update - warmup) / (total - warmup)
    floor = config["final_lr_fraction"]
    return config["learning_rate"] * (
        floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    )


@torch.inference_mode()
def score(
    model: TokenFusionModel,
    rows: list[dict],
    store: FeatureStore,
    answers: list[str],
    device: torch.device,
    microbatch: int,
) -> tuple[dict, list[dict]]:
    """Score every question, including out-of-vocabulary PathVQA references."""
    lookup = {a: i for i, a in enumerate(answers)}
    model.eval()
    predictions = []
    groups: dict[str, Counter] = {}
    for start in range(0, len(rows), microbatch):
        group = rows[start : start + microbatch]
        batch, targets = make_batch(group, store, lookup, device)
        logits = model.forward_batch(batch)
        mask = batch.get("candidate_mask", torch.ones_like(logits, dtype=torch.bool))
        if not torch.isfinite(logits[mask]).all():
            raise FloatingPointError("Nonfinite evaluation logits")
        indices = logits.argmax(1).tolist()
        for row, predicted, target in zip(group, indices, targets.tolist(), strict=True):
            tag = row["question_type"] if answers else (row.get("source") or "unspecified")
            answer = answers[predicted] if answers else row["option_bodies"][predicted]
            correct = predicted == target
            predictions.append(
                {
                    "id": row["id"],
                    "predicted_index": predicted,
                    "answer": answer,
                    "target_index": target,
                    "correct": correct,
                }
            )
            counts = groups.setdefault(tag, Counter())
            counts.update(total=1, correct=int(correct))
    correct = sum(p["correct"] for p in predictions)
    group_metrics = {
        key: {**cnt, "accuracy": cnt["correct"] / cnt["total"]} for key, cnt in groups.items()
    }
    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows),
        "by_group": group_metrics,
    }, predictions


def device_for(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def save_selected(path: Path, checkpoint: dict) -> None:
    handle, temp = tempfile.mkstemp(dir=path.parent)
    os.close(handle)
    try:
        with open(temp, "wb") as file:
            torch.save(checkpoint, file)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def load_selected(
    path: Path, dataset: str, data_dir: Path
) -> tuple[TokenFusionModel, list[str], int]:
    with path.open("rb") as file:
        legacy = hashlib.file_digest(file, "sha256").hexdigest() == LEGACY_CHECKSUMS[dataset]
        file.seek(0)
        selected = torch.load(file, map_location="cpu", weights_only=not legacy)
    if legacy:
        if selected["model_config"]["architecture"] != ARCHITECTURES[dataset]:
            raise ValueError("Checkpoint belongs to another dataset")
        training = load_rows(data_dir, dataset, "train") if dataset == "pathvqa" else []
        answers = inventory(training) if training else []
        if training:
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
            if hashlib.sha256(encoded).hexdigest() != selected["identity"]["inventory_sha256"]:
                raise ValueError(
                    "Answer inventory differs from the selected model's training inventory"
                )
    else:
        if selected.get("format") != "conch-fusion-v1" or selected["dataset"] != dataset:
            raise ValueError("Expected a selected fusion checkpoint for the requested dataset")
        if selected["features"] != FEATURE_RECIPE:
            raise ValueError("Checkpoint requires a different CONCH feature recipe")
        answers = selected["answers"]
    model = TokenFusionModel(ARCHITECTURES[dataset], classes=len(answers) or 3225)
    model.load_state_dict(selected["model"], strict=True)
    return model, answers, int(selected["epoch"])


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=ARCHITECTURES, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/fusion"))
    parser.add_argument("--encoder", type=Path, default=Path("checkpoints/conch/pytorch_model.bin"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    return parser


def train(argv: list[str] | None = None) -> None:
    parser = common_parser("Train the four-block CONCH fusion head")
    parser.add_argument("--config", type=Path, default=Path("configs/fusion.json"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--microbatch", type=int)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.microbatch is not None:
        config["microbatch"] = args.microbatch
    ep, micro, effective = (config[k] for k in ("epochs", "microbatch", "effective_batch"))
    if not ep >= 1 or not 1 <= micro <= effective or config["patience"] <= 0:
        raise ValueError(
            "Epochs, patience, and batch sizes must be positive; microbatch must fit the effective batch"
        )
    run = args.run_dir or Path("runs/fusion") / args.dataset
    run.mkdir(parents=True, exist_ok=True)
    checkpoint, log_path = run / "best.pt", run / "train_log.jsonl"
    if checkpoint.exists() or log_path.exists():
        raise FileExistsError(f"Training outputs already exist in {run}; choose a new --run-dir")
    training, validation = [
        load_rows(args.data_dir, args.dataset, role) for role in ("train", "validation")
    ]
    if {r["id"] for r in training}.intersection(r["id"] for r in validation):
        raise ValueError("Duplicate IDs across train and validation")
    answers = inventory(training) if args.dataset == "pathvqa" else []
    lookup = {a: i for i, a in enumerate(answers)}
    device = device_for(args.device)
    with closing(FeatureStore(args.cache_dir)) as store:
        prepare_features(
            training + validation, args.data_dir / args.dataset, store, args.encoder, device
        )
        seed = config["seed"]
        random.seed(stream_seed(seed, "python"))
        np.random.seed(stream_seed(seed, "numpy") % 2**32)
        torch.manual_seed(stream_seed(seed, "dropout"))
        data_rng = torch.Generator().manual_seed(stream_seed(seed, "data_order"))
        model = TokenFusionModel(
            ARCHITECTURES[args.dataset], seed=seed, classes=len(answers) or 3225
        ).to(device)
        optimizer = make_optimizer(
            model,
            {
                "peak_lr": config["learning_rate"],
                "matrix_weight_decay": config["matrix_weight_decay"],
            },
        )
        total_steps = ep * math.ceil(len(training) / effective)
        best, best_epoch, update = -1, 0, 0
        with log_path.open("x", encoding="utf-8") as log:
            for epoch in range(1, ep + 1):
                model.train()
                order = torch.randperm(len(training), generator=data_rng).tolist()
                epoch_loss = 0.0
                for start in range(0, len(order), effective):
                    group = order[start : start + effective]
                    update += 1
                    for params in optimizer.param_groups:
                        params["lr"] = lr_for_step(update, total_steps, config)
                    optimizer.zero_grad(set_to_none=True)
                    for offset in range(0, len(group), micro):
                        records = [training[i] for i in group[offset : offset + micro]]
                        batch, targets = make_batch(records, store, lookup, device)
                        loss = F.cross_entropy(model.forward_batch(batch), targets, reduction="sum")
                        epoch_loss += float(loss.detach())
                        (loss / len(group)).backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config["gradient_clip_norm"], error_if_nonfinite=True
                    )
                    optimizer.step()
                metrics, _ = score(model, validation, store, answers, device, micro)
                if metrics["correct"] > best:
                    best, best_epoch = metrics["correct"], epoch
                    save_selected(
                        checkpoint,
                        {
                            "format": "conch-fusion-v1",
                            "dataset": args.dataset,
                            "model": {
                                name: t.detach().cpu() for name, t in model.state_dict().items()
                            },
                            "features": FEATURE_RECIPE,
                            "answers": answers,
                            "epoch": epoch,
                            "config": config,
                            "validation": metrics,
                        },
                    )
                record = {
                    "epoch": epoch,
                    "train_loss": epoch_loss / len(training),
                    "optimizer_steps": update,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "validation": metrics,
                    "best_epoch": best_epoch,
                }
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(
                    f"Epoch {epoch}: validation {metrics['correct']}/{metrics['total']}; selected epoch {best_epoch}",
                    flush=True,
                )
                if epoch - best_epoch >= config["patience"]:
                    break


def evaluate(argv: list[str] | None = None) -> None:
    parser = common_parser("Evaluate a selected CONCH fusion head")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--microbatch", type=int, default=4)
    args = parser.parse_args(argv)
    if args.microbatch < 1:
        raise ValueError("--microbatch must be positive")
    run = args.run_dir or Path("runs/fusion") / args.dataset
    checkpoint = args.checkpoint or run / "best.pt"
    model, answers, epoch = load_selected(checkpoint, args.dataset, args.data_dir)
    rows = load_rows(args.data_dir, args.dataset, args.split)
    device = device_for(args.device)
    with closing(FeatureStore(args.cache_dir)) as store:
        prepare_features(rows, args.data_dir / args.dataset, store, args.encoder, device)
        metrics, predictions = score(
            model.to(device), rows, store, answers, device, args.microbatch
        )
    results = run / args.split
    results.mkdir(parents=True, exist_ok=True)
    info = {"dataset": args.dataset, "split": args.split, "selected_epoch": epoch, **metrics}
    (results / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")
    with (results / "predictions.jsonl").open("w", encoding="utf-8") as dest:
        for prediction in predictions:
            dest.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    print(
        f"{args.dataset} {args.split}: {metrics['correct']}/{metrics['total']} ({100 * metrics['accuracy']:.2f}%)"
    )
