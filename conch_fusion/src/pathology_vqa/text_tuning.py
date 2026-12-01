import argparse
import json
import math
from contextlib import closing
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .datasets import file_digest
from .encoder import CONCH_SHA256, FeatureStore, FrozenEncoder, joint_text, prepare_features
from .fusion import TokenFusionModel, stream_seed
from .fusion_training import (
    LEGACY_CHECKSUMS,
    device_for,
    load_rows,
    load_selected,
    lr_for_step,
    save_selected,
)
from .tokenize import canonicalize_text

SUFFIX = ("text.transformer.resblocks.10.", "text.transformer.resblocks.11.")


def enable_text_suffix(encoder: nn.Module) -> None:
    """Train the final two text blocks while keeping the encoder in evaluation mode."""
    if len(encoder.text.transformer.resblocks) != 12:
        raise ValueError("Expected twelve CONCH text-transformer blocks")
    encoder.eval()
    for name, parameter in encoder.named_parameters():
        parameter.requires_grad_(name.startswith(SUFFIX))


def live_batch(
    rows: list[dict], encoder: FrozenEncoder, store: FeatureStore
) -> tuple[dict[str, Tensor], Tensor]:
    """Build all text branches from the current encoder and reuse frozen image features."""
    device = encoder.device
    image_pairs = [store.get("image", row["image_sha256"]) for row in rows]
    questions = [canonicalize_text(r["question"]) for r in rows]
    options = [[canonicalize_text(o) for o in r["option_bodies"]] for r in rows]
    candidates = [
        [joint_text(q, o) for o in opts] for q, opts in zip(questions, options, strict=True)
    ]
    texts = list(
        dict.fromkeys(
            t
            for q, opts, pairs in zip(questions, options, candidates, strict=True)
            for t in (q, *opts, *pairs)
        )
    )
    encoded = dict(zip(texts, encoder.text_values(texts, True, chunk_batch=8), strict=True))
    states = [encoded[q][1] for q in questions]
    tokens = pad_sequence(states, batch_first=True)
    lengths = torch.tensor([len(v) for v in states], device=device)
    n_choices = torch.tensor([len(choices) for choices in options], device=device)

    def pool_choices(groups: list[list[str]]) -> Tensor:
        return pad_sequence(
            [torch.stack([encoded[t][0] for t in group]) for group in groups], batch_first=True
        )

    batch = {
        "global_image": torch.stack([v[0] for v in image_pairs]).to(device),
        "image_tokens": torch.stack([v[1] for v in image_pairs]).to(device),
        "global_question": torch.stack([encoded[q][0] for q in questions]),
        "question_tokens": tokens,
        "question_mask": torch.arange(tokens.shape[1], device=device)[None] < lengths[:, None],
        "candidates": pool_choices(options),
        "joint_features": pool_choices(candidates),
        "candidate_mask": torch.arange(max(map(len, options)), device=device)[None]
        < n_choices[:, None],
    }
    targets = torch.tensor([r["answer_index"] for r in rows], dtype=torch.long, device=device)
    return batch, targets


def optimizer_for(head: nn.Module, encoder: nn.Module, config: dict) -> torch.optim.AdamW:
    groups = []
    for module, peak in (
        (head, config["head_learning_rate"]),
        (encoder, config["encoder_learning_rate"]),
    ):
        decayed, plain = [], []
        for _, p in module.named_parameters():
            if not p.requires_grad:
                continue
            (decayed if p.ndim >= 2 else plain).append(p)
        for parameters, decay in ((decayed, config["matrix_weight_decay"]), (plain, 0.0)):
            groups.append(
                {"params": parameters, "weight_decay": decay, "peak_lr": peak, "lr": peak}
            )
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, fused=False, foreach=False)


@torch.inference_mode()
def validate(
    head: TokenFusionModel,
    encoder: FrozenEncoder,
    store: FeatureStore,
    rows: list[dict],
    micro: int,
) -> dict:
    head.eval()
    correct = 0
    for start in range(0, len(rows), micro):
        batch, targets = live_batch(rows[start : start + micro], encoder, store)
        logits = head.forward_batch(batch)
        if not torch.isfinite(logits[batch["candidate_mask"]]).all():
            raise FloatingPointError("Nonfinite validation logits")
        correct += int((logits.argmax(1) == targets).sum())
    return {"correct": correct, "total": len(rows), "accuracy": correct / len(rows)}


def fit(
    head: TokenFusionModel,
    encoder: FrozenEncoder,
    store: FeatureStore,
    training: list[dict],
    validation: list[dict],
    config: dict,
    run: Path,
    parent_sha: str,
    parent_epoch: int,
) -> None:
    """Select the earliest most accurate checkpoint across epoch zero and ten training epochs."""
    micro, effective, epochs = (config[k] for k in ("microbatch", "effective_batch", "epochs"))
    if epochs != 10 or micro not in (1, 2, 4) or effective != 64:
        raise ValueError(
            "Text adaptation uses ten epochs, microbatches of 4, 2 or 1, and effective batch 64"
        )
    run.mkdir(parents=True, exist_ok=True)
    destination = run / "best.pt"
    log_path = run / "train_log.jsonl"
    if destination.exists() or log_path.exists():
        raise FileExistsError(f"Training outputs already exist in {run}; choose a new --run-dir")
    enable_text_suffix(encoder.model)
    optimizer = optimizer_for(head, encoder.model, config)
    parameters = [p for g in optimizer.param_groups for p in g["params"]]
    torch.manual_seed(stream_seed(config["seed"], "dropout"))
    total_updates = epochs * math.ceil(len(training) / effective)
    lr_schedule = {
        "learning_rate": 1.0,
        "warmup_fraction": config["warmup_fraction"],
        "final_lr_fraction": config["final_lr_fraction"],
    }
    best, selected, update = -1, 0, 0
    with log_path.open("x", encoding="utf8") as log:
        for epoch in range(epochs + 1):
            loss_sum = 0.0
            if epoch:
                head.train()
                order = torch.randperm(
                    len(training), generator=torch.Generator().manual_seed(epoch)
                ).tolist()
                for start in range(0, len(order), effective):
                    group = order[start : start + effective]
                    update += 1
                    factor = lr_for_step(update, total_updates, lr_schedule)
                    for params in optimizer.param_groups:
                        params["lr"] = params["peak_lr"] * factor
                    optimizer.zero_grad(set_to_none=True)
                    for i in range(0, len(group), micro):
                        rows = [training[j] for j in group[i : i + micro]]
                        batch, targets = live_batch(rows, encoder, store)
                        loss = F.cross_entropy(head.forward_batch(batch), targets, reduction="sum")
                        (loss / len(group)).backward()
                        loss_sum += float(loss.detach())
                    nn.utils.clip_grad_norm_(
                        parameters, config["gradient_clip_norm"], error_if_nonfinite=True
                    )
                    optimizer.step()
            metrics = validate(head, encoder, store, validation, micro)
            if (
                epoch == 0
                and parent_sha == LEGACY_CHECKSUMS["pathmmu"]
                and (metrics["correct"], metrics["total"]) != (372, 704)
            ):
                raise ValueError(
                    "The archived B1 parent should reproduce 372/704 on the validation split"
                )
            if metrics["correct"] > best:
                best, selected = metrics["correct"], epoch
                save_selected(
                    destination,
                    {
                        "format": "conch-text-tuning-v1",
                        "dataset": "pathmmu",
                        "epoch": epoch,
                        "encoder_sha256": CONCH_SHA256,
                        "parent_sha256": parent_sha,
                        "parent_epoch": parent_epoch,
                        "validation": metrics,
                        "config": config,
                        "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                        "encoder_delta": {
                            k: v.detach().cpu()
                            for k, v in encoder.model.state_dict().items()
                            if k.startswith(SUFFIX)
                        },
                    },
                )
            entry = {
                "epoch": epoch,
                "optimizer_steps": update,
                "validation": metrics,
                "best_epoch": selected,
            }
            if epoch:
                entry["train_loss"] = loss_sum / len(training)
                entry["head_lr"] = optimizer.param_groups[0]["lr"]
                entry["encoder_lr"] = optimizer.param_groups[-1]["lr"]
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            log.flush()
            print(
                f"Epoch {epoch}: validation {metrics['correct']}/{metrics['total']}; selected epoch {selected}",
                flush=True,
            )


def train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Tune the B1 fusion head and the last two CONCH text blocks on PathMMU"
    )
    parser.add_argument("--parent", type=Path, default=Path("runs/fusion/pathmmu/best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/fusion"))
    parser.add_argument("--encoder", type=Path, default=Path("checkpoints/conch/pytorch_model.bin"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/text-tuning/pathmmu"))
    parser.add_argument("--config", type=Path, default=Path("configs/text_tuning.json"))
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--microbatch", type=int, choices=[1, 2, 4])
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if args.microbatch:
        config["microbatch"] = args.microbatch
    device = device_for(args.device)
    head, _, parent_epoch = load_selected(args.parent, "pathmmu", args.data_dir)
    head.to(device)
    parent_hash = file_digest(args.parent)
    training, validation = [
        load_rows(args.data_dir, "pathmmu", split) for split in ("train", "validation")
    ]
    if {r["id"] for r in training}.intersection(r["id"] for r in validation):
        raise ValueError("Duplicate IDs across training and validation")
    encoder = FrozenEncoder(args.encoder, device)
    enable_text_suffix(encoder.model)
    trainable = sum(p.numel() for p in encoder.model.parameters() if p.requires_grad)
    if trainable != 14175744:
        raise ValueError(
            "The selected CONCH text blocks must contain 14,175,744 trainable parameters"
        )
    with closing(FeatureStore(args.cache_dir)) as store:
        prepare_features(
            training + validation,
            args.data_dir / "pathmmu",
            store,
            args.encoder,
            device,
            lambda path, dev: encoder,
            images_only=True,
        )
        fit(
            head,
            encoder,
            store,
            training,
            validation,
            config,
            args.run_dir,
            parent_hash,
            parent_epoch,
        )
