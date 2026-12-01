"""Train the five-view classifier and select the PathVQA ensemble on validation data."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .datasets import file_digest, normalize_answer
from .encoder import FeatureStore, prepare_features
from .fusion import TokenFusionModel, stream_seed
from .fusion_training import (
    device_for,
    inventory,
    load_rows,
    load_selected,
    make_batch,
    save_selected,
)
from .selected import FiveViewClassifier, prepare_views, view_batch


def probabilities(logits: np.ndarray, temperature: float) -> np.ndarray:
    values = logits.astype(np.float64)
    scores = np.exp((values - values.max(1, keepdims=True)) / temperature)
    return scores / scores.sum(1, keepdims=True)


def choose_temperature(logits: np.ndarray, labels: np.ndarray, candidates: list[float]) -> float:
    """Minimize mean validation NLL on in-vocabulary targets."""
    losses = []
    for temperature in candidates:
        nll = []
        for start in range(0, len(labels), 96):
            target = labels[start : start + 96]
            valid = target >= 0
            scores = logits[start : start + 96][valid].astype(np.float64)
            if not len(scores):
                continue
            scores = (scores - scores.max(axis=1, keepdims=True)) / temperature
            nll.extend(
                np.log(np.exp(scores).sum(axis=1)) - scores[np.arange(len(scores)), target[valid]]
            )
        if not nll:
            raise ValueError("Validation needs at least one in-vocabulary reference")
        losses.append((math.fsum(nll) / len(nll), abs(temperature - 1.0), temperature))
    return min(losses)[2]


def select_mixture(
    first: np.ndarray,
    second: np.ndarray,
    labels: np.ndarray,
    temperatures: list[float],
    weights: list[float],
) -> tuple[float, float, float, int]:
    """Choose fixed-grid temperatures and a first-component weight using aligned validation logits."""
    if (
        first.ndim != 2
        or first.shape != second.shape
        or first.shape[0] != len(labels)
        or first.shape[1] < 1
        or not len(labels)
    ):
        raise ValueError("Validation logits and target indices must align")
    if (
        first.dtype != np.float32
        or second.dtype != np.float32
        or labels.ndim != 1
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any((labels < -1) | (labels >= first.shape[1]))
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("Invalid validation logits or labels")
    if not temperatures or any(not math.isfinite(t) or t <= 0 for t in temperatures):
        raise ValueError("Temperature candidates must be finite and positive")
    if not weights or any(not 0 <= w <= 1 for w in weights):
        raise ValueError("Mixture weights must lie in [0, 1]")
    t1 = choose_temperature(first, labels, temperatures)
    t2 = choose_temperature(second, labels, temperatures)
    correct = [0] * len(weights)
    for start in range(0, len(labels), 96):
        slc = slice(start, start + 96)
        a, b = probabilities(first[slc], t1), probabilities(second[slc], t2)
        for i, weight in enumerate(weights):
            index = (weight * a + (1.0 - weight) * b).argmax(axis=1)
            correct[i] += int((index == labels[slc]).sum())
    winner = min(
        range(len(weights)),
        key=lambda i: (-correct[i], round(abs(weights[i] - 0.5), 12), weights[i]),
    )
    return t1, t2, weights[winner], correct[winner]


@torch.inference_mode()
def collect_logits(
    classifier: FiveViewClassifier,
    rows: list[dict],
    store: FeatureStore,
    lookup: dict[str, int],
    device: torch.device,
    batch_size: int,
    token_model: TokenFusionModel | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Score the same ordered validation records with each requested component."""
    if not rows or any(r["dataset"] != "pathvqa" or r["split"] != "validation" for r in rows):
        raise ValueError("The ensemble selection requires PathVQA validation records")
    classifier.eval()
    first = (
        np.empty((len(rows), len(lookup)), dtype=np.float32) if token_model is not None else None
    )
    if token_model is not None:
        token_model.eval()
    second = np.empty((len(rows), len(lookup)), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        group = rows[start : start + batch_size]
        slc = slice(start, start + len(group))
        views, questions = view_batch(group, store, device)
        second[slc] = classifier(views, questions).cpu().numpy()
        if token_model is not None:
            batch, _ = make_batch(group, store, lookup, device)
            first[slc] = token_model.forward_batch(batch).cpu().numpy()
    return second, first


def train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--token-checkpoint", type=Path, default=Path("runs/fusion/pathvqa/best.pt")
    )
    parser.add_argument("--run-dir", type=Path, default=Path("runs/ensemble/pathvqa"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/fusion"))
    parser.add_argument("--encoder", type=Path, default=Path("checkpoints/conch/pytorch_model.bin"))
    parser.add_argument("--config", type=Path, default=Path("configs/selected_pathvqa.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    epochs = args.epochs if args.epochs is not None else cfg["epochs"]
    micro, effective = cfg["microbatch"], cfg["effective_batch"]
    if epochs < 1 or not 1 <= micro <= effective or cfg["patience"] <= 0:
        parser.error("Epochs, patience and batch sizes must be positive")
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    best_path = run / "five_view.pt"
    selection_path = run / "selection.json"
    if best_path.exists() or selection_path.exists() or (run / "train_log.jsonl").exists():
        raise FileExistsError(f"Training outputs already exist in {run}")
    training, validation = [load_rows(args.data_dir, "pathvqa", s) for s in ("train", "validation")]
    token_sha = file_digest(args.token_checkpoint)
    token_model, answers, _ = load_selected(args.token_checkpoint, "pathvqa", args.data_dir)
    if inventory(training) != answers:
        raise ValueError("Token fusion checkpoint uses a different PathVQA training vocabulary")
    lookup = {answer: i for i, answer in enumerate(answers)}
    labels = np.array(
        [lookup.get(normalize_answer(r["answer"]), -1) for r in validation], dtype=np.int64
    )
    device = device_for(args.device)
    best_correct = -1
    best_epoch = 0
    with closing(FeatureStore(args.cache_dir)) as store:
        prepare_features(
            training + validation, args.data_dir / "pathvqa", store, args.encoder, device
        )
        prepare_views(training + validation, args.data_dir / "pathvqa", store, args.encoder, device)
        seed = cfg["seed"]
        random.seed(stream_seed(seed, "python"))
        np.random.seed(stream_seed(seed, "numpy") % 2**32)
        torch.manual_seed(stream_seed(seed, "dropout"))
        generator = torch.Generator().manual_seed(stream_seed(seed, "data_order"))
        classifier = FiveViewClassifier(len(answers), cfg["dropout"], seed).to(device)
        matrices = [p for p in classifier.parameters() if p.ndim == 2]
        others = [p for p in classifier.parameters() if p.ndim != 2]
        optimizer = torch.optim.AdamW(
            [
                {"params": matrices, "weight_decay": cfg["matrix_weight_decay"]},
                {"params": others, "weight_decay": 0.0},
            ],
            lr=cfg["learning_rate"],
        )
        with (run / "train_log.jsonl").open("x", encoding="utf-8") as log:
            for epoch in range(1, epochs + 1):
                classifier.train()
                order = torch.randperm(len(training), generator=generator).tolist()
                total_loss = 0.0
                for start in range(0, len(training), effective):
                    group = order[start : start + effective]
                    optimizer.zero_grad(set_to_none=True)
                    for offset in range(0, len(group), micro):
                        rows = [training[i] for i in group[offset : offset + micro]]
                        views, questions = view_batch(rows, store, device)
                        target = torch.tensor(
                            [lookup[normalize_answer(r["answer"])] for r in rows], device=device
                        )
                        logits = classifier(views, questions)
                        loss = F.cross_entropy(logits, target, reduction="sum")
                        total_loss += float(loss.detach())
                        (loss / len(group)).backward()
                    torch.nn.utils.clip_grad_norm_(
                        classifier.parameters(), cfg["gradient_clip_norm"], error_if_nonfinite=True
                    )
                    optimizer.step()
                val, _ = collect_logits(classifier, validation, store, lookup, device, micro)
                correct = int((val.argmax(axis=1) == labels).sum())
                if correct > best_correct:
                    best_correct, best_epoch = correct, epoch
                    save_selected(
                        best_path,
                        {
                            "format": "pathvqa-five-view-v1",
                            "model": classifier.state_dict(),
                            "answers": answers,
                            "epoch": epoch,
                        },
                    )
                log.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "train_loss": total_loss / len(training),
                            "validation_correct": correct,
                            "validation_total": len(labels),
                            "selected_epoch": best_epoch,
                        }
                    )
                    + "\n"
                )
                log.flush()
                print(
                    f"Epoch {epoch}: validation {correct}/{len(labels)}, selected epoch {best_epoch}",
                    flush=True,
                )
                if epoch - best_epoch >= cfg["patience"]:
                    break
        classifier.load_state_dict(
            torch.load(best_path, map_location=device, weights_only=True)["model"], strict=True
        )
        second, first = collect_logits(
            classifier, validation, store, lookup, device, micro, token_model.to(device)
        )
    t1, t2, weight, val_correct = select_mixture(
        first, second, labels, cfg["temperatures"], cfg["weights"]
    )
    if file_digest(args.token_checkpoint) != token_sha:
        raise ValueError("Parent checkpoint changed during ensemble training")
    result = {
        "format": "pathvqa-ensemble-v1",
        "selection_split": "validation",
        "validation_correct": val_correct,
        "validation_total": len(labels),
        "components": [
            {
                "run": "token_fusion",
                "checkpoint": os.path.relpath(args.token_checkpoint, run),
                "sha256": token_sha,
                "temperature": t1,
                "weight": weight,
            },
            {
                "run": "five_view",
                "checkpoint": best_path.name,
                "sha256": file_digest(best_path),
                "temperature": t2,
                "weight": 1 - weight,
            },
        ],
    }
    selection_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Ensemble validation: {val_correct}/{len(labels)}. Selection saved to {selection_path}")


if __name__ == "__main__":
    train()
