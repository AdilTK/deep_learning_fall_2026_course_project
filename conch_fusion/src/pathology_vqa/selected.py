"""Evaluate the two validation-selected fusion systems."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor, nn

from .datasets import file_digest
from .encoder import CONCH_SHA256, FeatureStore, FrozenEncoder, prepare_features
from .fusion import B1, TokenFusionModel, stream_seed
from .fusion_training import device_for, load_rows, load_selected, make_batch, score
from .tokenize import canonicalize_text


def five_views(raw: bytes) -> list[Image.Image]:
    """Return the full image and four overlapping 60% corner crops, padded on white."""
    boxes = ((0, 0, 1, 1), (0, 0, 0.6, 0.6), (0.4, 0, 1, 0.6), (0, 0.4, 0.6, 1), (0.4, 0.4, 1, 1))
    with Image.open(io.BytesIO(raw)) as original:
        image = ImageOps.exif_transpose(original)
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        image = image.convert("RGB")
        w, h = image.size
        views = []
        for left, top, right, bottom in boxes:
            crop = image.crop(
                (
                    math.floor(left * w),
                    math.floor(top * h),
                    math.ceil(right * w),
                    math.ceil(bottom * h),
                )
            )
            side = max(crop.size)
            square = Image.new("RGB", (side, side), "white")
            square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
            views.append(square)
    return views


class FiveViewClassifier(nn.Module):
    """Classify a question from its embedding and five pooled CONCH image views."""

    def __init__(self, classes: int = 3225, dropout: float = 0.4, seed: int = 0) -> None:
        super().__init__()

        def initialize(name: str, factory: Callable[[], nn.Module]) -> nn.Module:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(stream_seed(seed, "init:" + name))
                return factory()

        def projection() -> nn.Sequential:
            return nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256))

        self.question_projection = initialize("question_projection", projection)
        self.image_projection = initialize("image_projection", projection)
        self.value = initialize("value", lambda: nn.Linear(256, 256))
        self.output = initialize("output", lambda: nn.Linear(256, 256))
        self.pool_norm = nn.LayerNorm(256)
        self.classifier = initialize(
            "classifier",
            lambda: nn.Sequential(
                nn.Linear(768, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, classes)
            ),
        )

    def forward(self, views: Tensor, questions: Tensor) -> Tensor:
        q = self.question_projection(questions)
        z = self.pool_norm(self.output(self.value(self.image_projection(views)).mean(dim=1)))
        return self.classifier(torch.cat((z, q, z * q), dim=-1))


def calibrated_ensemble(
    first: np.ndarray, second: np.ndarray, components: list[dict]
) -> np.ndarray:
    """Combine temperature-scaled component probabilities in the canonical class order."""
    if first.shape != second.shape or first.ndim != 2 or not len(components) == 2:
        raise ValueError("Expected two aligned [questions, classes] outputs")
    if not math.isclose(sum(c["weight"] for c in components), 1.0):
        raise ValueError("Mixture weights must sum to one")
    result = np.zeros(first.shape, np.float64)
    for logits, config in zip((first, second), components, strict=True):
        temperature = config["temperature"]
        weight = config["weight"]
        if (
            not math.isfinite(temperature)
            or temperature <= 0
            or not 0 <= weight <= 1
            or logits.dtype != np.float32
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Invalid logits or calibration")
        values = logits.astype(np.float64)
        values = np.exp((values - values.max(axis=1, keepdims=True)) / temperature)
        result += weight * (values / values.sum(axis=1, keepdims=True))
    return result


def tensor_digest(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def released_checkpoint(root: Path, record: dict[str, str]) -> Path:
    """Locate a published checkpoint, including releases which used run directories."""
    legacy = root / record["run"] / "best.pt"
    if "filename" in record:
        path = root / record["filename"]
        if path.exists() or not legacy.is_file():
            return path
    return legacy


def read_original(path: Path, expected: str) -> dict:
    """Open only the archived checkpoint identified by the published run manifest."""
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Original checkpoint checksum mismatch: {path}")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=False)


def load_text_blocks(tower: nn.Module, delta: dict[str, Tensor]) -> None:
    """Restore exactly the last two CONCH text blocks from the selected D1 run."""
    prefixes = ("transformer.resblocks.10.", "transformer.resblocks.11.")
    target = {
        f"text.{name}": value
        for name, value in tower.named_parameters()
        if name.startswith(prefixes)
    }
    if not target or target.keys() != delta.keys():
        raise ValueError("D1 checkpoint must contain the complete last two text blocks")
    with torch.no_grad():
        for name, value in target.items():
            source = delta[name]
            if value.shape != source.shape or value.dtype != source.dtype:
                raise ValueError(f"Unexpected selected text parameter shape or type: {name}")
            value.copy_(source)


def pathmmu_result(
    args: argparse.Namespace,
    rows: list[dict],
    manifest: dict,
    checkpoints: dict,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    selected = manifest["pathmmu_text_adaptation"]
    record = checkpoints[selected["run"]]
    checkpoint = args.checkpoint or released_checkpoint(args.checkpoint_root, record)
    with checkpoint.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        original = fingerprint == record["sha256"]
        if not original and args.checkpoint is None:
            raise ValueError(f"Original checkpoint checksum mismatch: {checkpoint}")
        saved = torch.load(stream, map_location="cpu", weights_only=not original)
    if original:
        if tensor_digest(saved["head"]) != selected["head_state_sha256"]:
            raise ValueError("Selected PathMMU head differs from the published tensor digest")
    elif (
        saved.get("format") != "conch-text-tuning-v1"
        or saved.get("dataset") != "pathmmu"
        or saved.get("encoder_sha256") != CONCH_SHA256
    ):
        raise ValueError("Expected a PathMMU text-tuning checkpoint for the original CONCH encoder")
    head = TokenFusionModel(B1)
    head.load_state_dict(saved["head"], strict=True)

    def encoder_factory(path: Path, device: torch.device) -> FrozenEncoder:
        encoder = FrozenEncoder(path, device)
        load_text_blocks(encoder.model.text, saved["encoder_delta"])
        if (
            original
            and tensor_digest(encoder.model.text.state_dict()) != selected["text_state_sha256"]
        ):
            raise ValueError("Selected CONCH text tower differs from the published tensor digest")
        return encoder

    cache = args.cache_dir / "text-tuned" / fingerprint
    with closing(FeatureStore(cache)) as store:
        prepare_features(
            rows,
            args.data_dir / "pathmmu",
            store,
            args.encoder,
            device,
            encoder_factory=encoder_factory,
        )
        metrics, predictions = score(head.to(device), rows, store, [], device, args.microbatch)
    return {**metrics, "checkpoint_sha256": fingerprint, "epoch": int(saved["epoch"])}, predictions


@torch.inference_mode()
def prepare_views(
    rows: list[dict], root: Path, store: FeatureStore, checkpoint: Path, device: torch.device
) -> None:
    """Cache the five pooled views once per unique image."""
    encoder = None
    root = root.resolve()
    for key, source in {r["image_sha256"]: r["image"] for r in rows}.items():
        if store.contains("five-view", key + ":4"):
            continue
        if encoder is None:
            encoder = FrozenEncoder(checkpoint, device)
        filename = (root / source).resolve()
        if not filename.is_relative_to(root):
            raise ValueError("Image path is outside the dataset directory")
        raw = filename.read_bytes()
        if hashlib.sha256(raw).hexdigest() != key:
            raise ValueError(f"Incorrect image checksum: {filename}")
        views = torch.stack([encoder.preprocess(im) for im in five_views(raw)])
        features = encoder.model.encode_image(
            views.to(device), proj_contrast=True, normalize=True
        ).cpu()
        store.put_many("five-view", [f"{key}:{i}" for i in range(5)], [(f, None) for f in features])


def view_batch(
    rows: list[dict], store: FeatureStore, device: torch.device
) -> tuple[Tensor, Tensor]:
    views = torch.stack(
        [
            torch.stack([store.get("five-view", f"{row['image_sha256']}:{i}")[0] for i in range(5)])
            for row in rows
        ]
    )
    questions = torch.stack(
        [store.get("question", canonicalize_text(row["question"]))[0] for row in rows]
    )
    return views.to(device), questions.to(device)


@torch.inference_mode()
def pathvqa_result(
    args: argparse.Namespace,
    rows: list[dict],
    manifest: dict,
    checkpoints: dict,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    if args.checkpoint is None:
        components = manifest["pathvqa_ensemble"]["components"]
        first, second = [checkpoints[c["run"]] for c in components]
        token_path = released_checkpoint(args.checkpoint_root, first)
        if file_digest(token_path) != first["sha256"]:
            raise ValueError("Token fusion component differs from the published checkpoint")
        saved = read_original(released_checkpoint(args.checkpoint_root, second), second["sha256"])
    else:
        selection = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if (
            selection.get("format") != "pathvqa-ensemble-v1"
            or selection.get("selection_split") != "validation"
        ):
            raise ValueError("Expected a PathVQA ensemble chosen on validation data")
        components = selection["components"]
        if [c["run"] for c in components] != ["token_fusion", "five_view"]:
            raise ValueError("Expected the four-block head followed by the five-view classifier")
        token_path, classifier_path = [args.checkpoint.parent / c["checkpoint"] for c in components]
        for path, component in zip((token_path, classifier_path), components, strict=True):
            if file_digest(path) != component["sha256"]:
                raise ValueError(f"Ensemble component checksum mismatch: {path}")
        saved = torch.load(classifier_path, map_location="cpu", weights_only=True)
        if saved.get("format") != "pathvqa-five-view-v1":
            raise ValueError("Unexpected five-view checkpoint format")
    token_head, answers, _ = load_selected(token_path, "pathvqa", args.data_dir)
    if "answers" in saved and saved["answers"] != answers:
        raise ValueError("Ensemble component vocabularies do not match")
    token_head.to(device).eval()
    classifier = FiveViewClassifier(classes=len(answers))
    classifier.load_state_dict(saved["model"], strict=True)
    classifier.to(device).eval()
    del saved
    root = (args.data_dir / "pathvqa").resolve()
    lookup = {answer: i for i, answer in enumerate(answers)}
    predictions = []
    counts: dict[str, Counter] = {}
    with closing(FeatureStore(args.cache_dir)) as store:
        prepare_features(rows, root, store, args.encoder, device)
        prepare_views(rows, root, store, args.encoder, device)
        for start in range(0, len(rows), args.microbatch):
            group = rows[start : start + args.microbatch]
            batch, targets = make_batch(group, store, lookup, device)
            views, questions = view_batch(group, store, device)
            probs = calibrated_ensemble(
                token_head.forward_batch(batch).cpu().numpy(),
                classifier(views, questions).cpu().numpy(),
                components,
            )
            for row, index, target in zip(
                group, probs.argmax(1).tolist(), targets.tolist(), strict=True
            ):
                correct = index == target
                predictions.append(
                    {
                        "id": row["id"],
                        "predicted_index": index,
                        "answer": answers[index],
                        "target_index": target,
                        "correct": correct,
                    }
                )
                counts.setdefault(row["question_type"], Counter()).update(
                    total=1, correct=int(correct)
                )
    correct = sum(p["correct"] for p in predictions)
    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows),
        "by_group": {
            name: {**c, "accuracy": c["correct"] / c["total"]} for name, c in counts.items()
        },
    }, predictions


def evaluate(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("pathvqa", "pathmmu"), required=True)
    parser.add_argument("--data-dir", default=Path("data"), type=Path)
    parser.add_argument("--cache-dir", default=Path(".cache/fusion"), type=Path)
    parser.add_argument("--checkpoint-root", default=Path("checkpoints"), type=Path)
    parser.add_argument("--encoder", default=Path("checkpoints/conch/pytorch_model.bin"), type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="A new PathMMU checkpoint (.pt) or PathVQA ensemble selection (.json)",
    )
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--microbatch", default=4, type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.microbatch < 1:
        parser.error("--microbatch must be positive")
    manifest = json.loads(
        (Path(__file__).resolve().parents[2] / "checkpoints/manifest.json").read_text()
    )
    checkpoints = {record["run"]: record for record in manifest["selected_checkpoints"]}
    rows = load_rows(args.data_dir, args.dataset, args.split)
    method = pathvqa_result if args.dataset == "pathvqa" else pathmmu_result
    metrics, predictions = method(args, rows, manifest, checkpoints, device_for(args.device))
    run = manifest["pathvqa_ensemble" if args.dataset == "pathvqa" else "pathmmu_text_adaptation"][
        "run"
    ]
    if args.checkpoint:
        run = "pathvqa-five-view-ensemble" if args.dataset == "pathvqa" else "pathmmu-text-tuned"
    default_output = args.checkpoint.parent if args.checkpoint else Path("runs/selected") / run
    output = (args.run_dir or default_output) / args.split
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    (output / "metrics.json").write_text(
        json.dumps({"run": run, "split": args.split, **metrics}, indent=2) + "\n"
    )
    print(
        f"{run} {args.split}: {metrics['correct']}/{metrics['total']} ({100 * metrics['accuracy']:.2f}%)"
    )
