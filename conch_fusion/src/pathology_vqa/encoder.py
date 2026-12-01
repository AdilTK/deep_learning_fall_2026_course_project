import hashlib
import io
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor
from torch.nn.functional import normalize

from .datasets import file_digest
from .tokenize import canonicalize_text, chunk_text

CONCH_SHA256 = "40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c"
FEATURE_RECIPE = f"conch-v1-tf4-{CONCH_SHA256}"


def square_image(raw: bytes) -> Image.Image:
    """Orient the original image and pad it to a square on a white background."""
    with Image.open(io.BytesIO(raw)) as original:
        image = ImageOps.exif_transpose(original)
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        image = image.convert("RGB")
        side = max(image.size)
        square = Image.new("RGB", (side, side), "white")
        square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        return square


def pool_regions(tokens: Tensor, prefix_count: int = 1) -> Tensor:
    """Average neighboring 2-by-2 cells of the 28-by-28 visual token grid."""
    if tokens.ndim != 3 or tokens.shape[1:] != (784 + prefix_count, 768):
        raise ValueError("Expected a 28 × 28 CONCH feature grid")
    b = len(tokens)
    return tokens[:, prefix_count:].reshape(b, 14, 2, 14, 2, 768).mean((2, 4)).reshape(b, 196, 768)


class FrozenEncoder:
    """Extract native question and image tokens with the pretrained CONCH encoders."""

    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Download the CONCH encoder to {checkpoint} or pass --encoder")
        if file_digest(checkpoint) != CONCH_SHA256:
            raise ValueError("Encoder checksum differs from the original CONCH ViT-B/16 weights")
        from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize

        self.model, self.preprocess = create_model_from_pretrained(
            "conch_ViT-B-16", checkpoint_path=str(checkpoint), device="cpu"
        )
        self.model.text_decoder = None
        self.model.eval().requires_grad_(False).float().to(device)
        self.tokenizer = get_tokenizer()
        self.tokenize = tokenize
        self.device = device

    @torch.inference_mode()
    def images(self, images: list[bytes]) -> list[tuple[Tensor, Tensor]]:
        inputs = torch.stack([self.preprocess(square_image(raw)) for raw in images]).to(self.device)
        trunk = self.model.visual.trunk
        patches = pool_regions(trunk.forward_features(inputs), trunk.num_prefix_tokens).cpu()
        pooled = self.model.encode_image(inputs, proj_contrast=True, normalize=True).cpu()
        return list(zip(pooled, patches, strict=True))

    @torch.inference_mode()
    def texts(self, texts: list[str], keep_tokens: bool) -> list[tuple[Tensor, Tensor | None]]:
        return [
            (pooled.cpu(), hidden.cpu() if hidden is not None else None)
            for pooled, hidden in self.text_values(texts, keep_tokens)
        ]

    def text_values(
        self, texts: list[str], keep_tokens: bool, chunk_batch: int = 16
    ) -> list[tuple[Tensor, Tensor | None]]:
        """Encode text without detaching when the final text blocks are being tuned."""
        grouped = [chunk_text(t, self.tokenizer) for t in texts]
        chunks = [chunk for group in grouped for chunk in group]
        pools = []
        native = []
        for i in range(0, len(chunks), chunk_batch):
            group = chunks[i : i + chunk_batch]
            texts_batch = [c["text"] for c in group]
            ids = self.tokenize(self.tokenizer, texts_batch)
            if ids.shape != (len(group), 128):
                raise ValueError("Unexpected CONCH tokenized text shape")
            for j, text in enumerate(texts_batch):
                original = self.tokenizer(
                    text, add_special_tokens=True, padding=False, truncation=False
                )["input_ids"]
                if ids[j, : len(original)].tolist() != original or ids[j, len(original) :].any():
                    raise ValueError("CONCH tokenizer truncated a question or option")
            pooled, states = self.model._encode_text(
                ids.to(self.device), normalize=True, embed_cls=True
            )
            pools.extend(pooled.unbind(0))
            if keep_tokens:
                native.extend(h[: c["token_count"]] for h, c in zip(states, group, strict=True))
        result = []
        offset = 0
        for group in grouped:
            end = offset + len(group)
            pooled = pools[offset]
            if len(group) > 1:
                weight = torch.tensor(
                    [c["content_tokens"] for c in group], dtype=torch.float32, device=self.device
                )
                average = (torch.stack(pools[offset:end]) * weight[:, None]).sum(0) / weight.sum()
                pooled = normalize(average, dim=0)
            result.append((pooled, torch.cat(native[offset:end]) if keep_tokens else None))
            offset = end
        return result


class FeatureStore:
    """Cache immutable float32 features by image checksum or canonical text."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(directory / f"{FEATURE_RECIPE}.sqlite3", timeout=120)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS features (kind TEXT, key TEXT, pooled BLOB NOT NULL, tokens BLOB, PRIMARY KEY(kind,key))"
        )

    def close(self) -> None:
        self.db.close()

    def contains(self, kind: str, key: str) -> bool:
        return (
            self.db.execute("SELECT 1 FROM features WHERE kind=? AND key=?", (kind, key)).fetchone()
            is not None
        )

    def get(self, kind: str, key: str) -> tuple[Tensor, Tensor | None]:
        row = self.db.execute(
            "SELECT pooled, tokens FROM features WHERE kind=? AND key=?", (kind, key)
        ).fetchone()
        if row is None:
            raise KeyError(f"Missing {kind} feature: {key}")
        pooled = torch.from_numpy(np.frombuffer(row[0], dtype="<f4").copy()).reshape(512)
        tokens = (
            torch.from_numpy(np.frombuffer(row[1], dtype="<f4").copy()).reshape(-1, 768)
            if row[1] is not None
            else None
        )
        return pooled, tokens

    def put_many(
        self, kind: str, keys: list[str], values: list[tuple[Tensor, Tensor | None]]
    ) -> None:
        records = []
        for key, (pooled, tokens) in zip(keys, values, strict=True):
            if pooled.shape != (512,) or not pooled.isfinite().all():
                raise ValueError(f"Invalid pooled {kind} features")
            if tokens is not None and (
                tokens.ndim != 2 or tokens.shape[1] != 768 or not tokens.isfinite().all()
            ):
                raise ValueError(f"Invalid native {kind} features")
            records.append(
                (
                    kind,
                    key,
                    pooled.numpy().astype("<f4", copy=False).tobytes(),
                    tokens.numpy().astype("<f4", copy=False).tobytes()
                    if tokens is not None
                    else None,
                )
            )
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO features VALUES (?, ?, ?, ?)", records)


def joint_text(question: str, option: str) -> str:
    return canonicalize_text(f"Question: {question} Candidate answer: {option}")


def prepare_features(
    rows: list[dict],
    dataset_root: Path,
    store: FeatureStore,
    checkpoint: Path,
    device: torch.device,
    encoder_factory: Callable[[Path, torch.device], FrozenEncoder] = FrozenEncoder,
    *,
    images_only: bool = False,
) -> None:
    images = {}
    questions = {}
    pairs = {}
    root_path = dataset_root.resolve()
    for row in rows:
        images[row["image_sha256"]] = row["image"]
        if images_only:
            continue
        question = canonicalize_text(row["question"])
        questions[question] = None
        for option in row.get("option_bodies") or []:
            body = canonicalize_text(option)
            pairs[body] = pairs[joint_text(question, body)] = None
    encoder = None
    for kind, entries, size in (
        ("image", images, 4),
        ("question", questions, 16),
        ("option", pairs, 16),
    ):
        missing = [key for key in entries if not store.contains(kind, key)]
        if missing and encoder is None:
            encoder = encoder_factory(checkpoint, device)
        for start in range(0, len(missing), size):
            keys = missing[start : start + size]
            if kind == "image":
                raws = []
                for key in keys:
                    path = (root_path / images[key]).resolve()
                    if not path.is_relative_to(root_path):
                        raise ValueError(f"Image path is outside dataset: {path}")
                    raw = path.read_bytes()
                    if hashlib.sha256(raw).hexdigest() != key:
                        raise ValueError(f"Incorrect image checksum: {path}")
                    raws.append(raw)
                values = encoder.images(raws)
            else:
                values = encoder.texts(keys, keep_tokens=kind == "question")
            store.put_many(kind, keys, values)
            if start % 512 == 0:
                print(
                    f"Cached {kind} features: {min(start + size, len(missing))}/{len(missing)}",
                    flush=True,
                )
