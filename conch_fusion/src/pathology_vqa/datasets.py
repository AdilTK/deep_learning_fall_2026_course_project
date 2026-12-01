"""Prepare the PathVQA and PathMMU splits used by the CONCH fusion models."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

SPLITS = ("train", "validation", "test")
COUNTS = {
    "pathvqa": {"train": (19654, 2599), "validation": (6253, 831), "test": (6719, 858)},
    "pathmmu": {"train": (8392, 6340), "validation": (704, 510), "test": (1165, 864)},
}
SHARED_IMAGE = "9d42f7a350c26196bde6ae708cb207d02d839eb736342d54947040dccd0946d8"


def normalize_answer(text: str) -> str:
    """Normalize case, Unicode and spacing for exact-match scoring."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def option_body(option: str, index: int) -> str:
    """Remove a matching choice label and preserve the original option order."""
    value = " ".join(option.split())
    prefix = re.match(r"^([A-Z])[.):]\s+", value)
    if prefix and prefix[1] == chr(65 + index):
        value = value[prefix.end() :]
    if not value:
        raise ValueError("Empty answer option")
    return value


def normalize_record(row: Mapping[str, Any], dataset: str, split: str) -> dict[str, Any]:
    """Keep the task inputs and labels while preserving the physical split."""
    if row["dataset"] not in {dataset, "pathmmu_trainable" if dataset == "pathmmu" else dataset}:
        raise ValueError(f"Unexpected dataset for {row['id']}")
    if row["split"] != split or not row["image_available"]:
        raise ValueError(f"Invalid split or missing image for {row['id']}")
    if not all(isinstance(row[k], str) and row[k].strip() for k in ("id", "question", "answer")):
        raise ValueError("Each question needs an ID, question and answer")
    digest = row["image_sha256"]
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError(f"Invalid image hash for {row['id']}")
    suffix = Path(row["image"].get("path") or "").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif"}:
        suffix = ".img"
    record = {
        "id": row["id"],
        "dataset": dataset,
        "split": split,
        "image": f"images/{digest}{suffix}",
        "image_sha256": digest,
        "question": row["question"],
        "answer": row["answer"],
        "canonical_answer": normalize_answer(row["answer"]),
        "question_type": row["question_type"],
        "source": row["source"],
        "options": row.get("options") or [],
        "option_bodies": [],
    }
    if dataset == "pathvqa":
        if record["question_type"] not in {"yes_no", "open_ended"} or record["options"]:
            raise ValueError(f"Invalid PathVQA question type or options for {row['id']}")
        return record
    options = record["options"]
    index = row["answer_index"]
    if not (2 <= len(options) <= 16 and type(index) is int and 0 <= index < len(options)):
        raise ValueError(f"Invalid choice index for {row['id']}")
    bodies = [option_body(option, i) for i, option in enumerate(options)]
    if (
        row["answer_letter"] != chr(65 + index)
        or " ".join(row["answer_text"].split()) != bodies[index]
    ):
        raise ValueError(f"Inconsistent choice label for {row['id']}")
    record.update(
        answer_index=index,
        answer_letter=row["answer_letter"],
        answer_text=bodies[index],
        option_bodies=bodies,
        canonical_answer=normalize_answer(bodies[index]),
    )
    return record


def file_digest(path: Path) -> str:
    """Hash a file without loading a full Parquet shard into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_excluded(record: Mapping[str, Any]) -> bool:
    """Drop the six PathVQA validation questions with an image shared with training."""
    return (
        record["dataset"] == "pathvqa"
        and record["split"] == "validation"
        and record["image_sha256"] == SHARED_IMAGE
    )


def shard_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Stream compressed image bytes alongside each question from a published shard."""
    import pyarrow.parquet as pq

    shard = pq.ParquetFile(path)
    columns = [
        name
        for name in shard.schema_arrow.names
        if name not in {"raw_metadata_json", "explanation"}
    ]
    for batch in shard.iter_batches(batch_size=16, columns=columns):
        yield from batch.to_pylist()


def write_image(path: Path, content: bytes, digest: str) -> None:
    if path.exists():
        if file_digest(path) != digest:
            raise ValueError(f"Image checksum mismatch: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def prepare_split(
    dataset: str,
    split: str,
    shards: Sequence[tuple[Path, str]],
    destination: Path,
) -> tuple[int, int]:
    """Write a JSONL manifest only after all rows and images pass validation."""
    directory = destination / dataset
    (directory / "images").mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    images: dict[str, str] = {}
    exclusions = 0
    with tempfile.NamedTemporaryFile(
        dir=directory, mode="w", encoding="utf-8", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            for path, digest in shards:
                if file_digest(path) != digest:
                    raise ValueError(f"Shard checksum mismatch: {path}")
                for row in shard_rows(path):
                    record = normalize_record(row, dataset, split)
                    image_hash = record["image_sha256"]
                    content = row["image"]["bytes"]
                    if content is None or hashlib.sha256(content).hexdigest() != image_hash:
                        raise ValueError(f"Image bytes differ for {row['id']}")
                    if is_excluded(record):
                        exclusions += 1
                        continue
                    if row["id"] in seen_ids:
                        raise ValueError(f"Duplicate question ID: {row['id']}")
                    if image_hash not in images:
                        write_image(directory / record["image"], content, image_hash)
                        images[image_hash] = record["image"]
                    record["image"] = images[image_hash]
                    stream.write(
                        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                    )
                    seen_ids.add(row["id"])
            count = (len(seen_ids), len(images))
            if count != COUNTS[dataset][split]:
                raise ValueError(
                    f"Expected {COUNTS[dataset][split]} questions/images, found {count}"
                )
            expected_exclusions = 6 if dataset == "pathvqa" and split == "validation" else 0
            if exclusions != expected_exclusions:
                raise ValueError(
                    f"Expected {expected_exclusions} validation exclusions, found {exclusions}"
                )
            stream.close()
            temp.replace(directory / f"{split}.jsonl")
        finally:
            stream.close()
            temp.unlink(missing_ok=True)
    return count
