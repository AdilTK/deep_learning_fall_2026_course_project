"""Data: the pinned Hugging Face dataset, image export, and the JSONL files both phases read.

Dataset: ``nursultandev/pathmmu-pathvqa``, pinned to a revision in ``configs/data.yaml``.

- Phase 2 uses the ``pathmmu_trainable`` and ``pathvqa`` configs, written as ms-swift JSONL:
  ``data/{pathmmu,pathvqa}_{train,val,test}.jsonl`` plus images under ``data/images/{dataset}/{split}/``. Each row
  has ``messages`` (prompt + target), ``images``, ``id``, ``question_type``, and for PathMMU ``source``,
  ``answer_letter`` and ``options``.
- Phase 1 uses the original ``pathmmu`` test split and ``pathvqa`` test, written as
  ``data/zeroshot/{pathmmu,pathvqa}_test.jsonl`` with images (downscaled to at most 1536x1536 pixels).
  Questions without an image are dropped at inference time.
"""

from __future__ import annotations

import glob
import io
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from PIL import Image

from . import prompts

PHASE2_CONFIGS = {"pathmmu": "pathmmu_trainable", "pathvqa": "pathvqa"}
PHASE2_SPLITS = {"train": "train", "val": "validation", "test": "test"}
EXPECTED_ROWS = {"pathmmu": (8392, 704, 1165), "pathvqa": (19654, 6259, 6719)}
ZEROSHOT_MAX_PIXELS = 1536 * 1536  # a few original PathMMU images are ~15 MP, past the context window


def parquet_rows(src: Path, config: str, hf_split: str) -> Iterator[dict[str, Any]]:
    """Rows of one config/split from the downloaded parquet files (``<src>/data/<config>/<split>-*.parquet``)."""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(src / "data" / config / f"{hf_split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files for {config}/{hf_split} under {src}/data")
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=256):
            yield from batch.to_pylist()


def sample_rows(sample_dir: Path, dataset: str, split: str) -> Iterator[dict[str, Any]]:
    """Rows of the small committed sample (``data/sample/``), in the same format as :func:`parquet_rows`."""
    with open(sample_dir / f"{dataset}_{split}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            with open(sample_dir / r.pop("image_file"), "rb") as im:
                r["image"] = {"bytes": im.read()}
            yield r


def save_image_rgb(b: bytes, path: Path) -> None:
    """Write an image as RGB JPEG. An RGB JPEG is copied byte for byte, and anything else (CMYK, PNG) is converted."""
    if path.exists():
        return
    im = Image.open(io.BytesIO(b))
    if im.format == "JPEG" and im.mode == "RGB":
        path.write_bytes(b)
    else:
        im.convert("RGB").save(path, quality=95)


def swift_record(dataset: str, r: dict[str, Any], image_path: Path) -> dict[str, Any]:
    """One ms-swift training/inference row (Phase 2 prompt and target).

    The PathMMU target is ``options[answer_index]`` (e.g. ``"C) Eosinophils"``), not ``answer``, because some
    ``answer`` values are a bare letter.
    """
    rec: dict[str, Any] = {"id": r["id"], "question_type": r["question_type"]}
    if dataset == "pathmmu":
        opts = list(r["options"])
        prompt = prompts.pathmmu_prompt(r["question"], opts)
        target = opts[r["answer_index"]]
        assert target[0] == r["answer_letter"], r["id"]
        rec.update(source=r["source"], answer_letter=r["answer_letter"], options=opts)
    else:
        prompt = prompts.pathvqa_prompt(r["question"])
        target = r["answer"].strip()
    return {
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
        "images": [str(image_path)],
        **rec,
    }


def build_phase2(rows_fn, out_dir: Path, check_counts: bool = True) -> dict[str, Any]:
    """Write the Phase 2 ms-swift JSONL files and images and return a per-split summary.

    ``rows_fn(dataset, split)`` yields dataset rows, from :func:`parquet_rows` or :func:`sample_rows`. With
    ``check_counts`` the row counts must match the published split sizes.
    """
    summary = {}
    for dataset in PHASE2_CONFIGS:
        for (split, _), expected in zip(PHASE2_SPLITS.items(), EXPECTED_ROWS[dataset], strict=True):
            img_dir = out_dir / "images" / dataset / split
            img_dir.mkdir(parents=True, exist_ok=True)
            n, types, n_opts, sources, odd, images = 0, Counter(), Counter(), Counter(), 0, set()
            with open(out_dir / f"{dataset}_{split}.jsonl", "w") as f:
                for r in rows_fn(dataset, split):
                    path = img_dir / f"{r['image_sha256']}.jpg"
                    save_image_rgb(r["image"]["bytes"], path)
                    images.add(r["image_sha256"])
                    rec = swift_record(dataset, r, path)
                    if dataset == "pathmmu":
                        odd += sum(not re.match(r"^[A-P]\) ", o) for o in rec["options"])
                        n_opts[len(rec["options"])] += 1
                        sources[r["source"]] += 1
                    types[r["question_type"]] += 1
                    f.write(json.dumps(rec) + "\n")
                    n += 1
            if check_counts:
                assert n == expected, f"{dataset} {split}: {n} rows, expected {expected}"
            summary[f"{dataset}_{split}"] = {
                "rows": n,
                "images": len(images),
                "question_types": dict(types),
                "option_counts": dict(sorted(n_opts.items())),
                "sources": dict(sources),
                "options_without_letter_prefix": odd,
            }
    return summary


def build_zeroshot(rows_fn, out_dir: Path) -> dict[str, int]:
    """Write the Phase 1 items (``data/zeroshot/{pathmmu,pathvqa}_test.jsonl``) and images.

    ``rows_fn(dataset)`` yields rows of the original ``pathmmu`` test split or the ``pathvqa`` test split. Images
    larger than 1536x1536 pixels are downscaled (bicubic, aspect kept). Rows without an image keep
    ``image: null``.
    """
    counts = {}
    for dataset in ("pathmmu", "pathvqa"):
        img_dir = out_dir / "images" / dataset
        img_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(out_dir / f"{dataset}_test.jsonl", "w") as fo:
            for r in rows_fn(dataset):
                img, path = r.get("image"), None
                if isinstance(img, dict) and img.get("bytes"):
                    im = Image.open(io.BytesIO(img["bytes"]))
                    ext = (im.format or "PNG").lower().replace("jpeg", "jpg")
                    path = img_dir / f"{r.get('image_sha256') or r['image_id']}.{ext}"
                    if not path.exists():
                        npx = im.size[0] * im.size[1]
                        if npx > ZEROSHOT_MAX_PIXELS:
                            s = (ZEROSHOT_MAX_PIXELS / npx) ** 0.5
                            im.convert("RGB").resize((int(im.size[0] * s), int(im.size[1] * s)), Image.BICUBIC).save(
                                path
                            )
                        else:
                            path.write_bytes(img["bytes"])
                fo.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "benchmark": dataset,
                            "source": r["source"],
                            "question_type": r["question_type"],
                            "question": r["question"],
                            "options": list(r["options"]) if r.get("options") is not None else [],
                            "answer": r["answer"],
                            "image": str(path) if path else None,
                        }
                    )
                    + "\n"
                )
                n += 1
        counts[dataset] = n
    return counts


def write_json(obj: Any, path: str | os.PathLike) -> None:
    """Write JSON atomically: to ``<path>.tmp``, then rename."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
