"""Build the small committed sample in data/sample/ from the full Phase 2 download (run once; seed 0).

20 questions per split (pathmmu/pathvqa x train/val/test). PathVQA splits are balanced 10 yes/no + 10 open-ended.
Rows keep only the fields the pipeline reads, and images are copied byte for byte, never resized or re-encoded. To
stay small and respect the source terms (see the README, "Data"), it uses only RGB JPEGs under --max-kb,
skips PathMMU's PathCLS source (classification datasets with no-redistribution terms), and draws PathVQA questions
from as few images as possible.

Usage: python scripts/make_sample.py [--src $PVQ_DATA_DIR/hf] [--max-kb 60]
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

from PIL import Image

from pathvqa_qwen import data, paths
from pathvqa_qwen.seeding import EVAL_SEED, set_seed

KEEP = ["id", "source", "question_type", "question", "options", "answer", "answer_index", "answer_letter",
        "image_sha256", "image_id"]  # fmt: skip
N = 20


def ok_image(b: bytes, max_kb: int) -> bool:
    if len(b) > max_kb * 1024:
        return False
    im = Image.open(io.BytesIO(b))
    return im.format == "JPEG" and im.mode == "RGB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=paths.DATA / "hf")
    ap.add_argument("--max-kb", type=int, default=60)
    args = ap.parse_args()
    rng = random.Random(set_seed(EVAL_SEED, "make_sample"))
    out = paths.SAMPLE
    (out / "images").mkdir(parents=True, exist_ok=True)
    for ds, config in data.PHASE2_CONFIGS.items():
        for split, hf_split in data.PHASE2_SPLITS.items():
            rows = [r for r in data.parquet_rows(args.src, config, hf_split) if r["source"] != "PathCLS"]
            if ds == "pathmmu":
                rng.shuffle(rows)
                pick = []
                for r in rows:
                    if len(pick) == N:
                        break
                    if ok_image(r["image"]["bytes"], args.max_kb):
                        pick.append(r)
            else:  # whole images, in random order, until 10 yes/no + 10 open-ended questions are collected
                by_img: dict[str, list] = {}
                for r in rows:
                    by_img.setdefault(r["image_sha256"], []).append(r)
                imgs = sorted(by_img)
                rng.shuffle(imgs)
                pick, need = [], {"yes_no": N // 2, "open_ended": N // 2}
                for h in imgs:
                    if not any(need.values()):
                        break
                    if not ok_image(by_img[h][0]["image"]["bytes"], args.max_kb):
                        continue
                    for r in by_img[h]:
                        if need[r["question_type"]]:
                            need[r["question_type"]] -= 1
                            pick.append(r)
            assert len(pick) == N, (ds, split, len(pick))
            with open(out / f"{ds}_{split}.jsonl", "w") as f:
                for r in pick:
                    name = f"images/{r['image_sha256']}.jpg"
                    (out / name).write_bytes(r["image"]["bytes"])
                    rec = {k: r.get(k) for k in KEEP if k in r}
                    if rec.get("options") is not None:
                        rec["options"] = list(rec["options"])
                    f.write(json.dumps({**rec, "image_file": name}) + "\n")
            print(ds, split, len(pick))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"sample: {size / 2**20:.2f} MiB")


if __name__ == "__main__":
    main()
