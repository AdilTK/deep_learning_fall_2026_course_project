"""Turn the downloaded parquet files (or the committed sample) into the JSONL + image files both phases read.

Phase 2 writes $PVQ_DATA_DIR/{pathmmu,pathvqa}_{train,val,test}.jsonl and data/images/ (row counts checked against
the published split sizes). Phase 1 writes $PVQ_DATA_DIR/zeroshot/{pathmmu,pathvqa}_test.jsonl.

Usage:
    python scripts/prepare_data.py                    # Phase 2, from $PVQ_DATA_DIR/hf
    python scripts/prepare_data.py --zeroshot         # + Phase 1, from $PVQ_DATA_DIR/hf_zeroshot
    PVQ_DATA_DIR=work/sample_data python scripts/prepare_data.py --sample --zeroshot   # from data/sample (smoke run)
"""

from __future__ import annotations

import argparse
import json

from pathvqa_qwen import data, paths
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true", help="build from data/sample instead of the full download")
    ap.add_argument("--zeroshot", action="store_true", help="also build the Phase 1 items")
    args = ap.parse_args()
    set_seed(EVAL_SEED, "prepare_data")  # deterministic; logged for uniformity
    out = paths.DATA
    out.mkdir(parents=True, exist_ok=True)
    if args.sample:
        rows = lambda ds, split: data.sample_rows(paths.SAMPLE, ds, split)  # noqa: E731
    else:
        rows = lambda ds, split: data.parquet_rows(  # noqa: E731
            paths.DATA / "hf", data.PHASE2_CONFIGS[ds], data.PHASE2_SPLITS[split]
        )
    summary = data.build_phase2(rows, out, check_counts=not args.sample)
    for k, v in summary.items():
        print(f"{k:14s} {v['rows']:6,d} rows {v['images']:6,d} images  {v['question_types']}")
    data.write_json(summary, out / "data_summary.json")
    if args.zeroshot:
        if args.sample:  # the sample has no original-split PathMMU rows; the Phase 2 test sample stands in
            zrows = lambda ds: data.sample_rows(paths.SAMPLE, ds, "test")  # noqa: E731
        else:
            zrows = lambda ds: data.parquet_rows(paths.DATA / "hf_zeroshot", ds, "test")  # noqa: E731
        counts = data.build_zeroshot(zrows, out / "zeroshot")
        print("zero-shot items:", json.dumps(counts))


if __name__ == "__main__":
    main()
