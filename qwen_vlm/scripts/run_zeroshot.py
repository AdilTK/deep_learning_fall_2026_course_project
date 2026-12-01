"""Phase 1: run one zero-shot model on one shard of PathMMU test + PathVQA test (vLLM, greedy, 1 GPU).

Questions without an image are dropped (it is an image VQA benchmark). The output is
work/phase1/raw/<model>_shard<i>of<n>.jsonl, and an existing file is skipped.

Usage: python scripts/run_zeroshot.py --config zeroshot/qwen35_4b --shard 0 --nshards 4 [--limit 20]
"""

from __future__ import annotations

import argparse
import json
import time

from pathvqa_qwen import config, inference, layout, paths
from pathvqa_qwen.seeding import set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=None, help="default: from the config (4)")
    ap.add_argument("--limit", type=int, default=0, help="questions per benchmark (smoke tests)")
    ap.add_argument("--tag", default="", help="output name suffix, e.g. _smoke")
    args = ap.parse_args()
    cfg = config.load(args.config)
    nshards = args.nshards or cfg["nshards"]
    set_seed(cfg["engine"]["seed"], "run_zeroshot")
    out_dir = layout.phase1_dir() / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{cfg['name']}{args.tag}_shard{args.shard}of{nshards}.jsonl"
    if out.exists() and not args.limit:
        print(f"[skip] {out} exists")
        return
    items = []
    for b in cfg["benchmarks"]:
        with open(paths.DATA / "zeroshot" / f"{b}.jsonl") as f:
            rows = [json.loads(line) for line in f]
        rows = [r for r in rows if r["image"]][args.shard :: nshards]
        items += rows[: args.limit] if args.limit else rows
    print(f"[{cfg['name']}] shard {args.shard}/{nshards}: {len(items)} items", flush=True)
    t0 = time.time()
    rows = inference.run_zeroshot(items, cfg, media_dir=str(paths.DATA))
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(out)
    ntok = sum(r["n_tokens"] for r in rows)
    print(f"[{cfg['name']}] {len(rows)} items in {(time.time() - t0) / 60:.1f} min, {ntok} tokens -> {out}")


if __name__ == "__main__":
    main()
