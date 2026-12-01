"""Phase 1: score all raw zero-shot outputs (and judge verdicts, if present).

Reads work/phase1/raw/*_shard*of*.jsonl (smoke files skipped) and work/phase1/judge/shard*of*.jsonl. Writes the
per-item records to work/phase1/scored/<model>.jsonl and the summary to results/phase1/summary.json.

Usage: python scripts/score_zeroshot.py [--raw-dir DIR] [--judge-dir DIR]
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

from pathvqa_qwen import data, layout, paths, zeroshot_scoring
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=layout.phase1_dir() / "raw")
    ap.add_argument("--judge-dir", type=Path, default=layout.phase1_dir() / "judge")
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "phase1" / "summary.json")
    args = ap.parse_args()
    set_seed(EVAL_SEED, "score_zeroshot")
    by_model = defaultdict(list)
    for p in sorted(glob.glob(str(args.raw_dir / "*_shard*of*.jsonl"))):
        if "_smoke" in p:
            continue
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                by_model[r["model"]].append(r)
    judged: dict[tuple[str, str], bool] = {}
    for p in glob.glob(str(args.judge_dir / "shard*of*.jsonl")):
        with open(p) as f:
            for r in map(json.loads, f):
                judged[r["model"], r["id"]] = r["judge_correct"]
    scored_dir = layout.phase1_dir() / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for model, rows in by_model.items():
        recs, s = zeroshot_scoring.summarize(rows, {i: v for (m, i), v in judged.items() if m == model})
        with open(scored_dir / f"{model}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        summary[model] = s
        print(f"\n== {model}  (truncated at max_tokens: {s['_truncated']})")
        for g, v in s.items():
            if not g.startswith("_"):
                print(f"  {g:28s} {v['acc']:6.2f}  ({v['correct']:g}/{v['n']}, unparsed {v['unparsed']})")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.write_json(summary, args.out)


if __name__ == "__main__":
    main()
