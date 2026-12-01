"""Phase 2: score swift-infer prediction files (PathMMU or PathVQA, detected from the first question).

Per-item scores go to work/scores/<name>.items.jsonl. Summaries with 95% bootstrap CIs (seed 0) go to
results/scores/<name>.json for test and baseline files, and to work/scores/ for validation files. PathVQA files use
the judge verdicts in work/judge/<name>.jsonl if present.

Usage: python scripts/score.py work/predictions/test/*.jsonl work/predictions/baseline/*.jsonl
"""

from __future__ import annotations

import argparse

from pathvqa_qwen import scoring
from pathvqa_qwen.bootstrap import fmt
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    set_seed(EVAL_SEED, "score")
    for path in args.files:
        name, r = scoring.score_file(path)
        if r["dataset"] == "pathmmu":
            per = " ".join(f"{s} {r[s][0]:.1f}" for s in scoring.SOURCES if r[s][0] is not None)
            print(f"{name}: acc {fmt(r['accuracy'])} | {per} | unparseable {r['unparseable']}/{r['n']}")
        else:
            j = f" | judge {fmt(r['open_judge'])} | total {fmt(r['total'])}" if "open_judge" in r else ""
            print(f"{name}: yes/no {fmt(r['yes_no_acc'])} (unparseable {r['unparseable_yes_no']}) | "
                  f"open EM {fmt(r['open_em'])} recall {fmt(r['open_recall'])} F1 {fmt(r['open_f1'])}{j}")  # fmt: skip


if __name__ == "__main__":
    main()
