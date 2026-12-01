"""Phase 2: score every checkpoint's validation predictions and pick the best one (cheap metrics; ties -> earlier).

Writes <run dir>/chosen.json (atomically) and prints the chosen checkpoint path. PathMMU runs are scored by accuracy,
PathVQA runs by (yes/no acc + open EM) / 2.

Usage: python scripts/select_checkpoint.py --exp E1 --size 4B
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pathvqa_qwen import config, data, layout, paths, selection, training
from pathvqa_qwen.scoring import score_file
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=["E1", "E2", "E3"])
    ap.add_argument("--size", required=True, choices=["4B", "9B"])
    args = ap.parse_args()
    set_seed(EVAL_SEED, "select_checkpoint")
    cfg = config.train_config(args.exp, args.size)
    run_dir, run = training.latest_run(cfg), layout.run_name(args.exp, args.size)
    rows = []
    for ck in training.checkpoints(run_dir):
        pred = layout.val_pred(run, ck)
        if not pred.exists():
            sys.exit(f"missing validation predictions {pred}")
        _, r = score_file(pred, paths.DATA / cfg["val_data"])
        row = {"checkpoint": ck, "score": selection.selection_score(r), "dataset": r["dataset"]}
        if r["dataset"] == "pathmmu":
            row["accuracy"] = r["accuracy"][0]
        else:
            row.update(yes_no_acc=r["yes_no_acc"][0], open_em=r["open_em"][0])
        rows.append(row)
        print(json.dumps(row), file=sys.stderr)
    best = selection.choose(rows)
    out = Path(run_dir) / "chosen.json"
    chosen = {"chosen": best["checkpoint"], "metric": selection.metric_name(best["dataset"]), "score": best["score"]}
    data.write_json({**chosen, "all": rows}, out)
    print(best["checkpoint"])


if __name__ == "__main__":
    main()
