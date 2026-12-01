"""Plots from the committed CSVs: loss curves (all 6 runs) and validation scores per checkpoint.

Writes results/figures/{loss_curves,val_scores}.png.

Usage: python scripts/make_figures.py
"""

from __future__ import annotations

from pathvqa_qwen import figures, paths
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def main() -> None:
    set_seed(EVAL_SEED, "make_figures")  # nothing random; logged for uniformity
    out = paths.RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    log, val = paths.RESULTS / "training" / "training_log.csv", paths.RESULTS / "training" / "val_scores.csv"
    figures.loss_curves(log, val, out / "loss_curves.png")
    figures.val_scores(val, out / "val_scores.png")
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
