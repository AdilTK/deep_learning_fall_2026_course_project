"""Plots from the committed CSVs: training/validation loss and validation selection scores per checkpoint."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

RUNS = [("E2", "E2: PathMMU"), ("E1", "E1: PathVQA"), ("E3", "E3: PathMMU → PathVQA")]
SIZES = ["4B", "9B"]
TRAIN, EVAL = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"


def _read(path: Path) -> list[dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def _chosen(val_csv: Path) -> dict[str, int]:
    return {r["run"]: int(r["step"]) for r in _read(val_csv) if r["chosen"] == "1"}


def loss_curves(training_log: Path, val_csv: Path, out: Path) -> None:
    """3x2 grid (E2/E1/E3 x 4B/9B): train and validation loss on a log scale, chosen checkpoint dashed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log = defaultdict(list)
    for r in _read(training_log):
        log[r["run"]].append(r)
    chosen = _chosen(val_csv)
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), facecolor=SURFACE)
    for i, (exp, title) in enumerate(RUNS):
        for j, size in enumerate(SIZES):
            run, ax = f"{size}_{exp}", axes[i][j]
            _style(ax)
            tr = [(int(r["step"]), float(r["train_loss"])) for r in log[run] if r["train_loss"]]
            ev = [(int(r["step"]), float(r["eval_loss"])) for r in log[run] if r["eval_loss"]]
            ax.plot(*zip(*tr, strict=True), color=TRAIN, lw=1.2, label="train loss")
            ax.plot(*zip(*ev, strict=True), color=EVAL, lw=2, marker="o", ms=5, label="validation loss",
                    markeredgecolor=SURFACE, markeredgewidth=1.5)  # fmt: skip
            if run in chosen:
                ax.axvline(chosen[run], color=MUTED, lw=1, ls="--")
                ax.annotate(f"chosen: step {chosen[run]}", (chosen[run], 0.97), xycoords=("data", "axes fraction"),
                            ha="left", va="top", fontsize=9, color=MUTED, xytext=(4, 0), textcoords="offset points")  # fmt: skip
            ax.set_title(f"{title}, Qwen3.5-{size}", fontsize=11, color=INK, loc="left")
            ax.set_yscale("log")
            ax.set_xlabel("step", fontsize=9, color=MUTED)
            ax.set_ylabel("loss (log scale)", fontsize=9, color=MUTED)
    axes[0][0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def val_scores(val_csv: Path, out: Path) -> None:
    """Validation selection score per checkpoint, one panel per dataset, 4B and 9B, chosen checkpoints marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _read(val_csv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    panels = [("pathmmu", ["E2"], "PathMMU validation accuracy (E2)"),
              ("pathvqa", ["E1", "E3"], "PathVQA validation: (yes/no acc + open EM) / 2 (E1, E3)")]  # fmt: skip
    colors = {"4B_E1": "#2a78d6", "9B_E1": "#123f7a", "4B_E3": "#eb6834", "9B_E3": "#9c3d10",
              "4B_E2": "#2a78d6", "9B_E2": "#123f7a"}  # fmt: skip
    for ax, (_ds, exps, title) in zip(axes, panels, strict=True):
        _style(ax)
        for exp in exps:
            for size in SIZES:
                run = f"{size}_{exp}"
                pts = [
                    (int(r["step"]), float(r["selection_score"]), r["chosen"] == "1") for r in rows if r["run"] == run
                ]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colors[run], lw=2, marker="o", ms=4,
                        label=run)  # fmt: skip
                for s, v, c in pts:
                    if c:
                        ax.plot(s, v, marker="o", ms=11, mfc="none", mec=colors[run], mew=1.5)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("step", fontsize=9, color=MUTED)
        ax.set_ylabel("validation score (%)", fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.text(0.01, 0.01, "open circle = chosen checkpoint", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)
