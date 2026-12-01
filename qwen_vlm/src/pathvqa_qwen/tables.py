"""Result tables: CSV, Markdown and PNG, built from the score summaries in ``results/``.

Phase 2 tables read ``results/scores/<name>_{pathmmu,pathvqa}_test.json`` (written by ``scripts/score.py``).
The Phase 1 table reads ``results/phase1/summary.json`` (written by ``scripts/score_zeroshot.py``).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .scoring import SOURCES

# (model label, setting, score-file prefix) for the 8 Phase 2 models
PHASE2_MODELS = [
    ("4B_baseline", "Baseline", "qwen35-4b"),
    ("4B_E1", "E1: PathVQA", "e1_qwen35-4b"),
    ("4B_E2", "E2: PathMMU", "e2_qwen35-4b"),
    ("4B_E3", "E3: PathMMU → PathVQA", "e3_qwen35-4b"),
    ("9B_baseline", "Baseline", "qwen35-9b"),
    ("9B_E1", "E1: PathVQA", "e1_qwen35-9b"),
    ("9B_E2", "E2: PathMMU", "e2_qwen35-9b"),
    ("9B_E3", "E3: PathMMU → PathVQA", "e3_qwen35-9b"),
]
PHASE1_MODELS = [
    ("p1_4B", "qwen3.5-4b", "Qwen3.5-4B"),
    ("p1_4B_think", "qwen3.5-4b-think", "Qwen3.5-4B (thinking)"),
    ("p1_9B", "qwen3.5-9b", "Qwen3.5-9B"),
    ("p1_9B_think", "qwen3.5-9b-think", "Qwen3.5-9B (thinking)"),
    ("p1_pathoR1", "patho-r1-7b", "Patho-R1-7B"),
]
PATHVQA_METRICS = [
    ("total", "Total (yes/no + judge)"),
    ("yes_no_acc", "Yes/no acc"),
    ("open_judge", "Open: LLM judge"),
    ("open_em", "Open: exact match"),
    ("open_recall", "Open: token recall"),
    ("open_f1", "Open: token F1"),
]


def _load(scores_dir: Path, prefix: str, ds: str) -> dict[str, Any]:
    with open(scores_dir / f"{prefix}_{ds}_test.json") as f:
        return json.load(f)


def phase2_rows(scores_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One row per model for the PathMMU and PathVQA test tables. Every metric is ``[mean, lo, hi]`` in %."""
    mmu, vqa = [], []
    for label, setting, prefix in PHASE2_MODELS:
        r = _load(scores_dir, prefix, "pathmmu")
        mmu.append(
            {
                "model": label,
                "size": label[:2],
                "setting": setting,
                "accuracy": r["accuracy"],
                **{s: r[s][:3] for s in SOURCES},
                "unparseable": r["unparseable"],
            }
        )
        r = _load(scores_dir, prefix, "pathvqa")
        assert r["judge_missing"] == 0 and r["judge_not_exact"] == 0, prefix
        vqa.append(
            {
                "model": label,
                "size": label[:2],
                "setting": setting,
                **{k: r[k] for k, _ in PATHVQA_METRICS},
                "unparseable_yes_no": r["unparseable_yes_no"],
            }
        )
    return mmu, vqa


def phase1_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Phase 1 zero-shot rows (accuracy %), with both averages over the two benchmarks (open-ended scored by judge).

    ``avg_question`` weights every test question equally. ``avg_benchmark`` is the mean of the two benchmark scores.
    """
    rows = []
    for label, key, pretty in PHASE1_MODELS:
        s = summary[key]
        a, b = s["pathmmu"], s["pathvqa_judge"]
        rows.append(
            {
                "model": label,
                "name": pretty,
                "pathmmu": a["acc"],
                **{f"pathmmu_{src}": s[f"pathmmu/{src}"]["acc"] for src in SOURCES},
                "pathvqa_yesno": s["pathvqa_yesno"]["acc"],
                "pathvqa_open_em": s["pathvqa_open"]["acc"],
                "pathvqa_open_recall": s["pathvqa_open_recall"]["acc"],
                "pathvqa_open_judge": s["pathvqa_open_judge"]["acc"],
                "pathvqa_judge": b["acc"],
                "avg_question": 100 * (a["correct"] + b["correct"]) / (a["n"] + b["n"]),
                "avg_benchmark": (a["acc"] + b["acc"]) / 2,
                "unparsed_pathmmu": a["unparsed"],
                "unparsed_pathvqa": s["pathvqa"]["unparsed"],
            }
        )
    return rows


def _flat(row: dict[str, Any]) -> dict[str, Any]:
    """Expand ``[mean, lo, hi]`` cells into ``x``, ``x_lo``, ``x_hi`` columns (rounded to 2 decimals)."""
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, list):
            out[k], out[f"{k}_lo"], out[f"{k}_hi"] = (round(x, 2) for x in v)
        else:
            out[k] = round(v, 2) if isinstance(v, float) else v
    return out


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write table rows to CSV (CIs as separate ``_lo``/``_hi`` columns)."""
    flat = [_flat(r) for r in rows]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)


INK, MUTED, RULE, BAND, SURFACE = "#1f1f1e", "#6b6a64", "#d9d8d2", "#f1f0ec", "#fcfcfb"


def draw(
    title: str,
    note: str,
    cols: Sequence[str],
    rows: Sequence[tuple[str, str, Sequence[tuple[float, Sequence[float] | None]]]],
    out: Path,
    widths: Sequence[float],
    group_size: int = 4,
) -> None:
    """Draw a table as a PNG: rows are ``(group label, row label, [(value, ci or None), ...])``.

    The group label is shown on a group's first row. Baseline rows are shaded, and the best value per column within
    a group is bold.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rows)
    fig_w, row_h = sum(widths), 0.42
    height = 1.25 + row_h * (n + 1) + 0.45
    fig = plt.figure(figsize=(fig_w, height), facecolor=SURFACE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")

    def y(inches: float) -> float:
        return 1 - inches / height

    xs = [sum(widths[:i]) / fig_w for i in range(len(widths) + 1)]
    ax.text(0.25 / fig_w, y(0.4), title, fontsize=14, color=INK, weight="bold", va="center")
    ax.text(0.25 / fig_w, y(0.8), note, fontsize=9, color=MUTED, va="center", linespacing=1.6)
    top = 1.15
    for i, c in enumerate(cols):
        x = xs[i] + (0.12 / fig_w if i < 2 else (xs[i + 1] - xs[i]) / 2)
        ax.text(x, y(top + row_h / 2), c, fontsize=10, color=MUTED, weight="bold", va="center",
                ha="left" if i < 2 else "center")  # fmt: skip
    edge = [0.15 / fig_w, 1 - 0.15 / fig_w]
    ax.plot(edge, [y(top + row_h)] * 2, color=INK, lw=1)
    best: dict[tuple[str, int], float] = {}
    for r, (_, _, vals) in enumerate(rows):
        g = rows[r - r % group_size][0]
        for j, (v, _) in enumerate(vals):
            best[(g, j)] = max(best.get((g, j), -1), v)
    for r, (group, label, vals) in enumerate(rows):
        g = rows[r - r % group_size][0]
        yc = y(top + row_h * (r + 1.5))
        if r % group_size == 0 and r:
            ax.plot(edge, [y(top + row_h * (r + 1))] * 2, color=RULE, lw=1)
        if label.startswith("Baseline"):
            ax.add_patch(plt.Rectangle((edge[0], y(top + row_h * (r + 2))), edge[1] - edge[0], row_h / height,
                                       color=BAND, zorder=0, lw=0))  # fmt: skip
        ax.text(xs[0] + 0.12 / fig_w, yc, group if r % group_size == 0 else "", fontsize=10, color=INK,
                va="center", weight="bold")  # fmt: skip
        ax.text(xs[1] + 0.12 / fig_w, yc, label, fontsize=10, color=INK, va="center")
        for j, (v, ci) in enumerate(vals):
            xc = (xs[j + 2] + xs[j + 3]) / 2
            weight = "bold" if abs(v - best[(g, j)]) < 1e-9 else "normal"
            if ci:
                ax.text(xc, yc + 0.07 / height, f"{v:.1f}", fontsize=10.5, color=INK, va="center", ha="center",
                        weight=weight)  # fmt: skip
                ax.text(xc, yc - 0.12 / height, f"[{ci[0]:.1f}, {ci[1]:.1f}]", fontsize=7.5, color=MUTED,
                        va="center", ha="center")  # fmt: skip
            else:
                ax.text(xc, yc, f"{v:.1f}", fontsize=10.5, color=INK, va="center", ha="center", weight=weight)
    ax.plot(edge, [y(top + row_h * (n + 1))] * 2, color=INK, lw=1)
    ax.set_xlim(0, 1)  # the band patches would otherwise autoscale the axes
    ax.set_ylim(0, 1)
    fig.savefig(out, dpi=200)
    plt.close(fig)
