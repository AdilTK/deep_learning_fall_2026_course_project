"""Checkpoint selection on validation predictions (cheap metrics only; the judge is kept for test).

- PathMMU runs (E2): multiple-choice accuracy.
- PathVQA runs (E1, E3): (yes/no accuracy + open-ended exact match) / 2.
- Ties go to the earlier checkpoint.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def selection_score(summary: dict[str, Any]) -> float:
    """Validation score of one checkpoint, from its :func:`pathvqa_qwen.scoring.score_items` summary."""
    return summary["accuracy"][0] if summary["dataset"] == "pathmmu" else summary["select_score"]


def choose(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The best row by ``score``. ``rows`` must be ordered by step, and on ties the first (earliest) wins."""
    return max(rows, key=lambda r: r["score"])


def metric_name(dataset: str) -> str:
    """Human-readable selection metric."""
    return "accuracy" if dataset == "pathmmu" else "(yes/no acc + open EM) / 2"
