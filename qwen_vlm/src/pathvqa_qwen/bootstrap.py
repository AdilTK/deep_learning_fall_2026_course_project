"""95% bootstrap confidence intervals over questions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

N_RESAMPLES = 1000


def ci(x: Sequence[float], rng: np.random.Generator, n: int = N_RESAMPLES) -> list[float | None]:
    """Mean and 95% percentile bootstrap CI of per-question scores, in percent: ``[mean, low, high]``.

    ``x`` holds one score per question (bools or 0/1, or fractions such as token recall). The CI resamples
    questions with replacement ``n`` times from ``rng``. All reported numbers draw from
    ``np.random.default_rng(0)``, and successive metrics of one file share that generator in a fixed order (see
    :func:`pathvqa_qwen.scoring.score_items`), so they reproduce exactly. Returns ``[None, None, None]`` for empty
    input.
    """
    a = np.asarray(x, dtype=float)
    if len(a) == 0:
        return [None, None, None]
    idx = rng.integers(0, len(a), size=(n, len(a)))
    lo, hi = np.percentile(a[idx].mean(1), [2.5, 97.5])
    return [100 * a.mean(), 100 * lo, 100 * hi]


def fmt(v: Sequence[float | None] | None) -> str:
    """``[mean, lo, hi]`` -> ``"65.8 [63.0, 68.5]"``."""
    return f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]" if v and v[0] is not None else "-"
