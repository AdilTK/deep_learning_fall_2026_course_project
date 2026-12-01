"""Bootstrap CI determinism (seed 0, 1,000 resamples)."""

from __future__ import annotations

import numpy as np

from pathvqa_qwen.bootstrap import ci, fmt

X = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1] * 20


def test_same_seed_same_interval() -> None:
    assert ci(X, np.random.default_rng(0)) == ci(X, np.random.default_rng(0))


def test_interval_contains_mean_and_changes_with_seed() -> None:
    m, lo, hi = ci(X, np.random.default_rng(0))
    assert m == 70.0 and lo < m < hi
    assert (lo, hi) != tuple(ci(X, np.random.default_rng(1))[1:])


def test_shared_generator_order_matters() -> None:
    # successive metrics share one generator, so the second CI depends on the first draw (fixed order in scoring)
    rng = np.random.default_rng(0)
    first, second = ci(X, rng), ci(X, rng)
    assert first[0] == second[0] and first[1:] != second[1:]


def test_degenerate_inputs() -> None:
    assert ci([], np.random.default_rng(0)) == [None, None, None]
    assert ci([1, 1, 1], np.random.default_rng(0)) == [100.0, 100.0, 100.0]
    assert fmt([65.81, 63.04, 68.49]) == "65.8 [63.0, 68.5]" and fmt(None) == "-"
