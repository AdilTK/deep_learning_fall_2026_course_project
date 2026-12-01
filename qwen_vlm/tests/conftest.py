"""Shared fixtures: the committed sample built into a temporary data directory."""

from __future__ import annotations

from pathlib import Path

import pytest

from pathvqa_qwen import data, paths


@pytest.fixture(scope="session")
def sample_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Phase 2 JSONL + images built from data/sample/ (20 questions per split)."""
    out = tmp_path_factory.mktemp("sample_data")
    data.build_phase2(lambda ds, split: data.sample_rows(paths.SAMPLE, ds, split), out, check_counts=False)
    return out
