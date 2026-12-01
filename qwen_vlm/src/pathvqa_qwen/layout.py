"""Where every pipeline file lives. Large files go under ``$PVQ_WORK_DIR``, small summaries under ``results/``.

    work/phase1/raw/<model>_shard<i>of<n>.jsonl        Phase 1 raw outputs
    work/phase1/judge/shard<i>of<n>.jsonl              Phase 1 judge verdicts
    work/phase1/scored/<model>.jsonl                   Phase 1 per-item scores
    work/predictions/baseline/qwen35-<size>_<ds>_test.jsonl
    work/predictions/val/<run>/checkpoint-<N>.jsonl    validation predictions, one file per checkpoint
    work/predictions/test/<run>_<ds>_test.jsonl
    work/judge/<name>.jsonl                            Phase 2 judge verdicts per prediction file
    work/scores/<name>.items.jsonl                     Phase 2 per-item scores
    results/scores/<name>.json                         Phase 2 metric summaries (test + baseline)
    results/phase1/summary.json                        Phase 1 metric summary

``<run>`` is ``e1_qwen35-4b`` and similar. ``<name>`` is a prediction file's base name (for validation files,
``<run>_checkpoint-<N>``).
"""

from __future__ import annotations

from pathlib import Path

from . import paths

EXPS = ("E1", "E2", "E3")
SIZES = ("4B", "9B")
DATASETS = ("pathmmu", "pathvqa")


def run_name(exp: str, size: str) -> str:
    """``("E1", "4B")`` -> ``"e1_qwen35-4b"``."""
    return f"{exp.lower()}_qwen35-{size.lower()}"


def label(prefix: str) -> str:
    """Score-file prefix -> model label: ``qwen35-4b`` -> ``4B_baseline``, ``e1_qwen35-9b`` -> ``9B_E1``."""
    if prefix.startswith("qwen35-"):
        return f"{prefix[-2:].upper()}_baseline"
    exp, size = prefix.split("_qwen35-")
    return f"{size.upper()}_{exp.upper()}"


def baseline_pred(size: str, ds: str) -> Path:
    return paths.WORK / "predictions" / "baseline" / f"qwen35-{size.lower()}_{ds}_test.jsonl"


def val_pred(run: str, ckpt: str) -> Path:
    return paths.WORK / "predictions" / "val" / run / f"{Path(ckpt).name}.jsonl"


def test_pred(run: str, ds: str) -> Path:
    return paths.WORK / "predictions" / "test" / f"{run}_{ds}_test.jsonl"


def score_name(pred_file: str | Path) -> str:
    """Name used for a prediction file's judge/score files; validation files get their run as a prefix."""
    p = Path(pred_file)
    return f"{p.parent.name}_{p.stem}" if p.stem.startswith("checkpoint-") else p.stem


def judge_file(name: str) -> Path:
    return paths.WORK / "judge" / f"{name}.jsonl"


def items_file(name: str) -> Path:
    return paths.WORK / "scores" / f"{name}.items.jsonl"


def score_json(name: str) -> Path:
    """Test/baseline summaries go to ``results/scores``, validation summaries to ``work/scores``."""
    base = paths.WORK / "scores" if "_checkpoint-" in name else paths.RESULTS / "scores"
    return base / f"{name}.json"


def phase1_dir() -> Path:
    return paths.WORK / "phase1"
