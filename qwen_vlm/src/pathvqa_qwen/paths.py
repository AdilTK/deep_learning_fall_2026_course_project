"""Project directories. Every path can be overridden with an environment variable, so nothing is tied to one machine.

PVQ_ROOT         repository root (default: found from this file)
PVQ_DATA_DIR     prepared data: JSONL + images           (default: $PVQ_ROOT/data)
PVQ_MODELS_DIR   local copies of the HF model weights    (default: $PVQ_ROOT/models)
PVQ_OUTPUT_DIR   training runs, checkpoints, merged models (default: $PVQ_ROOT/output)
PVQ_WORK_DIR     raw predictions, judge verdicts, per-item scores; large, not committed (default: $PVQ_ROOT/work)
PVQ_RESULTS_DIR  small committed results: tables, score summaries, figures (default: $PVQ_ROOT/results)
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser() if v else default


ROOT: Path = _env_path("PVQ_ROOT", Path(__file__).resolve().parents[2])
DATA: Path = _env_path("PVQ_DATA_DIR", ROOT / "data")
MODELS: Path = _env_path("PVQ_MODELS_DIR", ROOT / "models")
OUTPUT: Path = _env_path("PVQ_OUTPUT_DIR", ROOT / "output")
WORK: Path = _env_path("PVQ_WORK_DIR", ROOT / "work")
RESULTS: Path = _env_path("PVQ_RESULTS_DIR", ROOT / "results")
CONFIGS: Path = ROOT / "configs"
SAMPLE: Path = ROOT / "data" / "sample"


def resolve_model(name: str) -> str:
    """Return a local weights directory for ``name`` if one exists, else ``name`` itself.

    ``name`` is a Hugging Face id (``Qwen/Qwen3.5-4B``), a path, or ``merged:<run>`` for an E2 model
    merged with :func:`pathvqa_qwen.training.merge_command` (stored in ``$PVQ_OUTPUT_DIR/merged/<run>``).
    A local copy is looked up as ``$PVQ_MODELS_DIR/<repo name>`` (e.g. ``models/Qwen3.5-4B``).
    """
    if name.startswith("merged:"):
        return str(OUTPUT / "merged" / name.split(":", 1)[1])
    if os.path.exists(name):
        return name
    local = MODELS / name.split("/")[-1]
    return str(local) if local.exists() else name
