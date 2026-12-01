"""YAML run configs (``configs/``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from . import paths


def load(path: str | Path) -> dict[str, Any]:
    """Load a YAML config. ``path`` may be relative to the repo's ``configs/`` directory, with or without ``.yaml``.

    A config may name another one under ``base:``; its keys are loaded first and then overridden.
    """
    p = Path(path)
    if not p.exists():
        p = paths.CONFIGS / p
    if not p.exists() and p.suffix != ".yaml":
        p = p.with_suffix(".yaml")
    with open(p) as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base = load(paths.CONFIGS / cfg.pop("base"))
        base.update(cfg)
        cfg = base
    cfg["_path"] = str(p)
    return cfg


def train_config(exp: str, size: str) -> dict[str, Any]:
    """Config of one training run, e.g. ``train_config("E1", "4B")`` -> ``configs/train/e1_4b.yaml``."""
    return load(paths.CONFIGS / "train" / f"{exp.lower()}_{size.lower()}.yaml")
