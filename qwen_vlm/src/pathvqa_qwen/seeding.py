"""Seeds. Training uses seed 42, bootstrap CIs and sampling use seed 0, and decoding is greedy everywhere."""

from __future__ import annotations

import os
import random
import sys

import numpy as np

TRAIN_SEED = 42
"""``swift sft --seed`` for every LoRA run, and ``swift infer --seed`` (its default, passed explicitly)."""
EVAL_SEED = 0
"""Bootstrap resampling, random samples (judge-validation sheet, examples, data sample) and vLLM engine seeds."""


def set_seed(seed: int, script: str = "") -> int:
    """Seed ``random``, NumPy and (if installed) torch, and log the seed to stderr.

    Returns the seed so it can be passed on, e.g. to vLLM or written into an output file.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    print(f"[{script or os.path.basename(sys.argv[0])}] seed={seed}", file=sys.stderr, flush=True)
    return seed
