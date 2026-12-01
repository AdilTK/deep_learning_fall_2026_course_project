"""LoRA training and merging commands (ms-swift), built from ``configs/train/*.yaml``.

All six runs share the same hyperparameters (``configs/train/base.yaml``). Only the training data, the starting
weights and the eval/save interval differ:

- E1: base model -> LoRA on PathVQA train.
- E2: base model -> LoRA on PathMMU train.
- E3: base model with E2's chosen adapter merged in -> new LoRA on PathVQA train, E1's settings.
"""

from __future__ import annotations

import glob
import os
from typing import Any

from . import paths
from .paths import resolve_model

# swift sft flags taken from the config one-to-one (config key == flag name)
SFT_FLAGS = [
    "tuner_type", "add_non_thinking_prefix", "loss_scale", "torch_dtype", "num_train_epochs",
    "per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate", "lora_rank", "lora_alpha",
    "target_modules", "freeze_vit", "max_length", "warmup_ratio", "eval_steps", "save_steps", "save_total_limit",
    "logging_steps", "attn_impl", "deepspeed", "dataloader_num_workers", "dataset_num_proc", "seed",
]  # fmt: skip


def effective_batch(cfg: dict[str, Any]) -> int:
    """GPUs x per-device batch x gradient accumulation (32 in every run)."""
    return cfg["nproc_per_node"] * cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]


def output_dir(cfg: dict[str, Any]) -> str:
    """Where swift writes the run: ``$PVQ_OUTPUT_DIR/<run_dir>``. swift adds a ``v<N>-<timestamp>/`` subfolder."""
    return str(paths.OUTPUT / cfg["run_dir"])


def latest_run(cfg: dict[str, Any]) -> str:
    """The newest ``v*-*`` folder of a run (the one holding ``checkpoint-*`` and ``logging.jsonl``)."""
    runs = sorted(glob.glob(os.path.join(output_dir(cfg), "v*-*")))
    if not runs:
        raise FileNotFoundError(f"no training run under {output_dir(cfg)}")
    return runs[-1]


def checkpoints(run: str) -> list[str]:
    """``checkpoint-*`` directories of a run, ordered by step."""
    return sorted(glob.glob(os.path.join(run, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))


def _flag(v: Any) -> str:
    return str(v).lower() if isinstance(v, bool) else str(v)


def sft_command(cfg: dict[str, Any], extra: list[str] | None = None) -> tuple[dict[str, str], list[str]]:
    """``(extra env, argv)`` of one ``swift sft`` LoRA run.

    The effective batch must be 32, so the config's GPU count, per-device batch and accumulation must multiply to 32.
    """
    assert effective_batch(cfg) == cfg["effective_batch"], "GPUs x per-device batch x accumulation must stay 32"
    env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "NPROC_PER_NODE": str(cfg["nproc_per_node"]),
        "IMAGE_MAX_TOKEN_NUM": str(cfg["image_max_token_num"]),
    }
    argv = ["swift", "sft", "--model", resolve_model(cfg["model"])]
    argv += ["--dataset", str(paths.DATA / cfg["train_data"]), "--val_dataset", str(paths.DATA / cfg["val_data"])]
    for k in SFT_FLAGS:
        argv += [f"--{k}", _flag(cfg[k])]
    argv += ["--output_dir", output_dir(cfg)] + (extra or [])
    return env, argv


def merge_command(adapter: str, out: str) -> list[str]:
    """``swift export`` merging a LoRA adapter into its base model (the starting weights for E3).

    Merging runs on CPU, so attention is ``sdpa``. The run's ``flash_attention_2`` needs a GPU.
    """
    return [
        "swift",
        "export",
        "--adapters",
        adapter,
        "--merge_lora",
        "true",
        "--attn_impl",
        "sdpa",
        "--output_dir",
        out,
    ]
