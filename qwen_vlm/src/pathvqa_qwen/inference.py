"""Inference: the Phase 1 zero-shot vLLM runner and the Phase 2 ``swift infer`` command.

Phase 2 runs every model through ``swift infer`` with the vLLM backend, so image preprocessing matches training
exactly. Its settings (``configs/infer/phase2.yaml``) are identical for every model, split and checkpoint.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from . import prompts
from .paths import resolve_model


def zeroshot_messages(item: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Chat messages for one Phase 1 item: image + question (+ options + instruction), optional system prompt."""
    system = cfg.get("system_prompt")
    content: list[dict[str, Any]] = []
    if item["image"]:
        content.append({"type": "image_url", "image_url": {"url": "file://" + os.path.abspath(item["image"])}})
    content.append(
        {"type": "text", "text": prompts.zeroshot_user_text(item["question"], item["options"], bool(system))}
    )
    msgs: list[dict[str, Any]] = [{"role": "user", "content": content}]
    if system:
        msgs.insert(0, {"role": "system", "content": prompts.PATHO_R1_SYSTEM if system == "patho_r1" else system})
    return msgs


def run_zeroshot(items: Sequence[dict[str, Any]], cfg: dict[str, Any], media_dir: str) -> list[dict[str, Any]]:
    """Run one Phase 1 model on ``items`` with vLLM (greedy) and return one output row per item.

    ``cfg`` is a ``configs/zeroshot/*.yaml`` config. Each row keeps the item's fields and adds ``response``,
    ``n_tokens`` and ``finish`` (``stop`` or ``length``).
    """
    from vllm import LLM, SamplingParams

    llm = LLM(model=resolve_model(cfg["model"]), allowed_local_media_path=media_dir, **cfg["engine"])
    sp = SamplingParams(**cfg["sampling"])
    kw: dict[str, Any] = {}
    if "enable_thinking" in cfg:
        kw["chat_template_kwargs"] = {"enable_thinking": cfg["enable_thinking"]}
    outs = llm.chat([zeroshot_messages(it, cfg) for it in items], sp, use_tqdm=True, **kw)
    rows = []
    for it, o in zip(items, outs, strict=True):
        c = o.outputs[0]
        keep = {k: it[k] for k in ("id", "benchmark", "source", "question_type", "options", "answer")}
        rows.append(
            {**keep, "model": cfg["name"], "response": c.text, "n_tokens": len(c.token_ids), "finish": c.finish_reason}
        )
    return rows


def swift_infer_command(
    model: str, data: str, out: str, cfg: dict[str, Any], adapters: str | None = None
) -> tuple[dict[str, str], list[str]]:
    """``(extra env, argv)`` of one Phase 2 ``swift infer`` run, from ``configs/infer/phase2.yaml``.

    Args:
        model: base weights (HF id, local dir, or ``merged:<run>`` for E3).
        data: ms-swift JSONL to run on.
        out: predictions file (``--result_path``).
        cfg: the inference config.
        adapters: LoRA checkpoint directory, if any.
    """
    env = {"IMAGE_MAX_TOKEN_NUM": str(cfg["image_max_token_num"])}
    argv = ["swift", "infer", "--model", resolve_model(model)]
    if adapters:
        argv += ["--adapters", adapters]
    argv += [
        "--infer_backend", "vllm",
        "--val_dataset", data,
        "--enable_thinking", str(cfg["enable_thinking"]).lower(),
        "--temperature", str(cfg["temperature"]),
        "--max_new_tokens", str(cfg["max_new_tokens"]),
        "--vllm_max_model_len", str(cfg["vllm_max_model_len"]),
        "--vllm_gpu_memory_utilization", str(cfg["vllm_gpu_memory_utilization"]),
        "--vllm_engine_kwargs", cfg["vllm_engine_kwargs"],
        "--seed", str(cfg["seed"]),
        "--result_path", out,
    ]  # fmt: skip
    return env, argv
