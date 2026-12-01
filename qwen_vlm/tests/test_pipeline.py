"""Data building on the committed sample, end-to-end scoring, configs and command builders."""

from __future__ import annotations

from pathlib import Path

import pytest

from pathvqa_qwen import config, inference, scoring, selection, training
from pathvqa_qwen.scoring import read_jsonl


def test_sample_builds(sample_data: Path) -> None:
    for ds in ("pathmmu", "pathvqa"):
        for split in ("train", "val", "test"):
            rows = read_jsonl(sample_data / f"{ds}_{split}.jsonl")
            assert len(rows) == 20
            assert all(Path(r["images"][0]).exists() for r in rows)
            assert all(r["messages"][0]["content"].startswith("<image>") for r in rows)
    mmu = read_jsonl(sample_data / "pathmmu_test.jsonl")
    assert all(r["messages"][1]["content"][0] == r["answer_letter"] for r in mmu)
    vqa = read_jsonl(sample_data / "pathvqa_test.jsonl")
    assert sorted({r["question_type"] for r in vqa}) == ["open_ended", "yes_no"]


def _echo_predictions(rows: list[dict], wrong: bool = False) -> list[dict]:
    """swift-infer-like predictions that repeat the reference (or a fixed wrong answer)."""
    return [{"messages": r["messages"][:1], "response": "<think>\n\n</think>\n\n" + ("zzz" if wrong else r["messages"][1]["content"])}
            for r in rows]  # fmt: skip


def test_score_items_perfect_and_wrong(sample_data: Path) -> None:
    mmu = read_jsonl(sample_data / "pathmmu_test.jsonl")
    _, res = scoring.score_items("pathmmu", _echo_predictions(mmu), mmu, None)
    assert res["accuracy"][0] == 100.0 and res["unparseable"] == 0
    _, res = scoring.score_items("pathmmu", _echo_predictions(mmu, wrong=True), mmu, None)
    assert res["accuracy"][0] == 0.0 and res["unparseable"] == 20

    vqa = read_jsonl(sample_data / "pathvqa_test.jsonl")
    judge = {r["id"]: "correct" for r in vqa if r["question_type"] == "open_ended"}
    items, res = scoring.score_items("pathvqa", _echo_predictions(vqa), vqa, judge)
    assert res["yes_no_acc"][0] == res["open_em"][0] == res["open_judge"][0] == res["total"][0] == 100.0
    assert res["n_yes_no"] == res["n_open"] == 10 and res["judge_missing"] == 0
    assert res["select_score"] == 100.0 and len(items) == 20


def test_score_items_rejects_misaligned(sample_data: Path) -> None:
    vqa = read_jsonl(sample_data / "pathvqa_test.jsonl")
    with pytest.raises(AssertionError):
        scoring.score_items("pathvqa", _echo_predictions(vqa)[::-1], vqa, None)


@pytest.mark.parametrize("exp", ["E1", "E2", "E3"])
@pytest.mark.parametrize("size", ["4B", "9B"])
def test_train_configs_hold_the_hyperparameters_used(exp: str, size: str) -> None:
    c = config.train_config(exp, size)
    assert (c["lora_rank"], c["lora_alpha"], c["learning_rate"], c["num_train_epochs"]) == (16, 32, 1e-4, 3)
    assert (c["seed"], c["max_length"], c["image_max_token_num"]) == (42, 2048, 1024)
    assert training.effective_batch(c) == 32
    assert c["eval_steps"] == (100 if exp == "E2" else 200)
    assert c["model"] == (f"merged:e2_qwen35-{size.lower()}" if exp == "E3" else f"Qwen/Qwen3.5-{size}")
    env, argv = training.sft_command(c)
    assert env["IMAGE_MAX_TOKEN_NUM"] == "1024" and env["NPROC_PER_NODE"] == "2"
    flags = dict(zip(argv[2::2], argv[3::2], strict=False))
    assert flags["--lora_rank"] == "16" and flags["--seed"] == "42" and flags["--freeze_vit"] == "true"


def test_infer_command_is_greedy_and_thinking_off() -> None:
    cfg = config.load("infer/phase2.yaml")
    env, argv = inference.swift_infer_command("Qwen/Qwen3.5-4B", "d.jsonl", "o.jsonl", cfg, adapters="ck")
    flags = dict(zip(argv[2::2], argv[3::2], strict=False))
    assert env == {"IMAGE_MAX_TOKEN_NUM": "1024"}
    assert flags["--temperature"] == "0" and flags["--enable_thinking"] == "false"
    assert flags["--max_new_tokens"] == "64" and flags["--adapters"] == "ck"
    assert "FLASHINFER" in flags["--vllm_engine_kwargs"]


def test_zeroshot_configs() -> None:
    for name, think, max_tokens in [("qwen35_4b", False, 2048), ("qwen35_9b_think", True, 32768)]:
        c = config.load(f"zeroshot/{name}")
        assert c["enable_thinking"] is think and c["sampling"]["max_tokens"] == max_tokens
        assert c["sampling"]["temperature"] == 0.0 and c["engine"]["seed"] == 0
    assert config.load("zeroshot/patho_r1_7b")["system_prompt"] == "patho_r1"


def test_selection_prefers_earlier_on_ties() -> None:
    rows = [{"checkpoint": "c-100", "score": 70.0}, {"checkpoint": "c-200", "score": 71.0},
            {"checkpoint": "c-300", "score": 71.0}]  # fmt: skip
    assert selection.choose(rows)["checkpoint"] == "c-200"
