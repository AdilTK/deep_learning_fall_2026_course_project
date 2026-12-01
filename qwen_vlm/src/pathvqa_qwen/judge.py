"""LLM judge for open-ended PathVQA answers: Qwen3.6-27B, text only, thinking off, greedy.

The judge sees only the question, the reference and the prediction: never the image or the model name.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

PROMPT = """You are grading answers to a pathology visual question answering benchmark.
Decide whether the model's answer is correct, using the reference answer as ground truth.

Correct: it means the same thing as the reference. Synonyms, abbreviations, singular/plural,
different word order, or extra detail that is consistent with the reference are fine.
Incorrect: it names a different entity or finding, contradicts the reference, is too vague to
match it, or hedges between several answers where the main one does not match.

Question: {q}
Reference answer: {gold}
Model answer: {pred}

Reply with exactly one word: correct or incorrect."""


def judge_messages(question: str, reference: str, prediction: str) -> list[dict[str, str]]:
    """Chat messages for one judgement. An empty prediction is shown as ``(no answer)``."""
    return [{"role": "user", "content": PROMPT.format(q=question, gold=reference, pred=prediction or "(no answer)")}]


def normalize_reply(text: str) -> str:
    """The judge's raw reply, stripped and lowercased: this is what gets stored as the verdict."""
    return text.strip().lower()


def parse_verdict(reply: str, strict: bool = True) -> bool:
    """Whether a judge reply means "correct".

    ``strict=True`` (Phase 2): only a reply that is exactly ``correct`` after :func:`normalize_reply` counts;
    anything else, including ``incorrect`` and malformed replies, is incorrect. ``strict=False`` (Phase 1): the
    reply only has to start with ``correct``, so ``correct.`` passes but ``incorrect`` does not.
    """
    v = normalize_reply(reply)
    return v == "correct" if strict else v.startswith("correct")


def run(items: Sequence[dict[str, Any]], cfg: dict[str, Any]) -> list[str]:
    """Judge ``items`` (dicts with ``question``, ``reference``, ``prediction``) with vLLM and return the replies.

    ``cfg`` is the ``engine``/``sampling`` part of ``configs/judge.yaml``. vLLM is imported here, so the rest of
    the module works without a GPU.
    """
    from vllm import LLM, SamplingParams

    llm = LLM(model=cfg["model"], **cfg["engine"])
    sp = SamplingParams(**cfg["sampling"])
    msgs = [judge_messages(it["question"], it["reference"], it["prediction"]) for it in items]
    outs = llm.chat(msgs, sp, use_tqdm=True, chat_template_kwargs={"enable_thinking": False})
    return [normalize_reply(o.outputs[0].text) for o in outs]
