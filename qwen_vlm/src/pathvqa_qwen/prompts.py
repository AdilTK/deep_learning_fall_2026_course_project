"""Prompt templates, exactly as used in the runs.

Phase 2 prompts (``PATHMMU_PROMPT`` and ``PATHVQA_PROMPT``) are shared by the baselines and all fine-tuned models.
Phase 1 (zero-shot) used shorter instructions appended to the question and, for Patho-R1, its model-card system
prompt.
"""

from __future__ import annotations

from collections.abc import Sequence

# ---- Phase 2 (fine-tuning and its baselines): ms-swift user turns, <image> marks the image position
PATHMMU_PROMPT = (
    "<image>Answer this multiple-choice question about the pathology image. "
    "Reply with the letter and text of the correct option only.\n"
    "Question: {q}\nOptions:\n{opts}"
)
PATHVQA_PROMPT = "<image>Answer the question about this pathology image in as few words as possible.\nQuestion: {q}"

# ---- Phase 1 (zero-shot)
MCQ_SUFFIX = "Answer with the option's letter from the given choices directly."
SHORT_SUFFIX = "Answer the question using a single word or phrase."
PATHO_R1_SYSTEM = (
    "You are a pathology expert, your task is to answer question step by step. "
    "Use the following format:<think> Your step-by-step reasoning </think>"
    "<answer> Your final answer </answer>"
)


def pathmmu_prompt(question: str, options: Sequence[str]) -> str:
    """Phase 2 PathMMU prompt. Options are listed as given (they already start with ``A) ``, ``B) ``, ...)."""
    return PATHMMU_PROMPT.format(q=question.strip(), opts="\n".join(options))


def pathvqa_prompt(question: str) -> str:
    """Phase 2 PathVQA prompt."""
    return PATHVQA_PROMPT.format(q=question.strip())


def zeroshot_user_text(question: str, options: Sequence[str], system_prompt: bool) -> str:
    """Phase 1 user text: question (+ options, one per line) + a short answer instruction.

    Models run with their own system prompt (Patho-R1) get the bare question, because "answer directly" would
    contradict its ``<think>``/``<answer>`` format.
    """
    q = question.strip()
    if options:
        body, suffix = q + "\n" + "\n".join(o.strip() for o in options), MCQ_SUFFIX
    else:
        body, suffix = q, SHORT_SUFFIX
    return body if system_prompt else body + "\n" + suffix
