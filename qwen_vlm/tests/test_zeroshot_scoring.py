"""Phase 1 scoring rules (reasoning-aware answer extraction)."""

from __future__ import annotations

from pathvqa_qwen import zeroshot_scoring as z

OPTS = ["A) Basal cell carcinoma", "B) Acute inflammation", "C) Dermal nevus", "D) Melanocytic junctional activity"]


def test_final_answer() -> None:
    assert z.final_answer("reasoning ... </think>\n\nD") == "D"
    assert z.final_answer("<think>still thinking") == ""
    assert z.final_answer("<think>x</think><answer> yes </answer>") == "yes"
    assert z.final_answer("plain") == "plain"


def test_lenient_mcq() -> None:
    assert z.parse_mcq("**D**", OPTS) == "D"
    assert z.parse_mcq("Looking at the image...\nThe answer is B.", OPTS) == "B"
    assert z.parse_mcq("It looks like a dermal nevus.", OPTS) == "C"
    assert z.parse_mcq("Q) none of these", OPTS) is None


def test_norm_and_yesno() -> None:
    assert z.norm("T-cell, the CD4+") == "tcell cd4"  # Phase 1 deletes punctuation
    assert z.parse_yesno("No, there is no necrosis") == "no"
    assert z.parse_yesno("The answer: yes") == "yes"
    assert z.recall("histones", "the histone subunits") == 0.0


def test_score_cut_off_reply_is_unparsed() -> None:
    r = {"finish": "length", "options": OPTS, "answer": "D) Melanocytic junctional activity", "question_type": "x",
         "response": "D"}  # fmt: skip
    assert z.score(r) == (None, "D", False)
