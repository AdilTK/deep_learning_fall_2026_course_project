"""Phase 2 scoring utilities: normalisation, option letters A-P, yes/no, EM, token recall / F1."""

from __future__ import annotations

import pytest

from pathvqa_qwen import scoring

OPTS4 = ["A) Basal cell carcinoma", "B) Acute inflammation", "C) Dermal nevus", "D) Melanocytic junctional activity"]
OPTS16 = [f"{chr(65 + i)}) tissue type {i}" for i in range(16)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Histone subunits.", "histone subunits"),
        ("  a  cell, an   organ; the end ", "cell organ end"),
        ("T-cell (CD4+)", "t cell cd4"),  # punctuation becomes a space
        ("Theory", "theory"),  # only whole-word articles are removed
        ("", ""),
    ],
)
def test_norm(text: str, expected: str) -> None:
    assert scoring.norm(text) == expected


def test_clean_drops_empty_think_block() -> None:
    assert scoring.clean("<think>\n\n</think>\n\nC) Dermal nevus") == "C) Dermal nevus"
    assert scoring.clean(None) == ""
    assert scoring.clean("  yes ") == "yes"


@pytest.mark.parametrize("reply", ["C", "C)", "(C)", "C.", "C) Dermal nevus", " C: dermal", "C, because"])
def test_parse_mcq_letter_forms(reply: str) -> None:
    assert scoring.parse_mcq(reply, OPTS4) == "C"


def test_parse_mcq_sixteen_options() -> None:
    assert scoring.parse_mcq("P) tissue type 15", OPTS16) == "P"
    assert scoring.parse_mcq("(K)", OPTS16) == "K"
    # P is not a valid option when there are only 4, so the reply falls through to text matching
    assert scoring.parse_mcq("P", OPTS4) is None


def test_parse_mcq_text_fallback_and_unparseable() -> None:
    assert scoring.parse_mcq("Acute inflammation", OPTS4) == "B"
    assert scoring.parse_mcq("b) acute inflammation", OPTS4) == "B"  # lowercase letter: matched by option text
    assert scoring.parse_mcq("The lesion shows atypia", OPTS4) is None
    assert scoring.parse_mcq("", OPTS4) is None


@pytest.mark.parametrize(
    ("reply", "expected"),
    [("Yes", "yes"), ("no.", "no"), ("Yes, it is", "yes"), ("It is not; no.", "no"), ("maybe", None), ("", None)],
)
def test_parse_yesno(reply: str, expected: str | None) -> None:
    assert scoring.parse_yesno(reply) == expected


def test_exact_match() -> None:
    assert scoring.exact_match("The Neutrophils.", "neutrophils")
    assert not scoring.exact_match("neutrophil", "neutrophils")


def test_token_recall_and_f1() -> None:
    recall, f1 = scoring.token_scores("positively", "positively charged")
    assert recall == 0.5 and f1 == pytest.approx(2 / 3)
    recall, f1 = scoring.token_scores("histone subunits of the nucleosome", "the histone subunits")
    assert recall == 1.0 and f1 == pytest.approx(2 * 2 / (4 + 2))
    assert scoring.token_scores("anything", "") == (0.0, 0.0)
    assert scoring.token_scores("", "liver") == (0.0, 0.0)
