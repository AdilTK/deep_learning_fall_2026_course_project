"""Judge prompt and reply parsing."""

from __future__ import annotations

import pytest

from pathvqa_qwen import judge


@pytest.mark.parametrize(
    ("reply", "strict", "expected"),
    [
        ("correct", True, True),
        ("Correct\n", True, True),
        ("incorrect", True, False),
        ("correct.", True, False),  # Phase 2: must be exactly "correct"
        ("correct.", False, True),  # Phase 1: starts with "correct"
        ("Incorrect", False, False),
        ("", True, False),
        ("The answer is correct", False, False),
    ],
)
def test_parse_verdict(reply: str, strict: bool, expected: bool) -> None:
    assert judge.parse_verdict(reply, strict=strict) is expected


def test_judge_messages_text_only() -> None:
    msgs = judge.judge_messages("what is present?", "neutrophils", "")
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    text = msgs[0]["content"]
    assert isinstance(text, str)  # no image parts
    assert "Reference answer: neutrophils" in text and "Model answer: (no answer)" in text
    assert text.rstrip().endswith("correct or incorrect.")
