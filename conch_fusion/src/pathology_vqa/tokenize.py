import re
from typing import Any


def canonicalize_text(text: str) -> str:
    value = " ".join(text.split())
    if not value:
        raise ValueError("Text must not be empty")
    return value


def token_count(text: str, tokenizer: Any, *, add_special_tokens: bool = True) -> int:
    """Count using the actual matching tokenizer; never invoke truncation."""
    encoded = tokenizer(
        text, add_special_tokens=add_special_tokens, padding=False, truncation=False
    )
    ids = encoded["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError("Unexpected batched tokenizer result")
        ids = ids[0]
    return len(ids)


def chunk_text(text: str, tokenizer: Any, max_tokens: int = 127) -> list[dict]:
    """Greedily pack words and retain character offsets into canonical input."""
    text = canonicalize_text(text)
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    chunks: list[dict] = []

    def fits(s: str) -> bool:
        return token_count(s, tokenizer) <= max_tokens

    def append(start: int, end: int) -> None:
        body = text[start:end]
        n = token_count(body, tokenizer)
        content = token_count(body, tokenizer, add_special_tokens=False)
        if not body or n > max_tokens or content <= 0:
            raise ValueError("Tokenizer cannot represent a nonempty fitting chunk")
        chunks.append(
            {"text": body, "start": start, "end": end, "token_count": n, "content_tokens": content}
        )

    if fits(text):
        append(0, len(text))
        return chunks
    pending: tuple[int, int] | None = None
    for word in re.finditer(r"\S+", text):
        start, end = word.span()
        if pending is not None and fits(text[pending[0] : end]):
            pending = (pending[0], end)
            continue
        if pending is not None:
            append(*pending)
            pending = None
        if fits(word.group()):
            pending = (start, end)
            continue
        cursor = start
        while cursor < end:
            last_fit = None
            for stop in range(cursor + 1, end + 1):
                if fits(text[cursor:stop]):
                    last_fit = stop
            if last_fit is None:
                raise ValueError("A single character cannot fit tokenizer context")
            append(cursor, last_fit)
            cursor = last_fit
    if pending is not None:
        append(*pending)
    reconstructed = "".join(c["text"].replace(" ", "") for c in chunks)
    if reconstructed != text.replace(" ", ""):
        raise AssertionError("Chunking lost or duplicated content")
    return chunks
