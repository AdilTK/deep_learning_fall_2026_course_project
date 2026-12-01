"""Phase 1 (zero-shot) scoring rules, kept as they were so the Phase 1 numbers reproduce exactly.

They differ from :mod:`pathvqa_qwen.scoring` because Phase 1 models could reason before answering:

- The final answer is the text after ``</think>``, or inside the last ``<answer>`` tag for Patho-R1. A reply cut
  off at ``max_tokens``, or ending inside ``<think>``, has no answer.
- Multiple-choice parsing is lenient: a bare letter on the first or last line, then "the answer is D" (the last
  mention wins), then a unique option text appearing in the reply.
- Normalisation deletes punctuation instead of replacing it with spaces.
- Yes/no: a leading yes/no, else the first one anywhere.
"""

from __future__ import annotations

import re
import string
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any


def final_answer(resp: str) -> str:
    """The answer part of a reply: last ``<answer>...</answer>``, else the text after ``</think>``.

    Returns ``""`` when the reply opened ``<think>`` but never closed it (no final answer).
    """
    m = re.findall(r"<answer>(.*?)(?:</answer>|$)", resp, flags=re.S)
    if m:
        return m[-1].strip()
    # Qwen3.5 thinking: the template opens <think> in the prompt, so the reply is "reasoning </think> answer"
    if "</think>" in resp:
        return resp.rsplit("</think>", 1)[1].strip()
    if "<think>" in resp:
        return ""
    return resp.strip()


def option_letter(opt: str) -> str | None:
    """Letter of an option string such as ``"D) Melanocytic junctional activity"``."""
    m = re.match(r"\s*\(?([A-Z])[\).:]", opt)
    return m.group(1) if m else None


def parse_mcq(text: str, options: Sequence[str]) -> str | None:
    """Lenient option-letter extraction for replies that may contain reasoning.

    In order: a bare letter (``D``, ``**D**``, ``(D)``, ``D)``, ``D.``) on the first or last line; the last
    "answer/option/choice (is) D"; the letter of the single option whose text appears in the reply.
    """
    letters = [option_letter(o) for o in options]
    valid = {x for x in letters if x}
    t = text.strip()
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    bare = r"^[\*\s]*\(?([A-Z])\)?[\*\s]*(?:[\).:,]|$)"
    for line in lines[:1] + lines[-1:]:
        m = re.match(bare, line)
        if m and m.group(1) in valid:
            return m.group(1)
    ms = [
        m.group(1)
        for m in re.finditer(r"(?i)(?:answer|option|choice)\s*(?:is|:)?\s*[:\-]?\s*\**\(?([A-Z])\b", t)
        if m.group(1) in valid
    ]
    if ms:
        return ms[-1]
    low = t.lower()
    hits = [
        x
        for x, o in zip(letters, options, strict=True)
        if x and re.sub(r"^\s*\(?[A-Z][\).:]\s*", "", o).strip().lower().rstrip(".") in low
    ]
    return hits[0] if len(hits) == 1 else None


def norm(s: str) -> str:
    """Phase 1 normalisation: lowercase, delete punctuation, remove articles, collapse whitespace."""
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def parse_yesno(text: str) -> str | None:
    """A leading yes/no, else the first yes/no word anywhere, else None."""
    m = re.match(r"\W*(yes|no)\b", text.lower()) or re.search(r"\b(yes|no)\b", text.lower())
    return m.group(1) if m else None


def recall(pred: str, gold: str) -> float:
    """Token recall: share of normalised reference words present in the prediction."""
    g, p = norm(gold).split(), set(norm(pred).split())
    return sum(w in p for w in g) / len(g) if g else 0.0


def score(r: dict[str, Any]) -> tuple[str | None, str | None, bool]:
    """``(parsed prediction, gold, correct)`` for one raw Phase 1 output row.

    A reply that hit ``max_tokens`` never gave a final answer, so it counts as unparsed and wrong for every model.
    """
    if r["finish"] == "length":
        gold = (
            (option_letter(r["answer"]) or parse_mcq(r["answer"], r["options"]))
            if r["options"]
            else r["answer"].strip().lower()
        )
        return None, gold, False
    ans = final_answer(r["response"])
    if r["options"]:
        pred = parse_mcq(ans, r["options"])
        gold = option_letter(r["answer"]) or parse_mcq(r["answer"], r["options"])
        return pred, gold, pred is not None and pred == gold
    if r["question_type"] == "yes_no":
        pred, gold = parse_yesno(ans), r["answer"].strip().lower()
        return pred, gold, pred == gold
    pred, gold = norm(ans), norm(r["answer"])
    return pred, gold, pred == gold


def group(r: dict[str, Any]) -> str:
    """``pathmmu``, ``pathvqa_yesno`` or ``pathvqa_open``."""
    if r["benchmark"] == "pathmmu":
        return "pathmmu"
    return "pathvqa_yesno" if r["question_type"] == "yes_no" else "pathvqa_open"


def summarize(
    rows: Iterable[dict[str, Any]], judged: dict[str, bool | None]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score one model's raw outputs: ``(per-item records, summary by group)``.

    Groups: ``pathmmu``, ``pathmmu/<source>``, ``pathvqa``, ``pathvqa_yesno`` and ``pathvqa_open``. PathVQA also
    gets ``_recall`` and ``_judge`` variants, where open-ended questions are credited by token recall or by the judge
    and yes/no by accuracy. ``judged`` maps question id -> judge verdict. If any open answer is unjudged, the judge
    groups are left out.
    """
    cnt: dict[str, list[float]] = defaultdict(lambda: [0.0, 0, 0])
    recs, missing, trunc = [], 0, 0
    for r in rows:
        pred, gold, ok = score(r)
        trunc += r["finish"] == "length"
        unp = pred in (None, "")
        credit = {"": float(ok)}
        rec: dict[str, Any] = {
            "id": r["id"],
            "group": group(r),
            "pred": pred,
            "gold": gold,
            "correct": bool(ok),
            "finish": r["finish"],
        }
        if r["question_type"] == "open_ended":
            # cut-off replies have no answer: recall 0, never sent to the judge
            rc = 0.0 if r["finish"] == "length" else recall(final_answer(r["response"]), r["answer"])
            jd = False if r["finish"] == "length" else judged.get(r["id"])
            missing += jd is None
            credit["_recall"], credit["_judge"] = rc, float(bool(jd))
            rec.update(recall=rc, judge=jd)
        elif r["benchmark"] == "pathvqa":
            credit["_recall"] = credit["_judge"] = float(ok)
        gs = {group(r), r["benchmark"]}
        if r["benchmark"] == "pathmmu":
            gs.add(f"pathmmu/{r['source']}")
        for g in gs:
            for suf, c in credit.items():
                if suf and g not in ("pathvqa", "pathvqa_open"):
                    continue
                k = cnt[g + suf]
                k[0] += c
                k[1] += 1
                k[2] += unp
        recs.append(rec)
    if missing:
        for k in ("pathvqa_judge", "pathvqa_open_judge"):
            cnt.pop(k, None)
    summary: dict[str, Any] = {
        g: {"acc": c / n * 100, "correct": c, "n": n, "unparsed": u} for g, (c, n, u) in sorted(cnt.items())
    }
    summary["_truncated"] = trunc
    return recs, summary
