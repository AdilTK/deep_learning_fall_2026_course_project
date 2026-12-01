"""Phase 2 scoring of ``swift infer`` predictions (PathMMU multiple choice, PathVQA yes/no and open-ended).

Rules:

- Normalisation for every string comparison: lowercase, punctuation -> space, collapse whitespace, drop the
  articles ``a``/``an``/``the``.
- Responses first lose the empty ``<think></think>`` block that Qwen3.5 emits with thinking off.
- PathMMU: an option letter A-P (up to 16 options) at the start of the reply (``C``, ``C)``, ``(C)``, ``C.``). If
  there is none, the normalised reply must equal one normalised option text, with or without its ``X)`` prefix.
  Otherwise the answer is unparseable, and counted wrong.
- PathVQA yes/no: the first ``yes``/``no`` token of the normalised reply. If there is neither, the answer is
  unparseable, and counted wrong.
- PathVQA open-ended: exact match, token recall (share of reference tokens in the reply, as in LLaVA-Med), token
  F1, and the LLM-judge verdict (anything but exactly ``correct`` counts as incorrect).
- Total (PathVQA): share of all questions answered correctly, yes/no by matching and open-ended by the judge.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .bootstrap import ci
from .seeding import EVAL_SEED

PUNCT = str.maketrans({c: " " for c in string.punctuation})
LETTER = re.compile(r"^\s*\(?([A-P])(?:[\)\.:,\s]|$)")
SOURCES = ["PubMed", "SocialPath", "EduContent", "PathCLS", "Atlas"]


def clean(response: str | None) -> str:
    """Drop the leading empty ``<think>...</think>`` block that Qwen3.5 emits with thinking off, and strip."""
    return re.sub(r"^\s*<think>.*?</think>", "", response or "", flags=re.S).strip()


def norm(s: object) -> str:
    """Lowercase, punctuation -> space, collapse whitespace, remove articles (a, an, the)."""
    toks = str(s).lower().translate(PUNCT).split()
    return " ".join(t for t in toks if t not in ("a", "an", "the"))


def strip_prefix(opt: str) -> str:
    """``"C) Eosinophils"`` -> ``"Eosinophils"``."""
    return re.sub(r"^[A-P]\)\s*", "", opt)


def parse_mcq(pred: str, options: Sequence[str]) -> str | None:
    """Option letter of a multiple-choice reply, or None if it can't be parsed.

    A letter at the start of the reply counts only if that option exists (``P`` needs 16 options). Otherwise the
    normalised reply must equal one option's text, with or without its letter prefix.
    """
    m = LETTER.match(pred)
    if m and ord(m.group(1)) - 65 < len(options):
        return m.group(1)
    p = norm(pred)
    for i, o in enumerate(options):
        if p and p in (norm(o), norm(strip_prefix(o))):
            return chr(65 + i)
    return None


def parse_yesno(pred: str) -> str | None:
    """First ``yes`` or ``no`` token of the normalised reply, else None."""
    for t in norm(pred).split():
        if t in ("yes", "no"):
            return t
    return None


def exact_match(pred: str, gold: str) -> bool:
    """Normalised exact match."""
    return norm(pred) == norm(gold)


def token_scores(pred: str, gold: str) -> tuple[float, float]:
    """``(token recall, token F1)`` of the normalised prediction against the reference.

    Recall is the share of reference tokens that appear anywhere in the prediction (LLaVA-Med / PA-LLaVA; it
    rewards long answers). F1 is bag-of-words F1, which penalises extra words. Both are 0 for an empty reference.
    """
    p, g = norm(pred).split(), norm(gold).split()
    if not g:
        return 0.0, 0.0
    recall = sum(t in set(p) for t in g) / len(g)
    common = sum((Counter(p) & Counter(g)).values())
    f1 = 0.0 if common == 0 else 2 * common / (len(p) + len(g))
    return recall, f1


def score_items(
    dataset: str, preds: Sequence[dict[str, Any]], data: Sequence[dict[str, Any]], judge: dict[str, str] | None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score predictions against their data rows, joined by position (``swift infer`` keeps the order).

    Args:
        dataset: ``"pathmmu"`` or ``"pathvqa"``.
        preds: ``swift infer`` output rows (``messages``, ``response``).
        data: the data file rows the predictions were made on (ms-swift JSONL built by :mod:`pathvqa_qwen.data`).
        judge: question id -> judge verdict for PathVQA open-ended questions, or None if not judged yet.

    Returns:
        ``(items, summary)``: one dict per question, and the metrics with 95% bootstrap CIs. The CIs draw from one
        ``default_rng(0)`` in a fixed order, and the PathVQA total from a fresh ``default_rng(0)``.
    """
    assert len(preds) == len(data), f"{len(preds)} predictions vs {len(data)} data rows"
    items = []
    for p, d in zip(preds, data, strict=True):
        assert p["messages"][0]["content"] == d["messages"][0]["content"], d["id"]
        pred, gold = clean(p["response"]), d["messages"][1]["content"]
        it: dict[str, Any] = {"id": d["id"], "question_type": d["question_type"], "reference": gold, "prediction": pred}
        if dataset == "pathmmu":
            letter = parse_mcq(pred, d["options"])
            it.update(source=d["source"], parsed=letter, correct=letter == d["answer_letter"])
        elif d["question_type"] == "yes_no":
            yn = parse_yesno(pred)
            it.update(parsed=yn, correct=yn == norm(gold))
        else:
            rec, f1 = token_scores(pred, gold)
            it.update(parsed=pred, em=exact_match(pred, gold), recall=rec, f1=f1)
            if judge is not None:
                v = judge.get(d["id"])
                it.update(verdict=v, judge_correct=v == "correct")
        items.append(it)

    rng = np.random.default_rng(EVAL_SEED)
    res: dict[str, Any] = {"dataset": dataset, "n": len(items)}
    if dataset == "pathmmu":
        res["accuracy"] = ci([i["correct"] for i in items], rng)
        for s in SOURCES:
            sub = [i["correct"] for i in items if i["source"] == s]
            res[s] = ci(sub, rng) + [len(sub)]
        res["unparseable"] = sum(i["parsed"] is None for i in items)
        return items, res
    yn = [i for i in items if i["question_type"] == "yes_no"]
    op = [i for i in items if i["question_type"] == "open_ended"]
    res["yes_no_acc"] = ci([i["correct"] for i in yn], rng)
    res["open_em"] = ci([i["em"] for i in op], rng)
    res["open_recall"] = ci([i["recall"] for i in op], rng)
    res["open_f1"] = ci([i["f1"] for i in op], rng)
    res["unparseable_yes_no"] = sum(i["parsed"] is None for i in yn)
    res["empty_open"] = sum(not i["prediction"] for i in op)
    res["n_yes_no"], res["n_open"] = len(yn), len(op)
    if judge is not None:
        res["open_judge"] = ci([i["judge_correct"] for i in op], rng)
        res["judge_missing"] = sum(i["verdict"] is None for i in op)
        res["judge_not_exact"] = sum(i["verdict"] not in ("correct", "incorrect") for i in op)
        ok = [i["correct"] if i["question_type"] == "yes_no" else i["judge_correct"] for i in items]
        res["total"] = ci(ok, np.random.default_rng(EVAL_SEED))
    # validation selection score for PathVQA runs: mean of yes/no accuracy and open exact match
    res["select_score"] = (res["yes_no_acc"][0] + res["open_em"][0]) / 2
    return items, res


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def detect_dataset(preds: Sequence[dict[str, Any]], data_dir: Path) -> tuple[str, Path]:
    """Find the data file whose first question matches the first prediction: ``(dataset, path)``."""
    q = preds[0]["messages"][0]["content"]
    for name in ("pathmmu", "pathvqa"):
        for split in ("test", "val", "train"):
            p = data_dir / f"{name}_{split}.jsonl"
            if p.exists():
                with open(p) as f:
                    if json.loads(f.readline())["messages"][0]["content"] == q:
                        return name, p
    raise SystemExit(f"no data file in {data_dir} matches the first question of the predictions")


def load_judge(name: str) -> dict[str, str] | None:
    """Question id -> verdict from ``work/judge/<name>.jsonl``, or None if that file doesn't exist."""
    from . import layout

    p = layout.judge_file(name)
    if not p.exists():
        return None
    return {r["id"]: r["verdict"] for r in read_jsonl(p)}


def score_file(path: str | Path, data_path: str | Path | None = None) -> tuple[str, dict[str, Any]]:
    """Score one prediction file, and write its per-item scores and summary (see :mod:`pathvqa_qwen.layout`).

    The data file is found from the first question unless ``data_path`` is given. Returns ``(name, summary)``.
    """
    from . import layout, paths
    from .data import write_json

    name = layout.score_name(path)
    preds = read_jsonl(path)
    if data_path:
        dp = Path(data_path)
        ds = "pathmmu" if dp.name.startswith("pathmmu") else "pathvqa"
    else:
        ds, dp = detect_dataset(preds, paths.DATA)
    items, res = score_items(ds, preds, read_jsonl(dp), load_judge(name) if ds == "pathvqa" else None)
    res = {"file": Path(path).name, **res}
    for p in (layout.items_file(name), layout.score_json(name)):
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(layout.items_file(name), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    write_json(res, layout.score_json(name))
    return name, res
