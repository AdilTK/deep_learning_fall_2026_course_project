"""LLM judge (Qwen3.6-27B, 1 GPU) for open-ended PathVQA answers. Settings: configs/judge.yaml.

Phase 2: one engine judges every given prediction file that has no verdict file yet, and writes
work/judge/<name>.jsonl (id, question, reference, prediction, verdict).
Phase 1: judges one shard of all (model, question) pairs from the raw zero-shot outputs (replies cut off at
max_tokens have no answer and are skipped), and writes work/phase1/judge/shard<i>of<n>.jsonl.

Usage:
    python scripts/judge.py --phase 2 work/predictions/test/*_pathvqa_test.jsonl work/predictions/baseline/*pathvqa*
    python scripts/judge.py --phase 1 --shard 0
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Any

from pathvqa_qwen import config, judge, layout, paths, scoring, zeroshot_scoring
from pathvqa_qwen.seeding import set_seed


def phase2_items(path: str) -> list[dict[str, Any]]:
    """Open-ended items of one prediction file, joined to its data file by position (as in scoring)."""
    preds = scoring.read_jsonl(path)
    _, dp = scoring.detect_dataset(preds, paths.DATA)
    out = []
    for p, d in zip(preds, scoring.read_jsonl(dp), strict=True):
        assert p["messages"][0]["content"] == d["messages"][0]["content"], d["id"]
        if d["question_type"] == "open_ended":
            q = d["messages"][0]["content"].split("Question: ", 1)[1]
            out.append({"id": d["id"], "question": q, "reference": d["messages"][1]["content"],
                        "prediction": scoring.clean(p["response"])})  # fmt: skip
    return out


def write_jsonl(rows: list[dict[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", type=int, choices=[1, 2], default=2)
    ap.add_argument("--shard", type=int, default=0, help="phase 1 only")
    ap.add_argument("files", nargs="*", help="phase 2 prediction files")
    args = ap.parse_args()
    jcfg = config.load("judge.yaml")
    cfg = {"model": jcfg["model"], **jcfg[f"phase{args.phase}"]}
    set_seed(cfg["engine"]["seed"], "judge")
    t0 = time.time()
    if args.phase == 2:
        todo = []
        for f in args.files:
            out = layout.judge_file(layout.score_name(f))
            if out.exists():
                print(f"[skip] {out} exists")
            else:
                todo.append((out, phase2_items(f)))
        if not todo:
            return
        flat = [it for _, items in todo for it in items]
        print(f"judging {len(flat)} answers from {len(todo)} files", flush=True)
        verdicts = iter(judge.run(flat, cfg))
        for out, items in todo:
            write_jsonl([{**it, "verdict": next(verdicts)} for it in items], out)
            print(f"{out}: {len(items)} verdicts ({(time.time() - t0) / 60:.1f} min)", flush=True)
        return

    n = cfg["nshards"]
    out = layout.phase1_dir() / "judge" / f"shard{args.shard}of{n}.jsonl"
    if out.exists():
        print(f"[skip] {out} exists")
        return
    with open(paths.DATA / "zeroshot" / "pathvqa_test.jsonl") as f:
        qs = {r["id"]: r["question"] for r in map(json.loads, f)}
    items = []
    for p in sorted(glob.glob(str(layout.phase1_dir() / "raw" / f"*_shard*of{n}.jsonl"))):
        for r in scoring.read_jsonl(p):
            if r["question_type"] == "open_ended" and r["finish"] != "length":
                items.append({"model": r["model"], "id": r["id"], "question": qs[r["id"]], "reference": r["answer"],
                              "prediction": zeroshot_scoring.final_answer(r["response"])})  # fmt: skip
    items.sort(key=lambda x: (x["model"], x["id"]))
    items = items[args.shard :: n]
    print(f"judge shard {args.shard}/{n}: {len(items)} items", flush=True)
    replies = judge.run(items, cfg)
    write_jsonl([{**it, "verdict_raw": v, "judge_correct": judge.parse_verdict(v, strict=cfg["strict"])}
                 for it, v in zip(items, replies, strict=True)], out)  # fmt: skip
    print(f"done {len(items)} in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
