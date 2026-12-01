"""Judge validation sheet: 150 random open-ended PathVQA baseline answers (both models, seed 0) for human labelling.

results/judge_validation/judge_validation.csv has no judge verdicts; fill its ``label`` column with
correct/incorrect. The verdicts for the same rows are in results/judge_validation/judge_validation_key.csv. Once the
sheet is labelled, ``--agreement`` prints raw agreement and Cohen's kappa and lists the disagreements.

Usage: python scripts/make_judge_sheet.py [--agreement]
"""

from __future__ import annotations

import argparse
import csv
import random

from pathvqa_qwen import layout, paths, scoring
from pathvqa_qwen.seeding import EVAL_SEED, set_seed

OUT = paths.RESULTS / "judge_validation"


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa of two label lists."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def make() -> None:
    rows = []
    for m in ("qwen35-4b", "qwen35-9b"):
        rows += [{"model": m, **r} for r in scoring.read_jsonl(layout.judge_file(f"{m}_pathvqa_test"))]
    random.Random(EVAL_SEED).shuffle(rows)
    sample = rows[:150]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "judge_validation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "model", "id", "question", "reference", "prediction", "label"])
        for i, r in enumerate(sample):
            w.writerow([i, r["model"], r["id"], r["question"], r["reference"], r["prediction"], ""])
    with open(OUT / "judge_validation_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "model", "id", "verdict"])
        for i, r in enumerate(sample):
            w.writerow([i, r["model"], r["id"], r["verdict"]])
    print(f"wrote {len(sample)} rows -> {OUT}")


def agreement() -> None:
    with open(OUT / "judge_validation.csv") as f:
        sheet = list(csv.DictReader(f))
    with open(OUT / "judge_validation_key.csv") as f:
        key = {r["n"]: r["verdict"] for r in csv.DictReader(f)}
    done = [r for r in sheet if r["label"].strip()]
    if not done:
        raise SystemExit("no labels yet: fill the `label` column of judge_validation.csv")
    human = [r["label"].strip().lower() for r in done]
    llm = [key[r["n"]] for r in done]
    agree = sum(h == j for h, j in zip(human, llm, strict=True))
    print(f"{len(done)} labelled, agreement {agree / len(done):.1%}, Cohen's kappa {cohen_kappa(human, llm):.3f}")
    for r, h, j in zip(done, human, llm, strict=True):
        if h != j:
            print(
                f"  #{r['n']} human={h} judge={j} | Q: {r['question']} | ref: {r['reference']} | pred: {r['prediction']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agreement", action="store_true")
    args = ap.parse_args()
    set_seed(EVAL_SEED, "make_judge_sheet")
    agreement() if args.agreement else make()


if __name__ == "__main__":
    main()
