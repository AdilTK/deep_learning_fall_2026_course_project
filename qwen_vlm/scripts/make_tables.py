"""Final result tables as CSV + PNG, from results/scores/*.json and results/phase1/summary.json.

Writes results/tables/{phase2_pathmmu,phase2_pathvqa,phase1_zeroshot}.{csv,png}.

Usage: python scripts/make_tables.py
"""

from __future__ import annotations

import json

from pathvqa_qwen import paths, tables
from pathvqa_qwen.scoring import SOURCES
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def main() -> None:
    set_seed(EVAL_SEED, "make_tables")  # CIs were computed by score.py with seed 0; nothing random here
    out = paths.RESULTS / "tables"
    out.mkdir(parents=True, exist_ok=True)
    mmu, vqa = tables.phase2_rows(paths.RESULTS / "scores")

    tables.write_csv(mmu, out / "phase2_pathmmu.csv")
    tables.write_csv(vqa, out / "phase2_pathvqa.csv")
    with open(paths.RESULTS / "phase1" / "summary.json") as f:
        p1 = tables.phase1_rows(json.load(f))
    tables.write_csv(p1, out / "phase1_zeroshot.csv")

    # PNGs (for slides)
    def g(m: str) -> str:
        return f"Qwen3.5-{m[:2]}"

    rows = [(g(r["model"]), r["setting"], [(r["accuracy"][0], r["accuracy"][1:])] + [(r[s][0], None) for s in SOURCES])
            for r in mmu]  # fmt: skip
    tables.draw("PathMMU test", "1,165 multiple-choice questions · accuracy (%) with 95% bootstrap CI · per-source "
                "accuracy · bold = best per model size", ["Model", "Setting", "Accuracy"] + SOURCES, rows,
                out / "phase2_pathmmu.png", [1.4, 2.1, 1.3] + [1.05] * 5)  # fmt: skip
    keys = ["total", "yes_no_acc", "open_judge", "open_recall", "open_f1"]
    rows = [(g(r["model"]), r["setting"], [(r[k][0], r[k][1:]) for k in keys]) for r in vqa]
    tables.draw("PathVQA test", "3,362 yes/no + 3,357 open-ended questions · % with 95% bootstrap CI · bold = best per "
                "model size\nTotal = correct answers over all 6,719 questions (open-ended graded by the Qwen3.6-27B "
                "judge)", ["Model", "Setting", "Total\n(yes/no + judge)", "Yes/no\naccuracy", "Open:\nLLM judge",
                           "Open:\ntoken recall", "Open:\ntoken F1"], rows, out / "phase2_pathvqa.png",
                [1.4, 2.1] + [1.6] + [1.45] * 4)  # fmt: skip
    keys = ["pathmmu", "pathvqa_yesno", "pathvqa_open_judge", "pathvqa_judge", "avg_question", "avg_benchmark"]
    rows = [("Zero-shot", r["name"], [(r[k], None) for k in keys]) for r in p1]
    tables.draw("Phase 1: zero-shot", "PathMMU original test (8,437) + PathVQA test (6,719) · accuracy (%) · open-ended "
                "graded by the Qwen3.6-27B judge · bold = best", ["", "Model", "PathMMU", "PathVQA\nyes/no",
                "PathVQA\nopen (judge)", "PathVQA\noverall", "Avg /\nquestion", "Avg /\nbenchmark"], rows,
                out / "phase1_zeroshot.png", [1.2, 2.3] + [1.25] * 6, group_size=5)  # fmt: skip
    print(f"tables -> {out}")


if __name__ == "__main__":
    main()
