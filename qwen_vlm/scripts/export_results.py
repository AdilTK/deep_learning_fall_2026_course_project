"""Export the small committed CSVs in results/ from the pipeline outputs (no question or answer text).

    results/training/training_log.csv     per logged step of all 6 LoRA runs (from each run's logging.jsonl)
    results/training/val_scores.csv       every validated checkpoint + which one was chosen (from chosen.json)
    results/per_question/pathvqa_test.csv per question x 8 models (from work/scores/*.items.jsonl)
    results/per_question/pathmmu_test.csv
    results/phase1/phase1_outputs.csv.gz  per Phase 1 model x question (from work/phase1/{scored,raw})

Usage: python scripts/export_results.py [--skip-phase1]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from typing import Any

from pathvqa_qwen import config, layout, paths, scoring, tables, training
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def nwords(s: str | None) -> int:
    """Whitespace word count of raw text."""
    return len((s or "").split())


def write(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":  # mtime=0: byte-identical output on every run
        f = io.TextIOWrapper(gzip.GzipFile(path, "wb", mtime=0), newline="")
    else:
        f = open(path, "w", newline="")  # noqa: SIM115
    with f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def training_log(runs: dict[str, dict[str, Any]]) -> None:
    rows = []
    for label, cfg in runs.items():
        steps: dict[int, dict[str, Any]] = {}
        for e in scoring.read_jsonl(Path(training.latest_run(cfg)) / "logging.jsonl"):
            if "global_step/max_steps" not in e or "train_runtime" in e:
                continue  # model-info line / end-of-training summary
            s = int(e["global_step/max_steps"].split("/")[0])
            row = steps.setdefault(s, {"epoch": e["epoch"]})
            if "loss" in e:
                row.update(train_loss=e["loss"], learning_rate=e.get("learning_rate"), grad_norm=e.get("grad_norm"),
                           memory_gb=e.get("memory(GiB)"), speed=e.get("train_speed(s/it)"))  # fmt: skip
            if "eval_loss" in e:
                row["eval_loss"] = e["eval_loss"]
                row.setdefault("memory_gb", e.get("memory(GiB)"))
                row.setdefault("speed", e.get("train_speed(s/it)"))
        for s in sorted(steps):
            v, sp = steps[s], steps[s].get("speed")
            rows.append([label, s, v["epoch"], v.get("train_loss", ""), v.get("eval_loss", ""),
                         v.get("learning_rate", ""), v.get("grad_norm", ""), v.get("memory_gb", ""),
                         round(1 / sp, 6) if sp else ""])  # fmt: skip
    write(paths.RESULTS / "training" / "training_log.csv",
          ["run", "step", "epoch", "train_loss", "eval_loss", "learning_rate", "grad_norm", "memory_gb",
           "train_speed_it_s"], rows)  # fmt: skip


def val_scores(runs: dict[str, dict[str, Any]]) -> None:
    rows = []
    for label, cfg in runs.items():
        with open(Path(training.latest_run(cfg)) / "chosen.json") as f:
            c = json.load(f)
        for a in sorted(c["all"], key=lambda a: int(a["checkpoint"].rsplit("-", 1)[1])):
            rows.append([label, int(a["checkpoint"].rsplit("-", 1)[1]), a["dataset"], a.get("accuracy", ""),
                         a.get("yes_no_acc", ""), a.get("open_em", ""), a["score"],
                         int(a["checkpoint"] == c["chosen"])])  # fmt: skip
    write(paths.RESULTS / "training" / "val_scores.csv",
          ["run", "step", "val_dataset", "mc_accuracy", "yesno_acc", "open_em", "selection_score", "chosen"], rows)  # fmt: skip


def per_question() -> None:
    models = {label: prefix for label, _, prefix in tables.PHASE2_MODELS}
    data = scoring.read_jsonl(paths.DATA / "pathvqa_test.jsonl")
    cols = {m: scoring.read_jsonl(layout.items_file(f"{p}_pathvqa_test")) for m, p in models.items()}
    for m, its in cols.items():
        assert [i["id"] for i in its] == [d["id"] for d in data], m
    header = ["qid", "image_id", "qtype", "question_first_word", "ref_answer_words", "ref_yesno"]
    for m in models:
        header += [f"{m}_correct", f"{m}_em", f"{m}_recall", f"{m}_pred_words", f"{m}_pred_yesno"]
    rows = []
    for k, d in enumerate(data):
        yn = d["question_type"] == "yes_no"
        q, ref = d["messages"][0]["content"].split("Question: ", 1)[1], d["messages"][1]["content"]
        row = [d["id"], Path(d["images"][0]).stem[:16], "yesno" if yn else "open", (q.split() or [""])[0].lower(),
               nwords(ref), ref.strip().lower() if yn else ""]  # fmt: skip
        for m in models:
            it = cols[m][k]
            pred = scoring.clean(it["prediction"])
            if yn:
                row += [int(it["correct"]), "", "", nwords(pred), scoring.parse_yesno(pred) or "none"]
            else:
                row += [int(it["judge_correct"]), int(it["em"]), round(it["recall"], 4), nwords(pred), ""]
        rows.append(row)
    write(paths.RESULTS / "per_question" / "pathvqa_test.csv", header, rows)

    data = scoring.read_jsonl(paths.DATA / "pathmmu_test.jsonl")
    cols = {m: scoring.read_jsonl(layout.items_file(f"{p}_pathmmu_test")) for m, p in models.items()}
    for m, its in cols.items():
        assert [i["id"] for i in its] == [d["id"] for d in data], m
    header = ["qid", "source", "n_options"] + [
        f"{m}_{c}" for m in models for c in ("correct", "parseable", "pred_words")
    ]
    rows = []
    for k, d in enumerate(data):
        row = [d["id"], d["source"], len(d["options"])]
        for m in models:
            it = cols[m][k]
            row += [int(it["correct"]), int(it["parsed"] is not None), nwords(scoring.clean(it["prediction"]))]
        rows.append(row)
    write(paths.RESULTS / "per_question" / "pathmmu_test.csv", header, rows)


def phase1_outputs() -> None:
    qtypes = {"pathmmu": "mc", "pathvqa_yesno": "yesno", "pathvqa_open": "open"}
    rows = []
    for label, name, _ in tables.PHASE1_MODELS:
        raw = {}
        for f in sorted((layout.phase1_dir() / "raw").glob(f"{name}_shard*of4.jsonl")):
            for r in scoring.read_jsonl(f):
                assert r["id"] not in raw
                raw[r["id"]] = r
        for s in scoring.read_jsonl(layout.phase1_dir() / "scored" / f"{name}.jsonl"):
            r, qt, jd = raw[s["id"]], qtypes[s["group"]], s.get("judge")
            rows.append([label, "pathmmu" if qt == "mc" else "pathvqa", qt, s["id"], int(s["correct"]),
                         "" if jd is None else int(bool(jd)), int(s.get("pred") not in (None, "")), r["n_tokens"],
                         int(r["finish"] == "length")])  # fmt: skip
    write(paths.RESULTS / "phase1" / "phase1_outputs.csv.gz",
          ["model", "dataset", "qtype", "qid", "correct", "judge_correct", "parseable", "output_tokens",
           "hit_max_tokens"], rows)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-phase1", action="store_true")
    ap.add_argument("--skip-training", action="store_true", help="no training runs available (e.g. results only)")
    args = ap.parse_args()
    set_seed(EVAL_SEED, "export_results")
    if not args.skip_training:
        runs = {
            layout.label(layout.run_name(e, s)): config.train_config(e, s) for e in layout.EXPS for s in layout.SIZES
        }
        runs = dict(sorted(runs.items(), key=lambda kv: (kv[0][3:], kv[0][:2])))  # E1 4B, E1 9B, E2 4B, ...
        training_log(runs)
        val_scores(runs)
    per_question()
    if not args.skip_phase1:
        phase1_outputs()


if __name__ == "__main__":
    main()
