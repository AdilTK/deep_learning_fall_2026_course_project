"""Phase 2 inference with swift infer + vLLM (1 GPU), with the same settings for every model (configs/infer/phase2.yaml).

Modes:
    baseline  base model on a test set           -> work/predictions/baseline/qwen35-<size>_<ds>_test.jsonl
    val       one checkpoint on validation       -> work/predictions/val/<run>/checkpoint-<N>.jsonl
    test      the chosen checkpoint on a test set -> work/predictions/test/<run>_<ds>_test.jsonl
An existing, non-empty output is skipped. Outputs are written to <out>.tmp and renamed when complete.

Usage:
    python scripts/infer.py baseline --size 4B --dataset pathvqa
    python scripts/infer.py val --exp E1 --size 4B --index 3          # 4th checkpoint by step
    python scripts/infer.py test --exp E3 --size 9B --dataset pathmmu
    python scripts/infer.py ... --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from pathvqa_qwen import config, inference, layout, paths, training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["baseline", "val", "test"])
    ap.add_argument("--size", required=True, choices=["4B", "9B"])
    ap.add_argument("--exp", choices=["E1", "E2", "E3"])
    ap.add_argument("--dataset", choices=["pathmmu", "pathvqa"])
    ap.add_argument("--index", type=int, help="val mode: checkpoint index by step (SLURM array task id)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    icfg = config.load("infer/phase2.yaml")
    print(f"[infer] seed={icfg['seed']} (greedy decoding, temperature {icfg['temperature']})", file=sys.stderr)
    adapters = None
    if args.mode == "baseline":
        model, data, out = f"Qwen/Qwen3.5-{args.size}", paths.DATA / f"{args.dataset}_test.jsonl", None
        out = layout.baseline_pred(args.size, args.dataset)
    else:
        tcfg = config.train_config(args.exp, args.size)
        model, run = tcfg["model"], layout.run_name(args.exp, args.size)
        if args.mode == "val":
            cks = training.checkpoints(training.latest_run(tcfg))
            if args.index >= len(cks):
                print(f"index {args.index}: run has only {len(cks)} checkpoints")
                return
            adapters, data = cks[args.index], paths.DATA / tcfg["val_data"]
            out = layout.val_pred(run, adapters)
        else:
            run_dir = Path(training.latest_run(tcfg))
            with open(run_dir / "chosen.json") as f:
                adapters = json.load(f)["chosen"]
            if not os.path.isabs(adapters):  # older chosen.json files store project-relative paths
                adapters = str(run_dir / Path(adapters).name)
            data, out = paths.DATA / f"{args.dataset}_test.jsonl", layout.test_pred(run, args.dataset)
    if out.exists() and out.stat().st_size and not args.dry_run:
        print(f"[skip] {out} exists")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{out}.tmp")
    env, argv = inference.swift_infer_command(model, str(data), str(tmp), icfg, adapters)
    print(" ".join(f"{k}={v}" for k, v in env.items()), shlex.join(argv), flush=True)
    if args.dry_run:
        return
    tmp.unlink(missing_ok=True)
    rc = subprocess.call(argv, env={**os.environ, **env})
    if rc == 0:
        tmp.replace(out)
        with open(out) as f:
            print(f"{sum(1 for _ in f)} rows -> {out}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
