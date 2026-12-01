"""Phase 2: one LoRA SFT run (ms-swift), from configs/train/<exp>_<size>.yaml.

Use the training environment (.venv-train). The run is written to $PVQ_OUTPUT_DIR/<run_dir>/v<N>-<timestamp>/
(checkpoint-*/, logging.jsonl). E3 starts from the merged E2 model, so run scripts/merge.py first.

Usage: python scripts/train.py --exp E1 --size 4B [--dry-run] [-- extra swift args]
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys

from pathvqa_qwen import config, training
from pathvqa_qwen.seeding import set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=["E1", "E2", "E3"])
    ap.add_argument("--size", required=True, choices=["4B", "9B"])
    ap.add_argument("--dry-run", action="store_true", help="print the command only")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="extra swift sft arguments after --")
    args = ap.parse_args()
    cfg = config.train_config(args.exp, args.size)
    set_seed(cfg["seed"], "train")  # swift sft also gets --seed 42
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    env, argv = training.sft_command(cfg, extra)
    print(" ".join(f"{k}={v}" for k, v in env.items()), shlex.join(argv), flush=True)
    if args.dry_run:
        return
    sys.exit(subprocess.call(argv, env={**os.environ, **env}))


if __name__ == "__main__":
    main()
