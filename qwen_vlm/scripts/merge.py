"""Phase 2: merge the chosen E2 adapter into its base model (the starting weights of E3), on CPU.

Writes $PVQ_OUTPUT_DIR/merged/e2_qwen35-<size>. Use the inference environment (.venv-infer).

Usage: python scripts/merge.py --size 4B [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from pathvqa_qwen import config, paths, training
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", required=True, choices=["4B", "9B"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    set_seed(EVAL_SEED, "merge")  # deterministic; logged for uniformity
    cfg = config.train_config("E2", args.size)
    with open(Path(training.latest_run(cfg)) / "chosen.json") as f:
        adapter = json.load(f)["chosen"]
    argv = training.merge_command(adapter, str(paths.OUTPUT / cfg["merge_to"]))
    print(shlex.join(argv), flush=True)
    if not args.dry_run:
        sys.exit(subprocess.call(argv))


if __name__ == "__main__":
    main()
