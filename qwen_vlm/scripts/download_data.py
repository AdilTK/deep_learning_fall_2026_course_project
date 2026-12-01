"""Download the pinned dataset revision (and optionally the model weights) from the Hugging Face Hub.

Phase 2 files go to $PVQ_DATA_DIR/hf (revision from configs/data.yaml), Phase 1 files to $PVQ_DATA_DIR/hf_zeroshot,
and models to $PVQ_MODELS_DIR/<repo name>. Run this on a node with internet access (login node); compute jobs then
use HF_HUB_OFFLINE=1.

Usage:
    python scripts/download_data.py                  # Phase 2 data
    python scripts/download_data.py --zeroshot       # + Phase 1 data
    python scripts/download_data.py --models         # + Qwen3.5-4B/9B, Patho-R1-7B, Qwen3.6-27B
"""

from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download

from pathvqa_qwen import config, paths
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zeroshot", action="store_true", help="also download the Phase 1 snapshot")
    ap.add_argument("--models", action="store_true", help="also download the model weights")
    args = ap.parse_args()
    set_seed(EVAL_SEED, "download_data")  # nothing random here; logged for uniformity
    cfg = config.load("data.yaml")
    d = snapshot_download(cfg["repo_id"], repo_type="dataset", revision=cfg["revision"],
                          allow_patterns=cfg["phase2_include"], local_dir=paths.DATA / "hf")  # fmt: skip
    print(f"phase 2 data @ {cfg['revision']} -> {d}")
    if args.zeroshot:
        d = snapshot_download(cfg["repo_id"], repo_type="dataset", revision=cfg["zeroshot_revision"],
                              allow_patterns=cfg["zeroshot_include"], local_dir=paths.DATA / "hf_zeroshot")  # fmt: skip
        print(f"phase 1 data @ {cfg['zeroshot_revision']} -> {d}")
    if args.models:
        for m in cfg["models"]:
            d = snapshot_download(m, local_dir=paths.MODELS / m.split("/")[-1])
            print(f"{m} -> {d}")


if __name__ == "__main__":
    main()
