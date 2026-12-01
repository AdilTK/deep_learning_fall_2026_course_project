"""Fetch the official CONCH encoder into the local checkpoints directory."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

from pathology_vqa.datasets import file_digest
from pathology_vqa.encoder import CONCH_SHA256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("checkpoints/conch"))
    args = parser.parse_args()
    filename = "pytorch_model.bin"
    destination = args.directory / filename
    if not destination.is_file():
        destination = Path(
            hf_hub_download(
                "MahmoodLab/CONCH",
                filename,
                revision="f9ca9f877171a28ade80228fb195ac5d79003357",
                local_dir=args.directory,
            )
        )
    if file_digest(destination) != CONCH_SHA256:
        raise SystemExit(f"Encoder checksum does not match the official checkpoint: {destination}")
    print(destination)


if __name__ == "__main__":
    main()
