"""Download the published dataset revision and prepare the project splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pathology_vqa.datasets import COUNTS, SPLITS, prepare_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(COUNTS) + ("all",), default="all")
    parser.add_argument("--split", choices=SPLITS, nargs="+", default=SPLITS)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument(
        "--source", type=Path, help="Directory of already downloaded Parquet shards for one dataset"
    )
    args = parser.parse_args()
    if args.source and args.dataset == "all":
        parser.error("--source requires either --dataset pathvqa or --dataset pathmmu")
    config = Path(__file__).resolve().parents[1] / "configs" / "dataset_shards.json"
    manifest = json.loads(config.read_text(encoding="utf-8"))
    datasets = list(COUNTS) if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        for split in dict.fromkeys(args.split):
            shards = []
            for filename, digest in sorted(manifest["shards"][dataset].items()):
                name = Path(filename).name
                if not name.startswith(split + "-"):
                    continue
                if args.source:
                    path = args.source / name
                else:
                    from huggingface_hub import hf_hub_download

                    path = Path(
                        hf_hub_download(
                            repo_id=manifest["repository"],
                            repo_type="dataset",
                            revision=manifest["revision"],
                            filename=filename,
                        )
                    )
                shards.append((path, digest))
            count, images = prepare_split(dataset, split, shards, args.output)
            print(f"{dataset}/{split}: {count:,} questions, {images:,} images")


if __name__ == "__main__":
    main()
