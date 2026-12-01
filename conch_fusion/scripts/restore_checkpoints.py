"""Restore selected fusion weights from the original project archive."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import nullcontext
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def verify(path: Path, expected: str) -> None:
    """Verify the recorded SHA-256 before using a checkpoint."""
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checkpoint checksum differs: {path.name}")


def restore(source: Path, output: Path, records: list[dict[str, str]]) -> list[Path]:
    """Copy the selected files from a zip or an extracted project folder."""
    installed = []
    archive = nullcontext(None) if source.is_dir() else ZipFile(source)
    with archive as opened:
        for item in records:
            target = output / item.get("filename", f"{item['run']}/best.pt")
            if target.exists():
                verify(target, item["sha256"])
                installed.append(target)
                continue
            member = Path(item["archive_member"])
            if opened is None:
                src = source / member
                if not src.is_file() and source.name == member.parts[0]:
                    src = source.joinpath(*member.parts[1:])
                handle = src.open("rb")
            else:
                handle = opened.open(member.as_posix())
            with handle:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                    staged = Path(temp.name)
                try:
                    with staged.open("wb") as dest:
                        shutil.copyfileobj(handle, dest, length=1024 * 1024)
                    verify(staged, item["sha256"])
                    os.replace(staged, target)
                finally:
                    staged.unlink(missing_ok=True)
            installed.append(target)
    return installed


def main() -> None:
    """Read the release manifest and restore the requested run IDs."""
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "checkpoints/manifest.json").read_text())
    main_runs = [item["run"] for item in manifest["selected_checkpoints"]]
    entries = {
        item["run"]: item
        for item in manifest["selected_checkpoints"] + manifest["baseline_checkpoints"]
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="PathVQA.zip or the extracted PathVQA directory")
    parser.add_argument("--output", type=Path, default=root / "checkpoints")
    parser.add_argument("--run", action="append", choices=entries, help="Restore just this run")
    args = parser.parse_args()
    try:
        selected = [entries[key] for key in dict.fromkeys(args.run or main_runs)]
        for path in restore(args.source, args.output, selected):
            print(path)
    except (OSError, KeyError, ValueError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
