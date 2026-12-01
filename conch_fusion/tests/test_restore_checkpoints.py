import hashlib
from pathlib import Path
from runpy import run_path
from zipfile import ZipFile

import pytest

restore = run_path(str(Path(__file__).resolve().parents[1] / "scripts/restore_checkpoints.py"))[
    "restore"
]


@pytest.mark.parametrize("layout", ["zip", "project", "parent"])
@pytest.mark.parametrize("filename", [None, "pathmmu_text_tuned_fusion.pt"])
def test_restore_checks_and_reuses_selected_file(
    tmp_path: Path, layout: str, filename: str | None
) -> None:
    content = b"checkpoint fixture"
    member = "PathVQA/artifacts/example/runs/model/best.pt"
    checksum = hashlib.sha256(content).hexdigest()
    record = {"run": "model", "archive_member": member, "sha256": checksum}
    if filename:
        record["filename"] = filename
    if layout == "zip":
        source = tmp_path / "archive.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr(member, content)
    else:
        original = tmp_path / member
        original.parent.mkdir(parents=True)
        original.write_bytes(content)
        source = tmp_path / "PathVQA" if layout == "project" else tmp_path
    dest = tmp_path / "restored"
    (path,) = restore(source, dest, [record])
    assert path == dest / (filename or "model/best.pt")
    assert path.read_bytes() == content
    mtime = path.stat().st_mtime_ns
    assert restore(source, dest, [record]) == [path]
    assert path.stat().st_mtime_ns == mtime


def test_checksum_failure_does_not_publish_file(tmp_path: Path) -> None:
    source = tmp_path / "archive.zip"
    member = "PathVQA/artifacts/runs/model/best.pt"
    with ZipFile(source, "w") as archive:
        archive.writestr(member, b"wrong checkpoint")
    record = {"run": "model", "archive_member": member, "sha256": "0" * 64}
    dest = tmp_path / "restored"
    with pytest.raises(ValueError, match="checksum"):
        restore(source, dest, [record])
    assert list((dest / "model").iterdir()) == []
