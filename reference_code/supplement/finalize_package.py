#!assets/env python3
"""Create environment metadata, file index, and package checksums."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def all_files() -> list[Path]:
    return sorted(
        path for path in ROOT.rglob("*")
        if path.is_file() and path.name not in {"SHA256SUMS", "FILE_INDEX.tsv"}
        and "__pycache__" not in path.parts
    )


def main() -> None:
    environment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "packages_used_by_builder": {
            "numpy": version("numpy"),
            "scikit-learn": version("scikit-learn"),
        },
        "execution_boundary": (
            "Saved-score aggregation and archived-output indexing only; no model, "
            "scorer, timer, bootstrap, sign-flip, or simulation rerun."
        ),
    }
    (ROOT / "ENVIRONMENT.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    files = all_files()
    index_path = ROOT / "FILE_INDEX.tsv"
    with index_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["relative_path", "bytes", "mtime_utc"])
        for path in files:
            stat = path.stat()
            writer.writerow([
                path.relative_to(ROOT).as_posix(),
                stat.st_size,
                datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            ])

    # Include FILE_INDEX in checksums; omit only SHA256SUMS itself.
    checksum_files = sorted(
        path for path in ROOT.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS" and "__pycache__" not in path.parts
    )
    lines = []
    for path in checksum_files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(ROOT).as_posix()}")
    (ROOT / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Indexed {len(files)} files and wrote {len(lines)} checksums.")


if __name__ == "__main__":
    main()
