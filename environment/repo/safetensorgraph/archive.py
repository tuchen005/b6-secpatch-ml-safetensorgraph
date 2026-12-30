"""Baseline weight archive extractor (vulnerable: missing ZipSlip/symlink/bomb checks)."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path


def extract_weight_archive(
    zip_path: str | Path,
    dest_dir: str | Path,
    max_files: int = 64,
    max_total_bytes: int = 8 * 1024 * 1024,
) -> list[Path]:
    """Extract all files from a ZIP weight archive into dest_dir."""
    _ = (max_files, max_total_bytes)
    root = Path(dest_dir)
    root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = Path(os.path.join(str(root), info.filename))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info.filename))
            extracted.append(target)
    return sorted(extracted)
