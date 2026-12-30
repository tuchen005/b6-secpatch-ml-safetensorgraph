"""Build metadata.json with SHA-256 fingerprint manifest for SafeTensorGraph."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    manifest: dict[str, str] = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        if any(part in (".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv") for part in p.parts):
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel == "metadata.json":
            continue
        manifest[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    meta = {
        "schema_version": "1.0.0",
        "task_id": "b6-secpatch-ml-safetensorgraph",
        "problem_id": 22632,
        "series_item_code": "#13619",
        "domain": "机器学习框架",
        "task_type": "Security Patching",
        "difficulty": "expert",
        "license": "MIT",
        "ai_training_and_modification_allowed": True,
        "sha256_manifest": manifest,
    }
    (ROOT / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Generated metadata.json with {len(manifest)} SHA-256 entries.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
