#!/usr/bin/env python3
"""Generate data/manifest.json with checksums for the large data files.

The data files themselves are not tracked by Git; the manifest is, so the exact
inputs used by an experiment remain identifiable without versioning ~100 MB.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "paths.yaml"


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        paths = yaml.safe_load(handle)

    entries = {}
    for name, relative in paths["files"].items():
        if name == "manifest":
            continue
        path = ROOT / relative
        if not path.exists():
            entries[name] = {"path": relative, "exists": False}
            continue
        entries[name] = {
            "path": relative,
            "exists": True,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": entries,
    }
    output = ROOT / paths["files"]["manifest"]
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
