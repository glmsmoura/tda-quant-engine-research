"""Data manifest generation and integrity verification."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

DEFAULT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ManifestCheck:
    ok: bool
    problems: tuple[str, ...]


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _shape(path: Path) -> tuple[int, int]:
    if path.suffix.lower() == ".parquet":
        metadata = pq.ParquetFile(path).metadata
        return int(metadata.num_rows), int(metadata.num_columns)
    with path.open(encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    start = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip() and not line.lstrip().startswith("#")
        ),
        None,
    )
    if start is None:
        raise ValueError(f"{path} has no CSV header row")
    reader = csv.reader(lines[start:])
    header = next(reader)
    rows = sum(1 for row in reader if row and any(cell.strip() for cell in row))
    return rows, len(header)


def _files_config(root: Path) -> dict[str, str]:
    with (root / "config" / "paths.yaml").open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    files = payload.get("files")
    if not isinstance(files, dict):
        raise ValueError("paths.yaml missing 'files' mapping")
    return {str(key): str(value) for key, value in files.items()}


def build_manifest(root: Path | None = None) -> dict[str, Any]:
    project_root = Path(root) if root is not None else DEFAULT_ROOT
    entries: dict[str, Any] = {}
    for name, relative in _files_config(project_root).items():
        if name == "manifest":
            continue
        path = project_root / relative
        if not path.exists():
            entries[name] = {"path": relative, "exists": False}
            continue
        rows, columns = _shape(path)
        entries[name] = {
            "path": relative,
            "exists": True,
            "rows": rows,
            "columns": columns,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": entries,
    }


def write_manifest(root: Path | None = None) -> Path:
    project_root = Path(root) if root is not None else DEFAULT_ROOT
    manifest = build_manifest(project_root)
    files = _files_config(project_root)
    output = project_root / files["manifest"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


def check_manifest(root: Path | None = None) -> ManifestCheck:
    project_root = Path(root) if root is not None else DEFAULT_ROOT
    files = _files_config(project_root)
    manifest_path = project_root / files["manifest"]
    if not manifest_path.exists():
        return ManifestCheck(ok=False, problems=(f"manifest not found: {manifest_path}",))
    recorded = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", {})
    problems: list[str] = []
    for name, relative in files.items():
        if name == "manifest":
            continue
        path = project_root / relative
        entry = recorded.get(name)
        if entry is None:
            problems.append(f"{name}: missing from manifest")
            continue
        if not path.exists():
            if entry.get("exists"):
                problems.append(f"{name}: file missing at {relative}")
            continue
        if not entry.get("exists"):
            problems.append(f"{name}: file exists but manifest marks it absent")
            continue
        actual_hash = sha256(path)
        if entry.get("sha256") != actual_hash:
            problems.append(
                f"{name}: sha256 mismatch (manifest {entry.get('sha256')}, actual {actual_hash})"
            )
        try:
            rows, columns = _shape(path)
        except Exception as exc:  # pragma: no cover - defensive diagnostics
            problems.append(f"{name}: cannot read shape: {exc}")
        else:
            if entry.get("rows") != rows or entry.get("columns") != columns:
                problems.append(
                    f"{name}: shape mismatch (manifest "
                    f"{entry.get('rows')}x{entry.get('columns')}, "
                    f"actual {rows}x{columns})"
                )
    return ManifestCheck(ok=not problems, problems=tuple(problems))
