"""Phase 2 frozen data-snapshot provenance."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from tda_engine.io.manifest import sha256

SNAPSHOT_VERSION = "1.0.0"
DEFAULT_PHASE2_INPUTS: tuple[str, ...] = (
    "market_data",
    "prices_clean",
    "earnings_clean_parquet",
    "labels_parquet",
)
_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "ripser", "persim")


def _shape(path: Path) -> tuple[int, int | None]:
    if path.suffix.lower() == ".parquet":
        metadata = pq.ParquetFile(path).metadata
        return int(metadata.num_rows), int(metadata.num_columns)
    if path.suffix.lower() == ".json":
        return len(path.read_text(encoding="utf-8").splitlines()), None
    if path.suffix.lower() in (".yaml", ".yml"):
        return len(path.read_text(encoding="utf-8").splitlines()), None
    with path.open(encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    start = next(
        (i for i, line in enumerate(lines) if line.strip() and not line.lstrip().startswith("#")),
        None,
    )
    if start is None:
        raise ValueError(f"{path} has no header row")
    reader = csv.reader(lines[start:])
    header = next(reader)
    rows = sum(1 for row in reader if row and any(cell.strip() for cell in row))
    return rows, len(header)


def _entry(root: Path, relative: str) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f"required snapshot input missing: {relative}")
    rows, columns = _shape(path)
    return {
        "path": relative,
        "rows": rows,
        "columns": columns,
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def _git_commit(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except OSError, subprocess.CalledProcessError:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_phase2_snapshot(
    root: Path | str,
    *,
    input_files: dict[str, str] | None = None,
    command: str = "",
    git_commit: str | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the Phase 2 frozen snapshot record from the manifest and real files."""
    project_root = Path(root)
    manifest_path = project_root / "data" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("data/manifest.json is required for the Phase 2 snapshot")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths_payload = yaml.safe_load(
        (project_root / "config" / "paths.yaml").read_text(encoding="utf-8")
    )
    files_config = paths_payload.get("files", {}) if isinstance(paths_payload, dict) else {}
    selected = dict(input_files) if input_files is not None else {}
    if input_files is None:
        for name in DEFAULT_PHASE2_INPUTS:
            relative = files_config.get(name)
            if relative is None:
                raise ValueError(f"paths.yaml missing required file key {name!r}")
            selected[name] = str(relative)

    files: dict[str, dict[str, Any]] = {}
    for name, relative in selected.items():
        entry = _entry(project_root, relative)
        manifest_entry = manifest.get("files", {}).get(name)
        if manifest_entry is not None and manifest_entry.get("exists"):
            for field in ("path", "rows", "columns", "sha256"):
                if field in manifest_entry and manifest_entry[field] != entry[field]:
                    raise ValueError(
                        f"manifest drift for {name}.{field}: "
                        f"{manifest_entry[field]!r} != {entry[field]!r}"
                    )
        files[name] = entry

    parameters = _entry(project_root, "config/parameters.yaml")
    paths_entry = _entry(project_root, "config/paths.yaml")
    schema_entry = _entry(project_root, "reports/phase1_feature_schema.json")
    files["parameters"] = parameters
    files["paths"] = paths_entry
    files["feature_schema"] = schema_entry

    parameters_payload = yaml.safe_load(
        (project_root / "config" / "parameters.yaml").read_text(encoding="utf-8")
    )
    schema_payload = json.loads(
        (project_root / "reports" / "phase1_feature_schema.json").read_text(encoding="utf-8")
    )
    timestamp = generated_at or datetime.now(UTC).isoformat(timespec="seconds")
    commit = git_commit if git_commit is not None else _git_commit(project_root)
    return {
        "snapshot_version": SNAPSHOT_VERSION,
        "phase": 2,
        "protocol_version": str(parameters_payload.get("protocol_version", "")),
        "generated_at": timestamp,
        "git_commit": commit,
        "command": command,
        "manifest": {"path": "data/manifest.json", "sha256": sha256(manifest_path)},
        "manifest_sha256": sha256(manifest_path),
        "files": files,
        "config": {
            "parameters": {
                "path": parameters["path"],
                "sha256": parameters["sha256"],
            },
            "paths": {"path": paths_entry["path"], "sha256": paths_entry["sha256"]},
        },
        "feature_schema": {
            "path": schema_entry["path"],
            "schema_version": str(schema_payload.get("schema_version", "")),
            "sha256": schema_entry["sha256"],
        },
        "environment": {
            "python": sys.version.split()[0],
            "packages": _package_versions(),
        },
    }


def write_phase2_snapshot(snapshot: dict[str, Any], path: Path | str) -> Path:
    """Write a Phase 2 snapshot record as strict JSON."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(snapshot, indent=2, allow_nan=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return output
