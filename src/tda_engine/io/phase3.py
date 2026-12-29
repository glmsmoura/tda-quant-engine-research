"""Phase 3 frozen-input verification, artifact writers, manifest and report."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tda_engine.evaluation.phase3 import (
    ANALYSIS_PLAN_VERSION,
    validate_design,
)
from tda_engine.io.manifest import check_manifest, sha256
from tda_engine.io.phase2 import verify_phase2_snapshot

DEFAULT_PHASE3_OUTPUT_SUBDIR = "data/processed/phase3"
PHASE3_MANIFEST_VERSION = "1.0.1"

PHASE3_OUTPUT_FILENAMES: dict[str, str] = {
    "primary_predictions": "primary_predictions.csv",
    "fold_metrics": "fold_metrics.csv",
    "fold_deltas": "fold_deltas.csv",
    "primary_metrics": "primary_metrics.json",
    "controls": "controls.json",
    "episode_diagnostics": "episode_diagnostics.csv",
    "episode_feature_timing": "episode_feature_timing.csv",
    "episode_alarm_thresholds": "episode_alarm_thresholds.csv",
    "sensitivities": "sensitivities.json",
}

_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "ripser", "persim")


@dataclass(frozen=True)
class Phase3Inputs:
    """Frozen Phase 2 market features, labels, fold parameters and episodes."""

    features: pd.DataFrame
    labels: pd.Series
    fold_params: pd.DataFrame
    episodes: pd.DataFrame
    gspc_prices: pd.Series
    labels_frame: pd.DataFrame


@dataclass(frozen=True)
class Phase3RunPaths:
    """Resolved destinations for Phase 3 artifacts, report and manifest."""

    output_subdir: str
    artifact_dir: Path
    report_path: Path
    manifest_path: Path


def _resolve_destination_inside_root(root: Path, destination: str | Path) -> Path:
    """Resolve a directory destination inside root, rejecting escapes and root collapse."""
    project_root = Path(root).resolve()
    raw = str(destination).strip()
    if not raw:
        raise ValueError("Phase 3 destination must not be empty")
    candidate = Path(raw)
    resolved = (
        candidate.resolve() if candidate.is_absolute() else (project_root / candidate).resolve()
    )
    try:
        relative = resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"Phase 3 destination must stay inside project root: {raw}") from exc
    if relative == Path("."):
        raise ValueError("Phase 3 explicit destination must not resolve to the project root")
    return relative


def _ensure_path_inside_root(root: Path, path: Path | str, label: str) -> Path:
    """Resolve an artifact path and reject destinations outside the project root."""
    project_root = Path(root).resolve()
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"Phase 3 {label} must be inside project root: {path}") from exc
    return resolved


def resolve_phase3_run_paths(
    root: Path | str,
    output_dir: str | Path | None = None,
) -> Phase3RunPaths:
    """Resolve default historical or segregated explicit Phase 3 run destinations."""
    project_root = Path(root).resolve()
    if output_dir is None:
        return Phase3RunPaths(
            output_subdir=DEFAULT_PHASE3_OUTPUT_SUBDIR,
            artifact_dir=project_root / DEFAULT_PHASE3_OUTPUT_SUBDIR,
            report_path=project_root / "reports" / "phase3_report.md",
            manifest_path=project_root / "reports" / "phase3_run_manifest.json",
        )
    run_relative = _resolve_destination_inside_root(project_root, output_dir)
    run_dir = run_relative.as_posix()
    output_subdir = f"{run_dir}/{DEFAULT_PHASE3_OUTPUT_SUBDIR}"
    return Phase3RunPaths(
        output_subdir=output_subdir,
        artifact_dir=project_root / output_subdir,
        report_path=project_root / run_relative / "reports" / "phase3_report.md",
        manifest_path=project_root / run_relative / "reports" / "phase3_run_manifest.json",
    )


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def load_phase3_inputs(root: Path | str) -> Phase3Inputs:
    """Load the frozen Phase 2 evaluation inputs aligned by date."""
    project_root = Path(root)
    features_path = _require_file(
        project_root / "data" / "processed" / "phase2" / "market_features.parquet",
        "Phase 2 market features",
    )
    labels_path = _require_file(
        project_root / "data" / "processed" / "labels.parquet",
        "frozen labels",
    )
    fold_params_path = _require_file(
        project_root / "reports" / "phase2_fold_parameters.csv",
        "Phase 2 fold parameters",
    )
    episodes_path = _require_file(
        project_root / "reports" / "phase2_episodes.csv",
        "Phase 2 episodes",
    )
    market_path = _require_file(
        project_root / "data" / "external" / "market_data.parquet",
        "frozen market data",
    )

    features = pd.read_parquet(features_path)
    if "date" not in features.columns:
        raise ValueError("market_features missing date column")
    features["date"] = pd.to_datetime(features["date"])
    features = features.set_index("date")
    features.index = pd.DatetimeIndex(features.index, name="date")

    labels_frame = pd.read_parquet(labels_path)
    if "date" not in labels_frame.columns or "label" not in labels_frame.columns:
        raise ValueError("labels parquet missing date or label column")
    labels_frame["date"] = pd.to_datetime(labels_frame["date"])
    labels_frame = labels_frame.set_index("date")
    labels_frame.index = pd.DatetimeIndex(labels_frame.index, name="date")
    labels = labels_frame["label"].astype("float64").rename("label")

    fold_params = pd.read_csv(fold_params_path)
    for column in ("train_start", "train_end", "test_start", "test_end"):
        if column in fold_params.columns:
            fold_params[column] = pd.to_datetime(fold_params[column])
    if "fold" in fold_params.columns:
        fold_params["fold"] = fold_params["fold"].astype(int)

    episodes = pd.read_csv(episodes_path)
    for column in ("peak_date", "trough_date", "recovery_date"):
        if column in episodes.columns:
            episodes[column] = pd.to_datetime(episodes[column], errors="coerce")
    if "episode_id" in episodes.columns:
        episodes["episode_id"] = episodes["episode_id"].astype(int)

    market = pd.read_parquet(market_path)
    if not {"symbol", "date", "adj_close"}.issubset(market.columns):
        raise ValueError("market_data missing symbol/date/adj_close columns")
    gspc = market.loc[market["symbol"] == "^GSPC", ["date", "adj_close"]].copy()
    if gspc.empty:
        raise ValueError("market_data missing ^GSPC rows")
    gspc["date"] = pd.to_datetime(gspc["date"])
    gspc = gspc.sort_values("date")
    if gspc["date"].duplicated().any():
        raise ValueError("market_data has duplicate ^GSPC dates")
    gspc_prices = pd.Series(
        gspc["adj_close"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(gspc["date"], name="date"),
        name="^GSPC",
    )
    return Phase3Inputs(
        features=features,
        labels=labels,
        fold_params=fold_params,
        episodes=episodes,
        gspc_prices=gspc_prices,
        labels_frame=labels_frame,
    )


def sanitize_json(payload: Any) -> Any:
    """Recursively convert payloads to strict-JSON-compatible native values."""
    if payload is None:
        return None
    if isinstance(payload, (bool, np.bool_)):
        return bool(payload)
    if isinstance(payload, pd.Timestamp):
        return payload.isoformat()
    if payload is pd.NaT:
        return None
    if isinstance(payload, (int, np.integer)):
        return int(payload)
    if isinstance(payload, (float, np.floating)):
        value = float(payload)
        return value if math.isfinite(value) else None
    if isinstance(payload, str):
        return payload
    if isinstance(payload, Mapping):
        return {str(key): sanitize_json(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple, set, np.ndarray)):
        return [sanitize_json(item) for item in payload]
    if hasattr(payload, "isoformat"):
        return str(payload.isoformat())
    return str(payload)


def strict_json_dumps(payload: Any, *, indent: int = 2) -> str:
    """Serialize via sanitize_json with allow_nan=False."""
    return json.dumps(sanitize_json(payload), indent=indent, allow_nan=False, sort_keys=False)


def write_strict_json(path: Path | str, payload: Any, *, indent: int = 2) -> Path:
    """Write a trailing-newline strict JSON file, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(strict_json_dumps(payload, indent=indent) + "\n", encoding="utf-8")
    return target


def verify_phase2_manifest_outputs(
    root: Path | str,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify every Phase 2 manifest output hash and size against local files."""
    project_root = Path(root)
    outputs = manifest.get("outputs")
    if not isinstance(outputs, Mapping):
        raise ValueError("Phase 2 manifest missing outputs mapping")
    checked: dict[str, Any] = {}
    for name, raw_entry in outputs.items():
        if not isinstance(raw_entry, Mapping) or "path" not in raw_entry:
            raise ValueError(f"Phase 2 manifest output {name!r} is malformed")
        entry = dict(raw_entry)
        target = project_root / str(entry["path"])
        if not target.is_file():
            raise FileNotFoundError(f"Phase 2 output missing for {name}: {entry['path']}")
        expected_hash = entry.get("sha256")
        actual_hash = sha256(target)
        if expected_hash != actual_hash:
            raise ValueError(
                f"Phase 2 output hash drift for {name}: "
                f"manifest {expected_hash!r} != actual {actual_hash!r}"
            )
        if entry.get("size_bytes") is not None:
            actual_size = target.stat().st_size
            if int(entry["size_bytes"]) != actual_size:
                raise ValueError(
                    f"Phase 2 output size drift for {name}: "
                    f"manifest {entry['size_bytes']!r} != actual {actual_size!r}"
                )
        checked[str(name)] = entry
    return checked


def verify_frozen_phase3_inputs(root: Path | str) -> dict[str, Any]:
    """Verify frozen data/snapshot/Phase 2 artifacts, plan version and design."""
    project_root = Path(root).resolve()
    manifest_check = check_manifest(project_root)
    if not manifest_check.ok:
        problems = "; ".join(manifest_check.problems)
        raise ValueError(f"data manifest check failed: {problems}")

    snapshot_path = project_root / "reports" / "phase2_snapshot.json"
    snapshot = verify_phase2_snapshot(project_root, snapshot_path)

    phase2_manifest_path = project_root / "reports" / "phase2_feature_manifest.json"
    _require_file(phase2_manifest_path, "Phase 2 feature manifest")
    phase2_manifest = json.loads(phase2_manifest_path.read_text(encoding="utf-8"))
    checked_outputs = verify_phase2_manifest_outputs(project_root, phase2_manifest)

    snapshot_record = phase2_manifest.get("snapshot")
    if isinstance(snapshot_record, Mapping):
        expected_snapshot_hash = snapshot_record.get("sha256")
        actual_snapshot_hash = sha256(snapshot_path)
        if expected_snapshot_hash != actual_snapshot_hash:
            raise ValueError(
                "Phase 2 feature manifest snapshot hash drift: "
                f"{expected_snapshot_hash!r} != {actual_snapshot_hash!r}"
            )

    plan_path = project_root / "docs" / "ANALYSIS_PLAN.md"
    _require_file(plan_path, "analysis plan")
    plan_text = plan_path.read_text(encoding="utf-8")
    match = re.search(r"^Version:\s*(\S+)", plan_text, flags=re.MULTILINE)
    plan_version = match.group(1) if match else ""
    if plan_version != ANALYSIS_PLAN_VERSION:
        raise ValueError(
            f"ANALYSIS_PLAN.md version {plan_version!r} != frozen {ANALYSIS_PLAN_VERSION!r}"
        )

    input_hashes: dict[str, str] = {
        key: str(entry["sha256"]) for key, entry in checked_outputs.items()
    }
    for name, entry in snapshot.get("files", {}).items():
        if isinstance(entry, Mapping) and entry.get("sha256") is not None:
            input_hashes.setdefault(str(name), str(entry["sha256"]))
    episodes_entry = snapshot.get("episodes")
    if isinstance(episodes_entry, Mapping) and episodes_entry.get("sha256") is not None:
        input_hashes["episodes"] = str(episodes_entry["sha256"])
    input_hashes["analysis_plan"] = sha256(plan_path)
    input_hashes["phase2_snapshot"] = sha256(snapshot_path)
    input_hashes["phase2_feature_manifest"] = sha256(phase2_manifest_path)

    inputs = load_phase3_inputs(project_root)
    design = validate_design(
        inputs.features,
        inputs.labels,
        inputs.fold_params,
        strict=True,
    )
    alignment = {
        "dates": int(len(inputs.features)),
        "masks_identical": bool(design["masks_identical_locked"]),
        "fold_count": int(design["fold_count"]),
        "locked_rows": int(design["locked_rows"]),
        "pre_test_rows": int(design["pre_test_rows"]),
        "valid_label_rows": int(design["valid_label_rows"]),
        "missing_label_rows": int(design["missing_label_rows"]),
        "events": int(design["events"]),
        "zero_event_folds": list(design["zero_event_folds"]),
        "eligible_folds": list(design["eligible_folds"]),
        "min_gap_sessions": int(design["min_gap_sessions"]),
        "events_by_fold": list(design["events_by_fold"]),
    }
    return {
        "manifest_check_ok": True,
        "snapshot_verified": True,
        "analysis_plan_version": plan_version,
        "input_hashes": input_hashes,
        "alignment": alignment,
        "frozen_manifest_outputs": sorted(checked_outputs),
    }


def _write_frame(path: Path, frame: pd.DataFrame) -> None:
    export = frame.copy()
    if isinstance(export.index, pd.DatetimeIndex):
        export = export.reset_index()
    elif export.index.name is not None:
        export = export.reset_index()
    for column in export.columns:
        if pd.api.types.is_datetime64_any_dtype(export[column]):
            export[column] = export[column].dt.strftime("%Y-%m-%d")
    export.to_csv(path, index=False)


def write_phase3_outputs(
    root: Path | str,
    *,
    primary_predictions: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    fold_deltas: pd.DataFrame,
    primary_metrics: Mapping[str, Any],
    controls: Mapping[str, Any],
    episode_diagnostics: pd.DataFrame,
    episode_feature_timing: pd.DataFrame,
    episode_alarm_thresholds: pd.DataFrame,
    sensitivities: Mapping[str, Any],
    output_subdir: str = DEFAULT_PHASE3_OUTPUT_SUBDIR,
) -> dict[str, Path]:
    """Write the fixed Phase 3 processed artifact set and return its paths."""
    project_root = Path(root).resolve()
    relative_output = _resolve_destination_inside_root(project_root, output_subdir)
    output_dir = (project_root / relative_output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {
        "primary_predictions": primary_predictions,
        "fold_metrics": fold_metrics,
        "fold_deltas": fold_deltas,
        "episode_diagnostics": episode_diagnostics,
        "episode_feature_timing": episode_feature_timing,
        "episode_alarm_thresholds": episode_alarm_thresholds,
    }
    payloads: dict[str, Mapping[str, Any]] = {
        "primary_metrics": primary_metrics,
        "controls": controls,
        "sensitivities": sensitivities,
    }
    paths: dict[str, Path] = {}
    for key, filename in PHASE3_OUTPUT_FILENAMES.items():
        target = (output_dir / filename).resolve()
        if key in frames:
            _write_frame(target, frames[key])
        else:
            write_strict_json(target, payloads[key])
        paths[key] = target
    return paths


def _file_shape(path: Path) -> tuple[int, int | None]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader)
            except StopIteration:
                return 0, 0
            rows = sum(1 for row in reader if row and any(cell.strip() for cell in row))
        return rows, len(header)
    lines = path.read_text(encoding="utf-8").splitlines()
    return len(lines), None


def _artifact_entry(root: Path, path: Path) -> dict[str, Any]:
    resolved = _ensure_path_inside_root(root, path, "artifact")
    rows, columns = _file_shape(resolved)
    relative = resolved.relative_to(Path(root).resolve()).as_posix()
    return {
        "path": relative,
        "rows": int(rows),
        "columns": None if columns is None else int(columns),
        "size_bytes": int(resolved.stat().st_size),
        "sha256": sha256(resolved),
    }


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def get_git_head(root: Path | str) -> str:
    """Return the repository HEAD without modifying Git state."""
    try:
        result = subprocess.run(
            ["git", "-C", str(Path(root).resolve()), "rev-parse", "--verify", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"
    head = result.stdout.strip()
    return head if result.returncode == 0 and head else "unknown"


def get_git_status(root: Path | str) -> bool:
    """Return whether the Git worktree has staged, unstaged or untracked changes."""
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(Path(root).resolve()),
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False
    return bool(result.returncode == 0 and result.stdout.strip())


def get_git_status_ignoring_untracked(
    root: Path | str,
    allowed_untracked: tuple[str | Path, ...] | list[str | Path],
) -> bool:
    """Return dirty status while ignoring the specified untracked run outputs.

    Tracked changes (staged or unstaged), deletions and any untracked file not
    explicitly listed remain dirty. Outside a Git repository the helper returns
    False to preserve the historical ``get_git_status`` behaviour.
    """
    project_root = Path(root).resolve()
    allowed = set()
    for item in allowed_untracked:
        candidate = Path(item)
        resolved = (
            candidate.resolve() if candidate.is_absolute() else (project_root / candidate).resolve()
        )
        allowed.add(resolved)
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(project_root),
                "status",
                "--porcelain",
                "-z",
                "--untracked-files=all",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False
    if result.returncode != 0:
        return False
    for record in result.stdout.split("\0"):
        if not record:
            continue
        status = record[:2]
        if status == "??":
            relative = record[3:]
            if (project_root / relative).resolve() in allowed:
                continue
        return True
    return False


def _verify_sources_tracked_at_head(
    root: Path,
    source_paths: tuple[str | Path, ...] | list[str | Path],
) -> None:
    """Ensure each provenance source is tracked and unchanged relative to HEAD."""
    project_root = Path(root).resolve()
    for raw_path in source_paths:
        candidate = Path(raw_path)
        target = candidate if candidate.is_absolute() else project_root / candidate
        relative = target.resolve().relative_to(project_root).as_posix()
        tracked = subprocess.run(
            [
                "git",
                "-C",
                str(project_root),
                "ls-files",
                "--error-unmatch",
                "--",
                relative,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if tracked.returncode != 0:
            raise ValueError(
                "Phase 3 source provenance requires tracked sources; repository is dirty: "
                f"{relative}"
            )
        diff = subprocess.run(
            [
                "git",
                "-C",
                str(project_root),
                "diff",
                "--quiet",
                "HEAD",
                "--",
                relative,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if diff.returncode != 0:
            raise ValueError(
                "Phase 3 source provenance requires sources unchanged at HEAD; "
                f"repository is dirty: {relative}"
            )


def _current_git_commit(root: Path) -> str:
    """Backward-compatible private alias for the read-only HEAD helper."""
    return get_git_head(root)


def _source_hashes(
    root: Path,
    source_paths: tuple[str | Path, ...] | list[str | Path],
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for raw_path in source_paths:
        candidate = Path(raw_path)
        target = candidate if candidate.is_absolute() else root / candidate
        resolved = target.resolve()
        try:
            relative = resolved.relative_to(root.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError(f"Phase 3 source path must be under project root: {raw_path}") from exc
        if not resolved.is_file():
            raise FileNotFoundError(f"Phase 3 source file not found: {relative}")
        hashes[relative] = sha256(resolved)
    return hashes


def _decision_status(primary_metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Return the current interpretation of persisted primary decision fields.

    G5 is established only when operational thresholds and their pre-registration
    are both explicitly present. Legacy artifacts containing only ``g5=true``
    cannot retroactively establish the gate.
    """
    gates = primary_metrics.get("decision_gates", {})
    if not isinstance(gates, Mapping):
        gates = {}
    thresholds = gates.get("g5_operational_thresholds")
    g5_established = bool(
        gates.get("g5_operational_thresholds_preregistered") is True
        and isinstance(thresholds, Mapping)
    )
    g5 = bool(gates.get("g5", False)) if g5_established else False
    g5_status = (
        str(gates.get("g5_status", "PASS" if g5 else "FAIL"))
        if g5_established
        else "NOT_ESTABLISHED"
    )
    decision = primary_metrics.get("decision", {})
    if not isinstance(decision, Mapping):
        decision = {}
    return {
        "h1": str(decision.get("decision", "INVALID_RUN")),
        "g5": g5,
        "g5_status": g5_status,
        "all_passed": bool(gates.get("all_passed", False) and g5),
    }


def build_phase3_manifest(
    root: Path | str,
    *,
    output_paths: Mapping[str, Path],
    report_path: Path | str | None,
    verification: Mapping[str, Any],
    runtime: Mapping[str, Any],
    seeds: Mapping[str, Any],
    command: str,
    generated_at: str | None = None,
    git_commit: str | None = None,
    source_paths: tuple[str | Path, ...] | list[str | Path] | None = None,
) -> dict[str, Any]:
    """Build the Phase 3 run manifest with entry hashes, shapes, env and provenance.

    When source paths are supplied, a dirty or non-Git project is rejected so the
    manifest cannot attest to an uncommitted canonical execution. ``git_commit``
    remains accepted for caller compatibility, but the recorded value always comes
    from the repository HEAD (or ``unknown`` outside a Git repository).
    """
    project_root = Path(root).resolve()
    sources = tuple(source_paths or ())
    allowed_untracked: list[Path] = []
    for raw_output in output_paths.values():
        try:
            allowed_untracked.append(
                _ensure_path_inside_root(project_root, Path(raw_output), "output")
            )
        except ValueError:
            pass
    if report_path is not None:
        try:
            allowed_untracked.append(
                _ensure_path_inside_root(project_root, Path(report_path), "report")
            )
        except ValueError:
            pass
    if sources:
        git_dirty = get_git_status_ignoring_untracked(project_root, allowed_untracked)
    else:
        git_dirty = get_git_status(project_root)
    if sources and git_dirty:
        raise ValueError("Phase 3 execution requires a clean Git worktree; repository is dirty")
    commit = get_git_head(project_root)
    if sources and commit == "unknown":
        raise ValueError("Phase 3 source provenance requires a Git repository with a valid HEAD")
    source_hashes = _source_hashes(project_root, sources)
    if sources:
        _verify_sources_tracked_at_head(project_root, sources)
    outputs: dict[str, Any] = {}
    for key, path in output_paths.items():
        target = Path(path)
        resolved_target = _ensure_path_inside_root(project_root, target, f"output {key!r}")
        if not resolved_target.is_file():
            raise FileNotFoundError(f"Phase 3 output missing for {key}: {target}")
        outputs[str(key)] = _artifact_entry(project_root, resolved_target)
    decision_status: dict[str, Any] = {
        "h1": "INVALID_RUN",
        "g5": False,
        "g5_status": "NOT_ESTABLISHED",
        "all_passed": False,
    }
    primary_metrics_path = output_paths.get("primary_metrics")
    if primary_metrics_path is not None:
        raw_metrics = json.loads(Path(primary_metrics_path).read_text(encoding="utf-8"))
        if isinstance(raw_metrics, Mapping):
            decision_status = _decision_status(raw_metrics)
    timestamp = generated_at or datetime.now(UTC).isoformat(timespec="seconds")
    manifest: dict[str, Any] = {
        "manifest_version": PHASE3_MANIFEST_VERSION,
        "phase": 3,
        "analysis_plan_version": str(
            verification.get("analysis_plan_version", ANALYSIS_PLAN_VERSION)
        ),
        "generated_at": timestamp,
        "git_commit": commit,
        "git_dirty": git_dirty,
        "source_hashes": source_hashes,
        "command": command,
        "verification": dict(verification),
        "environment": {
            "python": sys.version.split()[0],
            "packages": _package_versions(),
        },
        "seeds": dict(seeds),
        "runtime": dict(runtime),
        "outputs": outputs,
        "decision_status": decision_status,
    }
    if report_path is not None:
        report_target = Path(report_path)
        resolved_report = _ensure_path_inside_root(project_root, report_target, "report")
        if not resolved_report.is_file():
            raise FileNotFoundError(f"Phase 3 report not found: {report_target}")
        entry = _artifact_entry(project_root, resolved_report)
        manifest["report"] = entry
    return manifest


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    try:
        number = float(value)
    except TypeError, ValueError:
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _gate_line(name: str, description: str, passed: Any, value: str = "") -> str:
    status = "PASS" if bool(passed) else "FAIL"
    suffix = f" ({value})" if value else ""
    return f"| {name} | {description} | {status}{suffix} |"


def _frame_to_markdown(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                cells.append("n/a")
            elif isinstance(value, bool):
                cells.append("yes" if value else "no")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_phase3_report(
    manifest: Mapping[str, Any],
    *,
    primary_metrics: Mapping[str, Any],
    controls: Mapping[str, Any],
    sensitivities: Mapping[str, Any],
    episode_diagnostics: pd.DataFrame,
    episode_summary: Mapping[str, Any],
) -> str:
    """Render the Phase 3 Markdown report with explicit H1/H0 decision and sections."""
    summary = primary_metrics.get("summary", {}) or {}
    design = primary_metrics.get("design", {}) or {}
    counts = primary_metrics.get("counts", {}) or {}
    gates = primary_metrics.get("decision_gates", {}) or {}
    decision = primary_metrics.get("decision", {}) or {}
    metrics_b = primary_metrics.get("metrics_baseline", {}) or {}
    metrics_bt = primary_metrics.get("metrics_augmented", {}) or {}
    fold_signs = primary_metrics.get("fold_signs", {}) or {}
    persistence = primary_metrics.get("persistence", {}) or {}
    leakage = primary_metrics.get("leakage_checks", {}) or {}
    command = str(manifest.get("command", "python scripts/run_phase3_evaluation.py"))
    decision_label = str(decision.get("decision", "INVALID_RUN"))
    reasons = decision.get("reasons", []) or []

    verification = manifest.get("verification", {}) or {}
    input_hashes = verification.get("input_hashes", {}) or {}
    outputs = manifest.get("outputs", {}) or {}

    lines: list[str] = []
    lines.append("# Phase 3 Walk-Forward Evaluation Report")
    lines.append("")
    lines.append("## Executive decision")
    lines.append("")
    lines.append(
        f"**H1 decision: `{decision_label}`.** "
        + (
            "H1 is supported by the pre-registered conjunctive §9 rule."
            if decision_label == "SUPPORTED"
            else "H1 is not supported under the pre-registered conjunctive §9 rule."
        )
    )
    lines.append("")
    lines.append(
        "The primary thesis H1 is that adding the frozen primary TDA features "
        "(`h1_landscape_l2_norm_z`, `h1_wasserstein2_prev_z`) to the baseline `B` "
        "improves out-of-sample crash early-warning under the frozen purged walk-forward protocol."
    )
    lines.append("")
    if reasons:
        lines.append("Decision reasons:")
        lines.append("")
        for reason in reasons:
            lines.append(f"- {reason}")
        lines.append("")

    lines.append("## Snapshot and frozen inputs")
    lines.append("")
    lines.append(f"- Analysis plan version: `{verification.get('analysis_plan_version', '1.0.2')}`")
    lines.append(f"- Manifest check OK: `{verification.get('manifest_check_ok')}`")
    lines.append(f"- Snapshot verified: `{verification.get('snapshot_verified')}`")
    lines.append(f"- Generated at: `{manifest.get('generated_at', 'n/a')}`")
    lines.append(f"- Git commit at run: `{manifest.get('git_commit', 'n/a')}`")
    if input_hashes:
        lines.append("")
        lines.append("| Frozen input | SHA-256 |")
        lines.append("|---|---|")
        for name, digest in input_hashes.items():
            lines.append(f"| `{name}` | `{digest}` |")
    if outputs:
        lines.append("")
        lines.append("| Artifact | Path | SHA-256 | Rows |")
        lines.append("|---|---|---|---|")
        for key, entry in outputs.items():
            lines.append(
                f"| `{key}` | `{entry.get('path')}` | `{entry.get('sha256')}` | "
                f"{entry.get('rows')} |"
            )
    lines.append("")

    lines.append("## Design and counts")
    lines.append("")
    lines.append(
        f"- Primary model: `{design.get('primary_model', 'logistic')}`; "
        f"secondary model: `{design.get('secondary_model', 'tree')}`."
    )
    lines.append(f"- Baseline columns `B`: `{', '.join(design.get('baseline_columns', []))}`.")
    lines.append(f"- Primary TDA columns: `{', '.join(design.get('primary_tda_features', []))}`.")
    walk = design.get("walk_forward", {}) or {}
    lines.append(
        f"- Walk-forward: train_years={walk.get('train_years', 5)}, "
        f"test_months={walk.get('test_months', 6)}, embargo_days={walk.get('embargo_days', 20)}, "
        f"horizon_days={walk.get('horizon_days', 20)}, expanding={walk.get('expanding', True)}, "
        f"min_train_days={walk.get('min_train_days', 252)}."
    )
    boot = design.get("bootstrap", {}) or {}
    lines.append(
        f"- Paired moving-block bootstrap: block_length={boot.get('block_length', 60)}, "
        f"n_replicates={boot.get('n_replicates', 5000)}, seed={boot.get('seed', 20261219)}, "
        f"alpha={boot.get('alpha', 0.05)}."
    )
    lines.append("")
    lines.append(
        f"- Dates: {counts.get('dates', 'n/a')}; folds: {counts.get('fold_count', 'n/a')}; "
        f"locked test rows: {counts.get('locked_rows', 'n/a')}; "
        f"pre-first-test rows excluded: {counts.get('pre_test_rows', 'n/a')}."
    )
    lines.append(
        f"- Locked rows with valid labels: {counts.get('valid_label_rows', 'n/a')}; "
        f"missing labels: {counts.get('missing_label_rows', 'n/a')}; "
        f"events: {counts.get('events', 'n/a')}; event rate: {_fmt(counts.get('event_rate'))}."
    )
    lines.append(
        f"- Zero-event/single-class folds: {counts.get('zero_event_folds', [])}; "
        f"eligible folds: {counts.get('eligible_folds', [])}."
    )
    lines.append("")

    lines.append("## Primary result and §9 decision gates")
    lines.append("")
    lines.append(
        f"- PR-AUC `B`: {_fmt(summary.get('pr_auc_baseline'))}; "
        f"PR-AUC `B + T_primary`: {_fmt(summary.get('pr_auc_augmented'))}; "
        f"Delta_PR_AUC: {_fmt(summary.get('delta_pr_auc'))}; "
        f"relative improvement: {_fmt(summary.get('relative_improvement'))}."
    )
    lines.append(
        "- Paired bootstrap 95% CI for Delta_PR_AUC: "
        f"[{_fmt(summary.get('bootstrap_pr_ci_low'))}, "
        f"{_fmt(summary.get('bootstrap_pr_ci_high'))}], "
        f"valid replicates: {summary.get('bootstrap_pr_n_valid', 'n/a')}/"
        f"{summary.get('bootstrap_pr_n_replicates', 'n/a')}."
    )
    required_positive = fold_signs.get(
        "required_positive_folds", gates.get("required_positive_folds", "n/a")
    )
    lines.append(
        f"- Positive/eligible folds: {fold_signs.get('positive_folds', 'n/a')}/"
        f"{fold_signs.get('eligible_folds', 'n/a')}; required positive folds: "
        f"{required_positive}; negative: {fold_signs.get('negative_folds', 'n/a')}; "
        f"tied or missing: {fold_signs.get('tied_or_missing_folds', 'n/a')}."
    )
    lines.append("")
    lines.append("| Gate | Criterion | Outcome |")
    lines.append("|---|---|---|")
    relative_value = gates.get("relative_improvement", summary.get("relative_improvement"))
    lines.append(
        _gate_line(
            "G1",
            "Delta_PR_AUC >= 0.01 and relative improvement >= 10%",
            gates.get("g1"),
            f"delta={_fmt(summary.get('delta_pr_auc'))}, relative={_fmt(relative_value)}",
        )
    )
    bootstrap_n_valid = gates.get("bootstrap_n_valid", summary.get("bootstrap_pr_n_valid"))
    lines.append(
        _gate_line(
            "G2",
            "95% paired bootstrap CI lower bound > 0",
            gates.get("g2"),
            f"ci_low={_fmt(summary.get('bootstrap_pr_ci_low'))}, n_valid={bootstrap_n_valid}",
        )
    )
    positive_folds = fold_signs.get("positive_folds", "n/a")
    eligible_folds = fold_signs.get("eligible_folds", "n/a")
    lines.append(
        _gate_line(
            "G3",
            "Delta_PR_AUC > 0 in at least 2/3 of eligible folds",
            gates.get("g3"),
            f"positive={positive_folds}/{eligible_folds}",
        )
    )
    b_vol = persistence.get("B_vol", {}) or {}
    tree = persistence.get("tree", {}) or {}
    lines.append(
        _gate_line(
            "G4",
            "Gain persists against B_vol and the secondary tree model",
            gates.get("g4"),
            f"B_vol delta={_fmt(b_vol.get('delta_pr_auc'))}, "
            f"tree delta={_fmt(tree.get('delta_pr_auc'))}",
        )
    )
    decision_status = _decision_status(primary_metrics)
    g5_status = str(decision_status["g5_status"])
    g5 = bool(decision_status["g5"])
    lines.append(
        f"| G5 | No leakage evidence under pre-registered operational criteria | "
        f"{g5_status} (g5={str(g5).lower()}; "
        f"descriptive controls all_passed={leakage.get('all_passed')}) |"
    )
    lines.append(
        f"| All | Conjunctive §9 rule | {'PASS' if decision_status['all_passed'] else 'FAIL'} |"
    )
    lines.append(
        "- G5 operational thresholds: "
        + (
            f"`{gates['g5_operational_thresholds']}`."
            if decision_status["g5_status"] != "NOT_ESTABLISHED"
            else (
                "operational criteria were not pre-registered; G5 is `NOT_ESTABLISHED` "
                "and `g5=false`. The negative-control results remain descriptive and "
                "do not establish this gate."
            )
        )
    )
    g5_adjudication_note = (
        "legacy `g5=true` values without pre-registration are not accepted."
        if g5_status == "NOT_ESTABLISHED"
        else "the pre-registered operational criteria were applied."
    )
    lines.append(
        f"- Current G5 adjudication: `G5_STATUS={g5_status}`, `g5={str(g5).lower()}`; "
        f"{g5_adjudication_note}"
    )
    lines.append("")

    lines.append("## Secondary metrics (pooled out-of-sample)")
    lines.append("")
    metric_keys = [
        "average_precision",
        "roc_auc",
        "brier_score",
        "log_loss",
        "calibration_intercept",
        "calibration_slope",
        "lift_top_decile",
        "lift_top_5pct",
        "recall_at_fpr_10pct",
        "precision_at_0_5",
        "recall_at_0_5",
        "fpr_at_0_5",
        "accuracy_at_0_5",
        "tp",
        "fp",
        "tn",
        "fn",
    ]
    lines.append("| Metric | B | B + T_primary |")
    lines.append("|---|---|---|")
    for key in metric_keys:
        lines.append(f"| `{key}` | {_fmt(metrics_b.get(key))} | {_fmt(metrics_bt.get(key))} |")
    lines.append(
        f"- ROC-AUC delta: {_fmt(summary.get('delta_roc_auc'))}; "
        "paired bootstrap 95% CI: "
        f"[{_fmt(summary.get('bootstrap_roc_ci_low'))}, "
        f"{_fmt(summary.get('bootstrap_roc_ci_high'))}]."
    )
    lines.append("")
    if persistence:
        lines.append("### Persistence checks")
        lines.append("")
        for key in ("B_vol", "tree"):
            item = persistence.get(key)
            if not isinstance(item, Mapping):
                continue
            lines.append(
                f"- `{key}`: PR-AUC B={_fmt(item.get('pr_auc_baseline'))}, "
                f"B+T={_fmt(item.get('pr_auc_augmented'))}, "
                f"delta={_fmt(item.get('delta_pr_auc'))}, "
                f"relative={_fmt(item.get('relative_improvement'))}, "
                f"ROC delta={_fmt(item.get('delta_roc_auc'))}."
            )
        lines.append("")

    lines.append("## Negative controls and leakage checks")
    lines.append("")
    shuffled = controls.get("shuffled_kfold", {}) or {}
    shuffled_b = shuffled.get("shuffled_baseline", {}) or {}
    shuffled_bt = shuffled.get("shuffled_augmented", {}) or {}
    purged_bt = shuffled.get("purged_augmented", {}) or {}
    lines.append(f"### Shuffled k-fold: pass={_fmt(shuffled.get('pass'))}")
    lines.append(
        f"- n_splits={shuffled.get('n_splits', 5)}, seed={shuffled.get('seed', 0)}, "
        f"same_rows={_fmt(shuffled.get('same_rows'))}; "
        f"shuffled B AP/ROC={_fmt(shuffled_b.get('average_precision'))}/"
        f"{_fmt(shuffled_b.get('roc_auc'))}; "
        f"shuffled B+T AP/ROC={_fmt(shuffled_bt.get('average_precision'))}/"
        f"{_fmt(shuffled_bt.get('roc_auc'))}; "
        f"purged B+T AP/ROC={_fmt(purged_bt.get('average_precision'))}/"
        f"{_fmt(purged_bt.get('roc_auc'))}."
    )
    lines.append("")
    permutation = controls.get("label_permutation", {}) or {}
    perm_summary = permutation.get("summary", {}) or {}
    lines.append(f"### Block label permutation: pass={_fmt(perm_summary.get('pass'))}")
    lines.append(
        f"- seeds={permutation.get('seeds', [])}, block_length="
        f"{permutation.get('block_length', 60)}, train_only="
        f"{permutation.get('train_only')}, per_fold_seed="
        f"{permutation.get('per_fold_seed')}; "
        f"runs={perm_summary.get('n_runs', len(permutation.get('runs', [])))}; "
        f"mean Delta_PR_AUC={_fmt(perm_summary.get('mean_delta_pr_auc'))}, "
        f"mean |Delta_PR_AUC|={_fmt(perm_summary.get('mean_abs_delta_pr_auc'))}, "
        f"mean PR-AUC B/T={_fmt(perm_summary.get('mean_pr_auc_baseline'))}/"
        f"{_fmt(perm_summary.get('mean_pr_auc_augmented'))}, "
        f"mean ROC-AUC B/T={_fmt(perm_summary.get('mean_roc_auc_baseline'))}/"
        f"{_fmt(perm_summary.get('mean_roc_auc_augmented'))}."
    )
    lines.append("")
    surrogates = controls.get("surrogates", {}) or {}
    surr_summary = surrogates.get("summary", {}) or {}
    lines.append(f"### Surrogate controls: pass={_fmt(surr_summary.get('pass'))}")
    lines.append(
        f"- methods={surrogates.get('methods', [])}, block_length="
        f"{surrogates.get('block_length', 60)}, scope={surrogates.get('scope')}; "
        f"runs={surr_summary.get('n_runs', len(surrogates.get('runs', [])))}; "
        f"global mean Delta_PR_AUC={_fmt(surr_summary.get('global_mean_delta_pr_auc'))}, "
        f"max method mean Delta_PR_AUC={_fmt(surr_summary.get('max_method_mean_delta_pr_auc'))}."
    )
    per_method = surr_summary.get("per_method", {}) or {}
    if per_method:
        lines.append("")
        lines.append("| Surrogate method | Runs | Mean Delta_PR_AUC |")
        lines.append("|---|---|---|")
        for method, item in per_method.items():
            lines.append(
                f"| `{method}` | {item.get('n_runs', 'n/a')} | "
                f"{_fmt(item.get('mean_delta_pr_auc'))} |"
            )
    lines.append("")
    causality = controls.get("causality_suite", {}) or {}
    parity = controls.get("real_tda_parity", {}) or {}
    lines.append(
        f"- Causality test suite: passed={_fmt(causality.get('passed'))} "
        f"(returncode={causality.get('returncode')}); "
        f"real TDA parity: passed={_fmt(parity.get('passed'))} "
        f"(max_abs_diff={_fmt(parity.get('max_abs_diff'))})."
    )
    lines.append("")
    lines.append("Leakage checks summary:")
    lines.append("")
    for key, value in leakage.items():
        lines.append(f"- `{key}`: {_fmt(value)}")
    lines.append("")

    lines.append("## Episode diagnostics")
    lines.append("")
    lines.append(
        f"- Episodes analyzed: {episode_summary.get('episode_count', len(episode_diagnostics))}."
    )
    detected_counts = episode_summary.get("detected_counts", {}) or {}
    missed_episodes = episode_summary.get("missed_episodes", {}) or {}
    if detected_counts:
        lines.append(f"- Detected counts by rule: `{detected_counts}`.")
    if missed_episodes:
        lines.append(f"- Missed episode ids by rule: `{missed_episodes}`.")
    if isinstance(episode_diagnostics, pd.DataFrame) and not episode_diagnostics.empty:
        lines.append("")
        lines.append(_frame_to_markdown(episode_diagnostics))
    lines.append("")

    lines.append("## Sensitivities (exploratory only)")
    lines.append("")
    scope = sensitivities.get("scope", "exploratory_only_not_used_for_primary_decision")
    lines.append(f"- Scope: `{scope}`.")
    label_variants = sensitivities.get("label_variants", []) or []
    if label_variants:
        lines.append("")
        lines.append(
            "| Label variant | Horizon | Threshold | Rows | Events | "
            "Delta PR-AUC | Positive/eligible |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for item in label_variants:
            lines.append(
                f"| `{item.get('name')}` | {item.get('horizon')} | {item.get('threshold')} | "
                f"{item.get('rows')} | {item.get('events')} | {_fmt(item.get('delta_pr_auc'))} | "
                f"{item.get('positive_folds')}/{item.get('eligible_folds')} |"
            )
    raw_tda = sensitivities.get("raw_tda")
    if isinstance(raw_tda, Mapping):
        lines.append("")
        lines.append(
            f"- Raw versus causally normalized TDA: rows={raw_tda.get('rows')}, "
            f"Delta_PR_AUC={_fmt(raw_tda.get('delta_pr_auc'))}, "
            f"B/T PR-AUC={_fmt(raw_tda.get('pr_auc_baseline'))}/"
            f"{_fmt(raw_tda.get('pr_auc_augmented'))}."
        )
    wf_variants = sensitivities.get("walk_forward_variants", []) or []
    if wf_variants:
        lines.append("")
        lines.append(
            "| Walk-forward variant | Expanding | Embargo | Folds | "
            "Delta PR-AUC | Positive/eligible |"
        )
        lines.append("|---|---|---|---|---|---|")
        for item in wf_variants:
            lines.append(
                f"| `{item.get('name')}` | {_fmt(item.get('expanding'))} | "
                f"{item.get('embargo_days')} | {item.get('folds')} | "
                f"{_fmt(item.get('delta_pr_auc'))} | "
                f"{item.get('positive_folds')}/{item.get('eligible_folds')} |"
            )
    omitted = sensitivities.get("omitted", []) or []
    if omitted:
        lines.append("")
        lines.append("Omitted sensitivities:")
        lines.append("")
        for item in omitted:
            lines.append(f"- `{item.get('name')}`: {item.get('reason')}")
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- Survivorship: the equity panel consists of current index constituents and "
        "survivorship bias cannot be excluded from the frozen data snapshot."
    )
    lines.append(
        "- Limited number of episodes: the episode table contains few independent "
        "crash episodes, so episode-level diagnostics have low statistical power."
    )
    lines.append(
        "- Exogenous shocks: some drawdown episodes are driven by exogenous shocks "
        "whose onset may not be visible in market-derived features or TDA topology."
    )
    lines.append(
        "- Normalization discontinuities: expanding rolling normalization windows can "
        "introduce discontinuities or warm-up effects across folds."
    )
    lines.append(
        "- Surrogate scope: the surrogate controls replace only the TDA block from "
        "surrogate index returns while keeping real baseline features and labels; they "
        "are a TDA-on-surrogate control rather than a full correlation-matrix simulation."
    )
    lines.append(
        "- Few zero-event folds: 15 of 38 locked folds have zero events, leaving 23 "
        "eligible folds for fold-sign criteria and widening uncertainty."
    )
    lines.append("")

    lines.append("## Reproduction")
    lines.append("")
    lines.append(f"- Primary command: `{command}`")
    lines.append(
        "- Verify frozen inputs only: `python scripts/run_phase3_evaluation.py --verify-only`"
    )
    lines.append("- Data manifest check: `.venv/bin/python scripts/make_data_manifest.py --check`")
    lines.append("- Quality gate: `bash scripts/check.sh`")
    lines.append(
        "- Fixed seeds: bootstrap=20261219; permutation seeds=20262219..20262238 "
        "with per-fold seed+fold_id; surrogate seeds per method grid fixed pre-run."
    )
    lines.append("")
    lines.append(f"**Final decision for H1: `{decision_label}`.**")
    lines.append("")
    return "\n".join(lines)
