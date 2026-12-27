"""Phase 2 frozen feature artifacts: build, audit, manifest and verification."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tda_engine.data.splits import Fold
from tda_engine.features.baseline import BASELINE_FEATURE_COLUMNS
from tda_engine.features.earnings import (
    EARNINGS_EXPLORATORY_COLUMNS,
    EarningsFeatureBuild,
    build_earnings_features,
)
from tda_engine.features.market import (
    MARKET_METADATA_COLUMNS,
    PRIMARY_TDA_COLUMNS,
    MarketFeatureBuild,
    audit_market_feature_masks,
    build_market_features,
)
from tda_engine.io.manifest import sha256
from tda_engine.io.safety import ensure_not_within

PHASE2_MANIFEST_VERSION = "1.0.0"
PHASE2_AUDIT_VERSION = "1.0.0"
DEFAULT_PHASE2_OUTPUT_SUBDIR = "data/processed/phase2"
MARKET_FEATURES_FILENAME = "market_features.parquet"
EARNINGS_FEATURES_FILENAME = "earnings_features.parquet"
FOLD_PARAMETERS_FILENAME = "phase2_fold_parameters.csv"
AUDIT_FILENAME = "phase2_audit.json"
MANIFEST_FILENAME = "phase2_feature_manifest.json"


@dataclass(frozen=True)
class Phase2Inputs:
    """Frozen market, panel and earnings inputs aligned for Phase 2."""

    gspc_prices: pd.Series
    vix_close: pd.Series
    panel_prices: pd.DataFrame
    earnings: pd.DataFrame


@dataclass(frozen=True)
class Phase2FeatureBuild:
    """Aligned market and earnings feature builds plus audit and runtime."""

    market: MarketFeatureBuild
    earnings: EarningsFeatureBuild
    audit: dict[str, Any]
    runtime: dict[str, float] = field(default_factory=dict)


def _resolve(root: Path, path: Path | str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def _validate_required_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")


def load_phase2_inputs(
    *,
    market_path: Path | str,
    prices_path: Path | str,
    earnings_path: Path | str,
    index_symbol: str = "^GSPC",
    vix_symbol: str = "^VIX",
) -> Phase2Inputs:
    """Load and align frozen Phase 2 inputs without filling or refreshing data."""
    market = pd.read_parquet(Path(market_path))
    _validate_required_columns(market, {"symbol", "date", "adj_close"}, "market_data")

    def _symbol_series(symbol: str) -> pd.Series:
        subset = market.loc[market["symbol"] == symbol, ["date", "adj_close"]].copy()
        if subset.empty:
            raise ValueError(f"market_data missing symbol {symbol!r}")
        subset["date"] = pd.to_datetime(subset["date"])
        if subset["date"].duplicated().any():
            raise ValueError(f"market_data has duplicate dates for {symbol!r}")
        subset = subset.sort_values("date")
        return pd.Series(
            subset["adj_close"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(subset["date"], name="date"),
            name=symbol,
        )

    gspc = _symbol_series(index_symbol)
    vix = _symbol_series(vix_symbol)

    prices = pd.read_parquet(Path(prices_path))
    _validate_required_columns(prices, {"ticker", "date", "adj_close"}, "prices_clean")
    prices = prices.loc[:, ["ticker", "date", "adj_close"]].copy()
    prices["date"] = pd.to_datetime(prices["date"])
    if prices.duplicated(["ticker", "date"]).any():
        raise ValueError("prices_clean has duplicate (ticker, date) rows")
    panel = prices.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    panel = panel.reindex(columns=sorted(panel.columns))
    panel.index = pd.DatetimeIndex(panel.index, name="date")
    if panel.empty or panel.shape[1] < 2:
        raise ValueError("prices_clean panel must contain at least two tickers and one date")

    earnings = pd.read_parquet(Path(earnings_path))
    _validate_required_columns(
        earnings,
        {"ticker", "announcement_date", "effective_date", "session_used"},
        "earnings_clean",
    )
    return Phase2Inputs(
        gspc_prices=gspc,
        vix_close=vix,
        panel_prices=panel,
        earnings=earnings.copy(),
    )


def _optional_mask_counts(
    frame: pd.DataFrame,
    *,
    columns: Sequence[str],
    base_mask_column: str,
    with_baseline_mask_column: str,
) -> dict[str, Any]:
    base = frame[base_mask_column].to_numpy(dtype=bool)
    with_baseline = frame[with_baseline_mask_column].to_numpy(dtype=bool)
    return {
        "rows": int(len(frame)),
        f"{base_mask_column}_rows": int(base.sum()),
        f"{with_baseline_mask_column}_rows": int(with_baseline.sum()),
        "missing_by_column": {column: int(frame[column].isna().sum()) for column in columns},
    }


def _earnings_audit(
    features: pd.DataFrame,
    fold_params: pd.DataFrame,
    *,
    columns: Sequence[str] = EARNINGS_EXPLORATORY_COLUMNS,
) -> dict[str, Any]:
    if not isinstance(features.index, pd.DatetimeIndex):
        raise ValueError("earnings features index must be a DatetimeIndex")
    base = features["mask_earnings_base"].to_numpy(dtype=bool)
    with_baseline = features["mask_earnings_with_baseline"].to_numpy(dtype=bool)
    compatibility = bool(np.all(with_baseline <= base))
    overall = _optional_mask_counts(
        features,
        columns=columns,
        base_mask_column="mask_earnings_base",
        with_baseline_mask_column="mask_earnings_with_baseline",
    )
    by_fold: list[dict[str, Any]] = []
    for record in fold_params.itertuples(index=False):
        test_start = pd.Timestamp(record.test_start)
        test_end = pd.Timestamp(record.test_end)
        subset = features.loc[(features.index >= test_start) & (features.index <= test_end)]
        entry: dict[str, Any] = {
            "fold": int(record.fold),
            "test_start": str(record.test_start),
            "test_end": str(record.test_end),
        }
        entry.update(
            _optional_mask_counts(
                subset,
                columns=columns,
                base_mask_column="mask_earnings_base",
                with_baseline_mask_column="mask_earnings_with_baseline",
            )
        )
        by_fold.append(entry)
    return {
        "columns": list(columns),
        "mask_compatibility": {
            "mask_earnings_with_baseline_implies_base": compatibility,
            "mask_earnings_base_rows": int(base.sum()),
            "mask_earnings_with_baseline_rows": int(with_baseline.sum()),
        },
        "overall": overall,
        "by_fold": by_fold,
    }


def _build_audit(
    market_build: MarketFeatureBuild,
    earnings_build: EarningsFeatureBuild,
) -> dict[str, Any]:
    market_masks = audit_market_feature_masks(
        market_build.features,
        market_build.fold_params,
        feature_columns=[*BASELINE_FEATURE_COLUMNS, *PRIMARY_TDA_COLUMNS],
    )
    earnings_masks = _earnings_audit(
        earnings_build.features,
        market_build.fold_params,
    )
    return {
        "audit_version": PHASE2_AUDIT_VERSION,
        "market_masks": market_masks,
        "market_stats": {
            key: value
            for key, value in market_build.stats.items()
            if not str(key).endswith("_seconds")
        },
        "earnings_masks": earnings_masks,
        "earnings_stats": earnings_build.stats,
        "earnings_metadata": earnings_build.metadata,
    }


def build_phase2_feature_tables(
    *,
    gspc_prices: pd.Series,
    panel_prices: pd.DataFrame,
    vix_close: pd.Series,
    earnings: pd.DataFrame,
    folds: Sequence[Fold],
    window: int = 100,
    dim_range: tuple[int, int] = (3, 5),
    max_delay: int = 20,
    normalization_window: int = 252,
    normalization_min_periods: int = 60,
) -> Phase2FeatureBuild:
    """Build aligned market and exploratory earnings tables with fold-locked TDA."""
    market_build = build_market_features(
        gspc_prices=gspc_prices,
        panel_prices=panel_prices,
        vix_close=vix_close,
        folds=folds,
        window=window,
        dim_range=dim_range,
        max_delay=max_delay,
        normalization_window=normalization_window,
        normalization_min_periods=normalization_min_periods,
    )
    calendar = pd.DatetimeIndex(market_build.features.index)
    baseline_columns = market_build.features.loc[:, list(BASELINE_FEATURE_COLUMNS)]
    started_earnings = time.perf_counter()
    earnings_build = build_earnings_features(
        earnings,
        calendar,
        eligible_tickers=tuple(str(column) for column in panel_prices.columns),
        baseline_features=baseline_columns,
    )
    earnings_seconds = time.perf_counter() - started_earnings
    audit = _build_audit(market_build, earnings_build)
    runtime = {
        "selection_seconds": float(market_build.stats.get("selection_seconds", 0.0)),
        "extraction_seconds": float(market_build.stats.get("extraction_seconds", 0.0)),
        "earnings_seconds": max(0.0, float(earnings_seconds)),
    }
    return Phase2FeatureBuild(
        market=market_build,
        earnings=earnings_build,
        audit=audit,
        runtime=runtime,
    )


def _verify_snapshot_entry(
    project_root: Path,
    name: str,
    entry: object,
) -> None:
    if not isinstance(entry, Mapping) or "path" not in entry:
        raise ValueError(f"Phase 2 snapshot entry {name!r} is malformed")
    expected_sha = entry.get("sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        raise ValueError(f"Phase 2 snapshot entry {name!r} is missing sha256")
    target = _resolve(project_root, str(entry["path"]))
    if not target.is_file():
        raise FileNotFoundError(f"Snapshot input missing for {name}: {entry['path']}")
    actual_sha = sha256(target)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Phase 2 snapshot hash drift for {name}: "
            f"snapshot {expected_sha!r} != actual {actual_sha!r}"
        )
    if entry.get("size_bytes") is not None and target.stat().st_size != int(entry["size_bytes"]):
        raise ValueError(
            f"Phase 2 snapshot size drift for {name}: "
            f"snapshot {entry['size_bytes']!r} != actual {target.stat().st_size!r}"
        )


def verify_phase2_snapshot(root: Path | str, snapshot_path: Path | str) -> dict[str, Any]:
    """Verify the Phase 2 snapshot hashes against local frozen files and manifest."""
    project_root = Path(root)
    snapshot_file = _resolve(project_root, snapshot_path)
    if not snapshot_file.is_file():
        raise FileNotFoundError(f"Phase 2 snapshot not found: {snapshot_file}")
    snapshot = json.loads(snapshot_file.read_text(encoding="utf-8"))
    manifest_path = project_root / "data" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"data manifest not found: {manifest_path}")
    expected_manifest_sha = snapshot.get("manifest_sha256")
    actual_manifest_sha = sha256(manifest_path)
    if expected_manifest_sha != actual_manifest_sha:
        raise ValueError(
            "Phase 2 snapshot manifest_sha256 drift: "
            f"snapshot {expected_manifest_sha!r} != actual {actual_manifest_sha!r}"
        )
    entries = snapshot.get("files", {})
    if not isinstance(entries, Mapping):
        raise ValueError("Phase 2 snapshot files must be a mapping")
    for name, entry in entries.items():
        _verify_snapshot_entry(project_root, str(name), entry)
    config_entries = snapshot.get("config", {})
    if not isinstance(config_entries, Mapping):
        raise ValueError("Phase 2 snapshot config must be a mapping")
    for name, entry in config_entries.items():
        _verify_snapshot_entry(project_root, f"config.{name}", entry)
    feature_schema = snapshot.get("feature_schema")
    if feature_schema is not None:
        _verify_snapshot_entry(project_root, "feature_schema", feature_schema)
    episodes = snapshot.get("episodes")
    if episodes is not None:
        _verify_snapshot_entry(project_root, "episodes", episodes)
    return snapshot


def _parquet_shape(path: Path) -> tuple[int, int]:
    metadata = pq.ParquetFile(path).metadata
    return int(metadata.num_rows), int(metadata.num_columns)


def _csv_shape(path: Path) -> tuple[int, int]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = sum(1 for row in reader if row and any(cell.strip() for cell in row))
    return rows, len(header)


def _artifact_entry(
    root: Path,
    path: Path,
    *,
    rows: int | None = None,
    columns: int | None = None,
) -> dict[str, Any]:
    if rows is None or columns is None:
        if path.suffix.lower() == ".parquet":
            shape_rows, shape_columns = _parquet_shape(path)
        elif path.suffix.lower() == ".csv":
            shape_rows, shape_columns = _csv_shape(path)
        else:
            shape_rows, shape_columns = len(path.read_text(encoding="utf-8").splitlines()), None
        rows = shape_rows if rows is None else rows
        columns = shape_columns if columns is None else columns
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    return {
        "path": relative,
        "rows": int(rows),
        "columns": None if columns is None else int(columns),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _current_git_commit(root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"
    commit = completed.stdout.strip()
    return commit if completed.returncode == 0 and commit else "unknown"


def write_phase2_artifacts(
    root: Path | str,
    build: Phase2FeatureBuild,
    *,
    snapshot_path: Path | str = "reports/phase2_snapshot.json",
    command: str = "python scripts/build_phase2_features.py",
    git_commit: str | None = None,
    generated_at: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    runtime: Mapping[str, Any] | None = None,
    output_subdir: str = DEFAULT_PHASE2_OUTPUT_SUBDIR,
) -> dict[str, Any]:
    """Write processed feature tables, audit, fold parameters and manifest."""
    project_root = Path(root).resolve()
    snapshot_file = _resolve(project_root, snapshot_path)
    snapshot = verify_phase2_snapshot(project_root, snapshot_file)

    processed_dir = (project_root / output_subdir).resolve()
    ensure_not_within(processed_dir, project_root / "data" / "raw", label="Phase 2 output")
    reports_dir = (project_root / "reports").resolve()
    ensure_not_within(reports_dir, project_root / "data" / "raw", label="Phase 2 report")
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    market_output = processed_dir / MARKET_FEATURES_FILENAME
    earnings_output = processed_dir / EARNINGS_FEATURES_FILENAME
    fold_output = reports_dir / FOLD_PARAMETERS_FILENAME
    audit_output = reports_dir / AUDIT_FILENAME
    manifest_output = reports_dir / MANIFEST_FILENAME

    market_export = build.market.features.copy()
    market_export.index = pd.DatetimeIndex(market_export.index, name="date")
    market_export = market_export.reset_index()
    market_export.to_parquet(market_output, index=False)

    earnings_export = build.earnings.features.copy()
    earnings_export.index = pd.DatetimeIndex(earnings_export.index, name="date")
    earnings_export = earnings_export.reset_index()
    earnings_export.to_parquet(earnings_output, index=False)

    fold_export = build.market.fold_params.copy()
    for column in ("train_start", "train_end", "test_start", "test_end"):
        fold_export[column] = pd.to_datetime(fold_export[column]).dt.strftime("%Y-%m-%d")
    fold_export.to_csv(fold_output, index=False)

    _write_json(audit_output, build.audit)

    derived_parameters: dict[str, Any] = {
        "window": build.market.stats.get("window"),
        "stride": 1,
        "dim_range": build.market.stats.get("dim_range"),
        "max_delay": build.market.stats.get("max_delay"),
        "normalization_window": build.market.stats.get("normalization_window"),
        "normalization_min_periods": build.market.stats.get("normalization_min_periods"),
        "embedding_selection": "AMI/FNN on each fold's training rows only; locked for test rows",
    }
    if parameters is not None:
        derived_parameters.update(dict(parameters))

    combined_runtime: dict[str, Any] = dict(build.runtime)
    if runtime is not None:
        combined_runtime.update(dict(runtime))

    timestamp = generated_at or datetime.now(UTC).isoformat(timespec="seconds")
    commit = git_commit if git_commit is not None else _current_git_commit(project_root)
    try:
        snapshot_relative = snapshot_file.resolve().relative_to(project_root).as_posix()
    except ValueError:
        snapshot_relative = str(snapshot_file)

    market_entry = _artifact_entry(
        project_root,
        market_output,
        rows=len(market_export),
        columns=len(market_export.columns),
    )
    market_entry.update(
        {
            "date_column": "date",
            "feature_columns": list(build.market.features.columns),
            "tiers": {
                "baseline": list(BASELINE_FEATURE_COLUMNS),
                "primary_tda": list(PRIMARY_TDA_COLUMNS),
                "metadata": list(MARKET_METADATA_COLUMNS),
            },
            "row_masks": ["mask_B", "mask_T_primary", "mask_B_T_primary"],
            "schema_version": snapshot.get("feature_schema", {}).get("schema_version"),
        }
    )
    earnings_entry = _artifact_entry(
        project_root,
        earnings_output,
        rows=len(earnings_export),
        columns=len(earnings_export.columns),
    )
    earnings_entry.update(
        {
            "date_column": "date",
            "feature_columns": list(build.earnings.features.columns),
            "tier": "exploratory",
            "primary_test_allowed": False,
            "schema": build.earnings.metadata.get("features_schema"),
            "row_masks": ["mask_earnings_base", "mask_earnings_with_baseline"],
        }
    )
    fold_entry = _artifact_entry(
        project_root,
        fold_output,
        rows=len(fold_export),
        columns=len(fold_export.columns),
    )
    fold_entry["columns_order"] = list(fold_export.columns)
    audit_entry = _artifact_entry(project_root, audit_output)

    manifest: dict[str, Any] = {
        "manifest_version": PHASE2_MANIFEST_VERSION,
        "phase": 2,
        "protocol_version": snapshot.get("protocol_version", ""),
        "generated_at": timestamp,
        "git_commit": commit,
        "command": command,
        "snapshot": {
            "path": snapshot_relative,
            "sha256": sha256(snapshot_file),
            "snapshot_version": snapshot.get("snapshot_version"),
            "manifest_sha256": snapshot.get("manifest_sha256"),
            "git_commit": snapshot.get("git_commit"),
        },
        "feature_schema": snapshot.get("feature_schema", {}),
        "config": snapshot.get("config", {}),
        "parameters": derived_parameters,
        "outputs": {
            "market_features": market_entry,
            "earnings_features": earnings_entry,
            "fold_parameters": fold_entry,
            "audit": audit_entry,
        },
        "runtime": combined_runtime,
        "environment": snapshot.get("environment", {}),
        "evaluation_scope": {
            "predictive_evaluation_performed": False,
            "phase3_started": False,
            "description": (
                "Market and exploratory earnings features frozen only; no predictive "
                "model, market metrics, bootstrap evaluation or backtest was executed."
            ),
        },
    }
    _write_json(manifest_output, manifest)
    return manifest
