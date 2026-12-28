"""Feature: Phase 2 frozen market/earnings feature tables, audit and manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tda_engine.data.splits import WalkForwardSplit
from tda_engine.features.baseline import BASELINE_FEATURE_COLUMNS
from tda_engine.features.earnings import (
    EARNINGS_BASE_COLUMNS,
    EARNINGS_EXPLORATORY_COLUMNS,
    EARNINGS_INTERACTION_COLUMNS,
    EARNINGS_METADATA_COLUMNS,
)
from tda_engine.features.market import (
    MARKET_METADATA_COLUMNS,
    PRIMARY_TDA_COLUMNS,
)
from tda_engine.io.phase2 import (
    PHASE2_MANIFEST_VERSION,
    Phase2FeatureBuild,
    build_phase2_feature_tables,
    load_phase2_inputs,
    verify_phase2_snapshot,
    write_phase2_artifacts,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_inputs(
    length: int = 420,
) -> tuple[pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.DatetimeIndex]:
    rng = np.random.default_rng(20261227)
    dates = pd.bdate_range("2019-01-02", periods=length)
    index_returns = np.concatenate([[np.nan], rng.normal(0.0003, 0.01, size=length - 1)])
    gspc = pd.Series(100.0 * np.exp(np.nancumsum(np.nan_to_num(index_returns))), index=dates)
    panel_returns = rng.normal(0.0002, 0.012, size=(length - 1, 4))
    panel_prices = pd.DataFrame(
        50.0 * np.exp(np.vstack([np.zeros((1, 4)), np.cumsum(panel_returns, axis=0)])),
        index=dates,
        columns=["A", "B", "C", "D"],
    )
    vix = pd.Series(18.0 + 2.0 * np.sin(np.arange(length) / 17.0), index=dates)
    earnings = pd.DataFrame(
        {
            "ticker": ["A", "B", "C", "A", "D"],
            "announcement_date": pd.to_datetime(
                [dates[120], dates[200], dates[240], dates[300], dates[360]]
            ),
            "effective_date": pd.to_datetime(
                [dates[121], dates[200], dates[241], dates[301], dates[361]]
            ),
            "session_used": [
                "after_close",
                "before_open",
                "after_close",
                "after_close",
                "after_close",
            ],
        }
    )
    return gspc, panel_prices, vix, earnings, dates


def _folds(dates: pd.DatetimeIndex) -> list:
    return list(
        WalkForwardSplit(
            train_years=1,
            test_months=2,
            embargo_days=5,
            horizon_days=5,
            expanding=True,
            min_train_days=100,
        ).split(dates)
    )


def _small_settings() -> dict[str, object]:
    return {
        "window": 20,
        "dim_range": (2, 3),
        "max_delay": 5,
        "normalization_window": 10,
        "normalization_min_periods": 3,
    }


def _make_snapshot(tmp_path: Path) -> Path:
    (tmp_path / "data").mkdir()
    input_path = tmp_path / "data" / "dummy.txt"
    input_path.write_text("frozen\n", encoding="utf-8")
    manifest_path = tmp_path / "data" / "manifest.json"
    manifest_path.write_text(json.dumps({"files": {}}), encoding="utf-8")
    (tmp_path / "config").mkdir()
    parameters_path = tmp_path / "config" / "parameters.yaml"
    parameters_path.write_text('protocol_version: "1.0.1"\n', encoding="utf-8")
    paths_path = tmp_path / "config" / "paths.yaml"
    paths_path.write_text("files: {}\n", encoding="utf-8")
    schema_path = tmp_path / "reports" / "phase1_feature_schema.json"
    schema_path.parent.mkdir()
    schema_path.write_text(json.dumps({"schema_version": "1.1.0"}), encoding="utf-8")
    episodes_path = tmp_path / "reports" / "phase2_episodes.csv"
    episodes_path.write_text("episode_id,name\n1,synthetic\n", encoding="utf-8")
    snapshot = {
        "snapshot_version": "1.0.0",
        "phase": 2,
        "protocol_version": "1.0.1",
        "git_commit": "deadbeef",
        "manifest_sha256": _sha256(manifest_path),
        "files": {
            "dummy": {
                "path": "data/dummy.txt",
                "rows": 1,
                "columns": None,
                "size_bytes": input_path.stat().st_size,
                "sha256": _sha256(input_path),
            }
        },
        "config": {
            "parameters": {
                "path": "config/parameters.yaml",
                "sha256": _sha256(parameters_path),
            },
            "paths": {"path": "config/paths.yaml", "sha256": _sha256(paths_path)},
        },
        "feature_schema": {
            "path": "reports/phase1_feature_schema.json",
            "schema_version": "1.1.0",
            "sha256": _sha256(schema_path),
        },
        "episodes": {
            "path": "reports/phase2_episodes.csv",
            "rows": 1,
            "columns": 2,
            "size_bytes": episodes_path.stat().st_size,
            "sha256": _sha256(episodes_path),
        },
        "environment": {"python": "3.15.3", "packages": {}},
    }
    snapshot_path = tmp_path / "reports" / "phase2_snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    return snapshot_path


def test_build_phase2_feature_tables_aligns_schema_masks_and_is_deterministic() -> None:
    """Given synthetic market, panel, VIX, earnings and walk-forward folds.
    When Phase 2 feature tables are built twice.
    Then both tables are date-aligned, preserve frozen columns/masks, earnings are
    labeled exploratory, the audit is consistent and outputs are deterministic.
    """
    gspc, panel, vix, earnings, dates = _synthetic_inputs()
    folds = _folds(dates)
    settings = _small_settings()
    first = build_phase2_feature_tables(
        gspc_prices=gspc,
        panel_prices=panel,
        vix_close=vix,
        earnings=earnings,
        folds=folds,
        **settings,  # type: ignore[arg-type]
    )
    second = build_phase2_feature_tables(
        gspc_prices=gspc,
        panel_prices=panel,
        vix_close=vix,
        earnings=earnings,
        folds=folds,
        **settings,  # type: ignore[arg-type]
    )
    assert isinstance(first, Phase2FeatureBuild)
    market = first.market.features
    assert market.index.equals(dates)
    assert list(market.columns) == [
        *BASELINE_FEATURE_COLUMNS,
        *PRIMARY_TDA_COLUMNS,
        *MARKET_METADATA_COLUMNS,
    ]
    mask_b = market["mask_B"].to_numpy(dtype=bool)
    mask_t = market["mask_T_primary"].to_numpy(dtype=bool)
    mask_bt = market["mask_B_T_primary"].to_numpy(dtype=bool)
    assert np.array_equal(mask_bt, mask_b & mask_t)
    assert (
        market.to_numpy(dtype=float).tobytes()
        == second.market.features.to_numpy(dtype=float).tobytes()
    )

    earnings_features = first.earnings.features
    assert earnings_features.index.equals(dates)
    assert list(earnings_features.columns) == [
        *EARNINGS_BASE_COLUMNS,
        *EARNINGS_INTERACTION_COLUMNS,
        *EARNINGS_METADATA_COLUMNS,
    ]
    assert list(EARNINGS_EXPLORATORY_COLUMNS) == [
        *EARNINGS_BASE_COLUMNS,
        *EARNINGS_INTERACTION_COLUMNS,
    ]
    assert first.earnings.metadata["tier"] == "exploratory"
    assert first.earnings.metadata["primary_test_allowed"] is False
    assert (
        earnings_features.to_numpy(dtype=float).tobytes()
        == second.earnings.features.to_numpy(dtype=float).tobytes()
    )

    audit = first.audit
    assert audit["market_masks"]["mask_compatibility"]["mask_B_T_primary_equals_and"] is True
    assert len(audit["market_masks"]["by_fold"]) == len(folds)
    assert audit["earnings_masks"]["mask_compatibility"]["mask_earnings_with_baseline_implies_base"]
    assert len(audit["earnings_masks"]["by_fold"]) == len(folds)
    assert audit["market_stats"]["mask_B_T_primary_rows"] == int(mask_bt.sum())
    locked_rows = int(market["is_locked_test_row"].to_numpy(dtype=bool).sum())
    assert sum(record["rows"] for record in audit["market_masks"]["by_fold"]) == locked_rows
    assert audit["earnings_stats"]["eligible_universe_size"] == 4
    assert audit["earnings_metadata"]["primary_test_allowed"] is False
    # Frozen fold table and audit must be content-deterministic: runtime lives
    # only in build stats/runtime and the manifest, never in tracked artifacts.
    assert first.market.fold_params.equals(second.market.fold_params)
    assert first.audit == second.audit
    assert all(not key.endswith("_seconds") for key in audit["market_stats"])
    assert "selection_seconds" in first.market.stats
    assert "extraction_seconds" in first.market.stats


def test_build_phase2_feature_tables_is_causal_under_future_poisoning(tmp_path: Path) -> None:
    """Given a cutoff inside the first test fold and poisoned future inputs.
    When features are rebuilt with future prices and announcements changed.
    Then rows at or before the cutoff and the first fold parameters are bit-identical.
    """
    gspc, panel, vix, earnings, dates = _synthetic_inputs()
    folds = _folds(dates)
    settings = _small_settings()
    base = build_phase2_feature_tables(
        gspc_prices=gspc,
        panel_prices=panel,
        vix_close=vix,
        earnings=earnings,
        folds=folds,
        **settings,  # type: ignore[arg-type]
    )
    cutoff = dates[int(folds[0].test_idx[len(folds[0].test_idx) // 2])]
    poisoned_gspc = gspc.copy()
    poisoned_gspc.loc[poisoned_gspc.index > cutoff] *= 5.0
    poisoned_panel = panel.copy()
    poisoned_panel.loc[poisoned_panel.index > cutoff] *= 5.0
    poisoned_vix = vix.copy()
    poisoned_vix.loc[poisoned_vix.index > cutoff] = 90.0
    cutoff_pos = int(np.searchsorted(dates, cutoff))
    future_earnings = pd.DataFrame(
        {
            "ticker": ["A", "B", "C"],
            "announcement_date": pd.to_datetime([dates[cutoff_pos + 1], dates[-2], dates[-1]]),
            "effective_date": pd.to_datetime([dates[cutoff_pos + 2], dates[-1], dates[-1]]),
            "session_used": ["after_close", "after_close", "before_open"],
        }
    )
    poisoned_earnings = pd.concat([earnings, future_earnings], ignore_index=True)
    poisoned = build_phase2_feature_tables(
        gspc_prices=poisoned_gspc,
        panel_prices=poisoned_panel,
        vix_close=poisoned_vix,
        earnings=poisoned_earnings,
        folds=folds,
        **settings,  # type: ignore[arg-type]
    )
    prefix = dates <= cutoff
    assert (
        base.market.features.loc[prefix].to_numpy(dtype=float).tobytes()
        == poisoned.market.features.loc[prefix].to_numpy(dtype=float).tobytes()
    )
    assert (
        base.earnings.features.loc[prefix].to_numpy(dtype=float).tobytes()
        == poisoned.earnings.features.loc[prefix].to_numpy(dtype=float).tobytes()
    )
    assert (
        poisoned.market.fold_params.iloc[0][["embedding_dim", "embedding_delay"]].tolist()
        == base.market.fold_params.iloc[0][["embedding_dim", "embedding_delay"]].tolist()
    )


def test_verify_phase2_snapshot_detects_hash_drift_missing_files_and_manifest_change(
    tmp_path: Path,
) -> None:
    """Given a snapshot matching local files.
    When a frozen input, config file, schema, manifest or source file drifts or disappears.
    Then verification passes initially and raises on every drift.
    """
    snapshot_path = _make_snapshot(tmp_path)
    snapshot = verify_phase2_snapshot(tmp_path, snapshot_path)
    assert snapshot["protocol_version"] == "1.0.1"
    tamper_targets = (
        tmp_path / "data" / "dummy.txt",
        tmp_path / "config" / "parameters.yaml",
        tmp_path / "config" / "paths.yaml",
        tmp_path / "reports" / "phase1_feature_schema.json",
        tmp_path / "reports" / "phase2_episodes.csv",
        tmp_path / "data" / "manifest.json",
    )
    for target in tamper_targets:
        original = target.read_bytes()
        target.write_bytes(original + b"tampered\n")
        with pytest.raises(ValueError):
            verify_phase2_snapshot(tmp_path, snapshot_path)
        target.write_bytes(original)
    verify_phase2_snapshot(tmp_path, snapshot_path)
    input_path = tmp_path / "data" / "dummy.txt"
    input_path.unlink()
    with pytest.raises(FileNotFoundError):
        verify_phase2_snapshot(tmp_path, snapshot_path)


def test_write_phase2_artifacts_records_manifest_hashes_and_no_predictive_eval(
    tmp_path: Path,
) -> None:
    """Given a synthetic Phase 2 build and a snapshot in a temporary root.
    When artifacts are written with fixed timestamp and command.
    Then parquet/csv/audit outputs exist and the manifest records hashes, shapes,
    schema/version, parameters, runtime and explicit no-predictive-evaluation scope.
    """
    snapshot_path = _make_snapshot(tmp_path)
    gspc, panel, vix, earnings, dates = _synthetic_inputs()
    build = build_phase2_feature_tables(
        gspc_prices=gspc,
        panel_prices=panel,
        vix_close=vix,
        earnings=earnings,
        folds=_folds(dates),
        **_small_settings(),  # type: ignore[arg-type]
    )
    manifest = write_phase2_artifacts(
        tmp_path,
        build,
        snapshot_path=snapshot_path,
        command="pytest",
        git_commit="deadbeef",
        generated_at="2026-12-27T00:00:00+00:00",
        parameters={"window": 20, "stride": 1, "dim_range": [2, 3], "max_delay": 5},
        runtime={"total_seconds": 1.5},
    )
    manifest_path = tmp_path / "reports" / "phase2_feature_manifest.json"
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    assert manifest["manifest_version"] == PHASE2_MANIFEST_VERSION
    assert manifest["phase"] == 2
    assert manifest["protocol_version"] == "1.0.1"
    assert manifest["generated_at"] == "2026-12-27T00:00:00+00:00"
    assert manifest["git_commit"] == "deadbeef"
    assert manifest["command"] == "pytest"
    assert manifest["feature_schema"]["schema_version"] == "1.1.0"
    assert manifest["parameters"]["window"] == 20
    assert manifest["runtime"]["total_seconds"] == 1.5
    assert manifest["evaluation_scope"]["predictive_evaluation_performed"] is False
    assert manifest["evaluation_scope"]["phase3_started"] is False

    outputs = manifest["outputs"]
    for name in ("market_features", "earnings_features", "fold_parameters", "audit"):
        entry = outputs[name]
        path = tmp_path / entry["path"]
        assert path.is_file(), f"missing artifact {name}: {entry['path']}"
        assert entry["sha256"] == _sha256(path)
        assert entry["size_bytes"] == path.stat().st_size
        assert "rows" in entry and "columns" in entry
    assert outputs["market_features"]["feature_columns"] == list(build.market.features.columns)
    assert outputs["market_features"]["tiers"]["baseline"] == list(BASELINE_FEATURE_COLUMNS)
    assert outputs["market_features"]["tiers"]["primary_tda"] == list(PRIMARY_TDA_COLUMNS)
    assert outputs["earnings_features"]["tier"] == "exploratory"
    assert outputs["earnings_features"]["primary_test_allowed"] is False

    market_read = pd.read_parquet(tmp_path / outputs["market_features"]["path"])
    assert "date" in market_read.columns
    assert len(market_read) == len(dates)
    earnings_read = pd.read_parquet(tmp_path / outputs["earnings_features"]["path"])
    assert "date" in earnings_read.columns
    assert len(earnings_read) == len(dates)
    fold_read = pd.read_csv(tmp_path / outputs["fold_parameters"]["path"])
    assert len(fold_read) == len(build.market.fold_params)
    audit_read = json.loads((tmp_path / outputs["audit"]["path"]).read_text(encoding="utf-8"))
    assert audit_read["market_masks"]["mask_compatibility"]["mask_B_T_primary_equals_and"] is True
    with pytest.raises(ValueError):
        write_phase2_artifacts(
            tmp_path,
            build,
            snapshot_path=snapshot_path,
            command="pytest",
            git_commit="deadbeef",
            output_subdir="data/raw/forbidden",
        )


def test_load_phase2_inputs_aligns_symbols_panel_and_earnings(tmp_path: Path) -> None:
    """Given minimal market, panel-price and earnings parquet files.
    When inputs are loaded for Phase 2.
    Then GSPC/VIX are date-indexed series, the panel is wide by date and
    duplicate panel rows are rejected.
    """
    dates = pd.bdate_range("2024-01-02", periods=5)
    market = pd.DataFrame(
        {
            "symbol": ["^GSPC"] * 5 + ["^VIX"] * 5,
            "date": list(dates) * 2,
            "adj_close": [100.0 + i for i in range(5)] + [15.0 + i for i in range(5)],
        }
    )
    market_path = tmp_path / "market.parquet"
    market.to_parquet(market_path, index=False)
    prices = pd.DataFrame(
        {
            "ticker": ["A"] * 5 + ["B"] * 5,
            "date": list(dates) * 2,
            "adj_close": [10.0 + i for i in range(5)] + [20.0 + i for i in range(5)],
        }
    )
    prices_path = tmp_path / "prices.parquet"
    prices.to_parquet(prices_path, index=False)
    earnings = pd.DataFrame(
        {
            "ticker": ["A"],
            "announcement_date": [dates[1]],
            "effective_date": [dates[2]],
            "session_used": ["after_close"],
        }
    )
    earnings_path = tmp_path / "earnings.parquet"
    earnings.to_parquet(earnings_path, index=False)
    inputs = load_phase2_inputs(
        market_path=market_path,
        prices_path=prices_path,
        earnings_path=earnings_path,
    )
    assert inputs.gspc_prices.index.equals(dates)
    assert inputs.vix_close.index.equals(dates)
    assert list(inputs.panel_prices.columns) == ["A", "B"]
    assert inputs.panel_prices.index.equals(dates)
    assert len(inputs.earnings) == 1
    duplicated = pd.concat([prices, prices.iloc[[0]]], ignore_index=True)
    duplicated.to_parquet(prices_path, index=False)
    with pytest.raises(ValueError):
        load_phase2_inputs(
            market_path=market_path,
            prices_path=prices_path,
            earnings_path=earnings_path,
        )


@pytest.mark.integration
def test_committed_phase2_outputs_manifest_audit_and_report_contract() -> None:
    """Given committed Phase 2 manifest, audit, report and processed outputs.
    When files are inspected against the frozen schema and snapshot.
    Then hashes, shapes, columns, masks, tiers and no-predictive-evaluation
    statements are consistent with the generated outputs.
    """
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / "reports" / "phase2_feature_manifest.json"
    report_path = root / "reports" / "phase2_features.md"
    assert manifest_path.is_file(), "tracked Phase 2 manifest is missing"
    assert report_path.is_file(), "tracked Phase 2 report is missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == PHASE2_MANIFEST_VERSION
    assert manifest["phase"] == 2
    assert manifest["evaluation_scope"]["predictive_evaluation_performed"] is False
    outputs = manifest["outputs"]
    earnings_params = manifest["parameters"]["earnings_exploratory"]
    assert "pre_window_sessions" not in earnings_params
    alignment = earnings_params["alignment"]
    assert "known" in alignment and "after_close" in alignment
    tracked_names = ("fold_parameters", "audit")
    for name in tracked_names:
        path = root / outputs[name]["path"]
        assert path.is_file(), f"tracked Phase 2 output {name} is missing"
        assert outputs[name]["sha256"] == _sha256(path)
    fold_params = pd.read_csv(root / outputs["fold_parameters"]["path"])
    assert list(fold_params.columns) == outputs["fold_parameters"]["columns_order"]
    assert len(fold_params) == outputs["fold_parameters"]["rows"]
    audit = json.loads((root / outputs["audit"]["path"]).read_text(encoding="utf-8"))
    assert audit["market_masks"]["mask_compatibility"]["mask_B_T_primary_equals_and"] is True
    assert audit["market_stats"]["locked_test_rows"] == 4772
    market_columns = [
        "date",
        *BASELINE_FEATURE_COLUMNS,
        *PRIMARY_TDA_COLUMNS,
        *MARKET_METADATA_COLUMNS,
    ]
    earnings_columns = [
        "date",
        *EARNINGS_BASE_COLUMNS,
        *EARNINGS_INTERACTION_COLUMNS,
        *EARNINGS_METADATA_COLUMNS,
    ]
    assert list(outputs["market_features"]["feature_columns"]) == market_columns[1:]
    assert outputs["market_features"]["columns"] == len(market_columns)
    assert list(outputs["earnings_features"]["feature_columns"]) == earnings_columns[1:]
    assert outputs["earnings_features"]["columns"] == len(earnings_columns)
    assert outputs["earnings_features"]["tier"] == "exploratory"
    assert outputs["earnings_features"]["primary_test_allowed"] is False
    market_path = root / outputs["market_features"]["path"]
    if market_path.is_file():
        assert outputs["market_features"]["sha256"] == _sha256(market_path)
        market = pd.read_parquet(market_path)
        assert list(market.columns) == market_columns
        assert np.array_equal(
            market["mask_B_T_primary"].to_numpy(dtype=bool),
            market["mask_B"].to_numpy(dtype=bool) & market["mask_T_primary"].to_numpy(dtype=bool),
        )
        locked = market["is_locked_test_row"].to_numpy(dtype=bool)
        assert int(locked.sum()) == 4772
        assert int((~locked).sum()) == 1258
    earnings_path = root / outputs["earnings_features"]["path"]
    if earnings_path.is_file():
        assert outputs["earnings_features"]["sha256"] == _sha256(earnings_path)
        earnings = pd.read_parquet(earnings_path)
        assert list(earnings.columns) == earnings_columns
    report = report_path.read_text(encoding="utf-8").lower()
    for token in (
        "no market predictive evaluation",
        "exploratory",
        "phase 2 snapshot",
        "fold",
        "mask_b",
        "mask_b_t_primary",
        "normalization_min_periods",
        "limitations",
    ):
        assert token in report, f"phase2_features.md missing token {token!r}"
