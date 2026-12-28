"""Feature: Phase 2 causal market feature generation and fold-locked embedding."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tda_engine.data.splits import WalkForwardSplit
from tda_engine.embedding.diagnostics import fit_embedding_parameters
from tda_engine.features.market import (
    MARKET_METADATA_COLUMNS,
    PRIMARY_TDA_COLUMNS,
    MarketFeatureBuild,
    audit_market_feature_masks,
    build_market_features,
    extract_primary_tda,
    select_fold_embedding_parameters,
)
from tda_engine.features.topological import TopologicalFeatureConfig, extract_topological_features
from tda_engine.features.volatility import log_returns


def _synthetic_market(
    length: int = 420,
) -> tuple[pd.Series, pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    rng = np.random.default_rng(20261227)
    dates = pd.bdate_range("2019-01-02", periods=length)
    index_returns = rng.normal(0.0003, 0.01, size=length - 1)
    index_returns = np.concatenate([[np.nan], index_returns])
    gspc = pd.Series(100.0 * np.exp(np.nancumsum(np.nan_to_num(index_returns))), index=dates)
    panel_returns = rng.normal(0.0002, 0.012, size=(length - 1, 4))
    panel_prices = pd.DataFrame(
        50.0 * np.exp(np.vstack([np.zeros((1, 4)), np.cumsum(panel_returns, axis=0)])),
        index=dates,
        columns=["A", "B", "C", "D"],
    )
    vix = pd.Series(18.0 + 2.0 * np.sin(np.arange(length) / 17.0), index=dates)
    return gspc, panel_prices, vix, dates


def _small_settings() -> dict[str, object]:
    return {
        "window": 20,
        "dim_range": (2, 3),
        "max_delay": 5,
        "normalization_window": 10,
        "normalization_min_periods": 3,
    }


def test_extract_primary_tda_matches_frozen_phase1_extractor_exactly() -> None:
    """Given a synthetic return series with a leading NaN and fixed dim/delay.
    When the lightweight primary extractor and the frozen Phase 1 extractor run.
    Then the index, four primary columns and values are bit-identical.
    """
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2022-01-03", periods=90)
    values = np.concatenate([[np.nan], rng.normal(0.0, 0.01, size=89)])
    returns = pd.Series(values, index=dates)
    config = TopologicalFeatureConfig(
        window=20,
        stride=1,
        dim=2,
        delay=3,
        maxdim=1,
        homology_dimensions=(0, 1),
        normalization_window=10,
        normalization_min_periods=4,
        feature_tiers=("primary",),
    )
    expected = extract_topological_features(returns, config=config, timestamps=dates).to_frame()
    actual = extract_primary_tda(
        returns,
        dim=2,
        delay=3,
        window=20,
        normalization_window=10,
        normalization_min_periods=4,
    )
    assert list(actual.columns) == list(PRIMARY_TDA_COLUMNS)
    assert actual.index.equals(expected.index)
    assert (
        actual.to_numpy(dtype=float)[:, :].tobytes()
        == expected[list(PRIMARY_TDA_COLUMNS)].to_numpy(dtype=float).tobytes()
    )


def test_select_fold_embedding_parameters_uses_training_rows_only() -> None:
    """Given synthetic dates, returns and walk-forward folds.
    When fold parameters are selected and future returns are poisoned.
    Then selected parameters equal a direct selector call on each training slice
    and are unchanged by future/test data.
    """
    gspc, _, _, dates = _synthetic_market()
    returns = log_returns(gspc)
    folds = list(
        WalkForwardSplit(
            train_years=1,
            test_months=2,
            embargo_days=5,
            horizon_days=5,
            expanding=True,
            min_train_days=100,
        ).split(dates)
    )
    assert len(folds) >= 2
    params = select_fold_embedding_parameters(
        returns=returns, folds=folds, dim_range=(2, 3), max_delay=5
    )
    assert len(params) == len(folds)
    for row, fold in zip(params.itertuples(index=False), folds, strict=True):
        train_values = returns.iloc[fold.train_idx].dropna().to_numpy(dtype=float)
        dim, delay, diagnostics = fit_embedding_parameters(train_values, (2, 3), 5)
        assert row.embedding_dim == dim
        assert row.embedding_delay == delay
        assert row.dimension_fallback == diagnostics.dimension_fallback
        assert row.delay_fallback == diagnostics.delay_fallback
        assert row.train_start == fold.train_start
        assert row.train_end == fold.train_end
    cutoff = int(folds[0].test_idx[len(folds[0].test_idx) // 2])
    poisoned = returns.copy()
    poisoned.iloc[cutoff + 1 :] = 1e6
    poisoned_params = select_fold_embedding_parameters(
        returns=poisoned, folds=folds, dim_range=(2, 3), max_delay=5
    )
    assert (
        poisoned_params.iloc[0][["embedding_dim", "embedding_delay"]].tolist()
        == params.iloc[0][["embedding_dim", "embedding_delay"]].tolist()
    )


def test_build_market_features_schema_masks_fold_locking_and_causality() -> None:
    """Given synthetic index, panel and VIX prices and walk-forward folds.
    When market features are built and future prices are poisoned mid-test.
    Then columns/masks are compatible, parameters come from training folds,
    values up to the cutoff are bit-identical and determinism holds.
    """
    gspc, panel_prices, vix, dates = _synthetic_market()
    folds = list(
        WalkForwardSplit(
            train_years=1,
            test_months=2,
            embargo_days=5,
            horizon_days=5,
            expanding=True,
            min_train_days=100,
        ).split(dates)
    )
    settings = _small_settings()
    first = build_market_features(
        gspc_prices=gspc,
        panel_prices=panel_prices,
        vix_close=vix,
        folds=folds,
        **settings,  # type: ignore[arg-type]
    )
    second = build_market_features(
        gspc_prices=gspc,
        panel_prices=panel_prices,
        vix_close=vix,
        folds=folds,
        **settings,  # type: ignore[arg-type]
    )
    assert isinstance(first, MarketFeatureBuild)
    expected_columns = [
        "rv20",
        "rv60",
        "vix_log",
        "corr_mean_60",
        "corr_eig1_60",
        "csd_ar1_60",
        "csd_var_60",
        *PRIMARY_TDA_COLUMNS,
        *MARKET_METADATA_COLUMNS,
    ]
    assert list(first.features.columns) == expected_columns
    assert first.features.index.equals(dates)
    expected_locked = np.zeros(len(dates), dtype=bool)
    for fold in folds:
        expected_locked[np.asarray(fold.test_idx, dtype=int)] = True
    locked = first.features["is_locked_test_row"].to_numpy(dtype=bool)
    assert np.array_equal(locked, expected_locked)
    assert int(locked.sum()) == int(first.fold_params["test_rows"].sum())
    pre_first_test = np.arange(len(dates)) < int(folds[0].test_idx[0])
    assert pre_first_test.any()
    assert not locked[pre_first_test].any()
    assert (
        first.features.loc[pre_first_test, "embedding_fold"].to_numpy(dtype=int)
        == int(folds[0].fold)
    ).all()
    assert (
        first.features.to_numpy(dtype=float).tobytes()
        == second.features.to_numpy(dtype=float).tobytes()
    )
    mask_b = first.features["mask_B"].to_numpy(dtype=bool)
    mask_t = first.features["mask_T_primary"].to_numpy(dtype=bool)
    mask_bt = first.features["mask_B_T_primary"].to_numpy(dtype=bool)
    assert np.array_equal(mask_bt, mask_b & mask_t)
    assert not first.features["mask_B_T_primary"].iloc[:20].any()
    assert first.features.loc[:, list(PRIMARY_TDA_COLUMNS)].iloc[:19].isna().all().all()
    assert first.fold_params["embedding_dim"].between(2, 3).all()
    assert first.fold_params["embedding_delay"].between(1, 5).all()
    assert (
        first.features.loc[:, list(PRIMARY_TDA_COLUMNS)]
        .apply(lambda column: np.isfinite(column.dropna()).all())
        .all()
    )

    cutoff_date = dates[int(folds[0].test_idx[len(folds[0].test_idx) // 2])]
    poisoned_gspc = gspc.copy()
    poisoned_gspc.loc[poisoned_gspc.index > cutoff_date] *= 10.0
    poisoned_panel = panel_prices.copy()
    poisoned_panel.loc[poisoned_panel.index > cutoff_date] *= 10.0
    poisoned_vix = vix.copy()
    poisoned_vix.loc[poisoned_vix.index > cutoff_date] = 80.0
    poisoned = build_market_features(
        gspc_prices=poisoned_gspc,
        panel_prices=poisoned_panel,
        vix_close=poisoned_vix,
        folds=folds,
        **settings,  # type: ignore[arg-type]
    )
    prefix = first.features.index <= cutoff_date
    left = first.features.loc[prefix].to_numpy(dtype=float)
    right = poisoned.features.loc[prefix].to_numpy(dtype=float)
    assert left.tobytes() == right.tobytes()
    assert (
        poisoned.fold_params.iloc[0]["embedding_dim"] == first.fold_params.iloc[0]["embedding_dim"]
    )
    assert (
        poisoned.fold_params.iloc[0]["embedding_delay"]
        == first.fold_params.iloc[0]["embedding_delay"]
    )
    assert not np.array_equal(
        first.features.loc[~prefix, list(PRIMARY_TDA_COLUMNS)].to_numpy(dtype=float),
        poisoned.features.loc[~prefix, list(PRIMARY_TDA_COLUMNS)].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_extract_primary_tda_validation_and_empty_emission() -> None:
    """Given invalid inputs or a series shorter than the window.
    When extract_primary_tda is called.
    Then invalid arguments raise ValueError and short series emit no rows.
    """
    dates = pd.bdate_range("2024-01-02", periods=5)
    returns = pd.Series([np.nan, 0.01, -0.01, 0.02, -0.02], index=dates)
    with pytest.raises(ValueError):
        extract_primary_tda(returns, dim=0, delay=1, window=2)
    with pytest.raises(ValueError):
        extract_primary_tda(returns, dim=2, delay=1, window=20)
    with pytest.raises(ValueError):
        extract_primary_tda(returns, dim=2, delay=1, window=2, normalization_min_periods=0)


def test_primary_and_baseline_columns_follow_frozen_phase1_schema() -> None:
    """Given the frozen Phase 1 schema JSON and baseline contract.
    When Phase 2 exported feature column names are inspected.
    Then names, order, tiers and ANALYSIS_PLAN aliases are preserved.
    """
    schema_path = Path(__file__).resolve().parents[2] / "reports" / "phase1_feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in schema["columns"]}
    primary = [name for name in schema["feature_order"] if entries[name]["tier"] == "primary"]
    assert list(PRIMARY_TDA_COLUMNS) == primary
    assert schema["name_aliases"] == {
        "h1_homological_derivative": "h1_wasserstein2_prev",
        "h1_homological_derivative_z": "h1_wasserstein2_prev_z",
    }
    assert entries["h1_wasserstein2_prev"]["analysis_plan_alias"] == "h1_homological_derivative"
    assert entries["h1_wasserstein2_prev_z"]["analysis_plan_alias"] == "h1_homological_derivative_z"
    assert schema["schema_version"] == "1.1.0"


def test_build_market_features_aligns_inputs_and_reports_mask_audit() -> None:
    """Given a calendar with extra VIX dates and a missing panel row.
    When market features are built on synthetic data and audited.
    Then the index is the GSPC calendar, missingness is explicit and the
    per-fold mask audit matches the feature table.
    """
    gspc, panel_prices, vix, dates = _synthetic_market()
    vix_with_extra = pd.concat([vix, pd.Series([30.0], index=[dates[-1] + pd.Timedelta(days=1)])])
    panel_with_hole = panel_prices.copy()
    panel_with_hole.iloc[200, 0] = np.nan
    folds = list(
        WalkForwardSplit(
            train_years=1,
            test_months=2,
            embargo_days=5,
            horizon_days=5,
            expanding=True,
            min_train_days=100,
        ).split(dates)
    )
    build = build_market_features(
        gspc_prices=gspc,
        panel_prices=panel_with_hole,
        vix_close=vix_with_extra,
        folds=folds,
        **_small_settings(),  # type: ignore[arg-type]
    )
    assert build.features.index.equals(dates)
    fold_params = build.fold_params
    assert fold_params.columns.tolist() == [
        "fold",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
        "train_rows",
        "test_rows",
        "embedding_dim",
        "embedding_delay",
        "dimension_fallback",
        "delay_fallback",
    ]
    # Frozen fold parameters must be content-deterministic: no runtime column.
    assert all(not str(column).endswith("_seconds") for column in fold_params.columns)
    assert "selection_seconds" in build.stats
    assert "extraction_seconds" in build.stats
    assert build.fold_params["test_rows"].sum() >= len(folds)
    audit = audit_market_feature_masks(build.features, build.fold_params)
    assert audit["mask_compatibility"]["mask_B_T_primary_equals_and"] is True
    assert audit["overall"]["rows"] == len(dates)
    assert audit["overall"]["mask_B_rows"] == int(build.features["mask_B"].sum())
    assert audit["overall"]["mask_T_primary_rows"] == int(build.features["mask_T_primary"].sum())
    assert audit["overall"]["mask_B_T_primary_rows"] == int(
        build.features["mask_B_T_primary"].sum()
    )
    assert len(audit["by_fold"]) == len(folds)
    assert sum(record["rows"] for record in audit["by_fold"]) == int(
        build.fold_params["test_rows"].sum()
    )
    assert "rv20" in audit["overall"]["missing_by_column"]
    assert "missing_by_column" in audit["by_fold"][0]


def test_build_market_features_validates_inputs_and_fold_parameters() -> None:
    """Given invalid prices, duplicate indices or empty folds.
    When build_market_features is called.
    Then ValueError is raised before any feature extraction.
    """
    gspc, panel, vix, dates = _synthetic_market()
    folds = list(
        WalkForwardSplit(
            train_years=1,
            test_months=2,
            embargo_days=5,
            horizon_days=5,
            expanding=True,
            min_train_days=100,
        ).split(dates)
    )
    settings = _small_settings()
    with pytest.raises(ValueError):
        build_market_features(
            gspc_prices=gspc,
            panel_prices=panel,
            vix_close=vix,
            folds=[],
            **settings,  # type: ignore[arg-type]
        )
    negative_panel = panel.copy()
    negative_panel.iloc[5, 0] = -1.0
    with pytest.raises(ValueError):
        build_market_features(
            gspc_prices=gspc,
            panel_prices=negative_panel,
            vix_close=vix,
            folds=folds,
            **settings,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        build_market_features(
            gspc_prices=gspc,
            panel_prices=panel,
            vix_close=vix.iloc[0:0],
            folds=folds,
            **settings,  # type: ignore[arg-type]
        )
    duplicate_dates = pd.DatetimeIndex([dates[0], dates[0], *dates[1:-1]])
    with pytest.raises(ValueError):
        select_fold_embedding_parameters(
            returns=pd.Series(np.zeros(len(dates)), index=duplicate_dates),
            folds=folds,
            dim_range=(2, 3),
            max_delay=5,
        )
