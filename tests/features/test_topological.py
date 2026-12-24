"""Feature: Frozen causal topological feature extraction contract and schema.

Covers primary/secondary/exploratory columns, exact numerical oracles,
degenerate windows, derivative semantics, normalization integration, schema
versioning/artifact consistency, validation, determinism, output immutability
and truncation/future-poisoning causality for every feature.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tda_engine.embedding.takens import takens_embedding
from tda_engine.features.normalization import trailing_robust_z
from tda_engine.features.topological import (
    FEATURE_SCHEMA_VERSION,
    PRIMARY_FEATURE_COLUMNS,
    TopologicalFeatureConfig,
    TopologicalFeatureExtractor,
    export_feature_schema,
    extract_topological_features,
    feature_schema,
)
from tda_engine.topology.backend import compute_persistence
from tda_engine.topology.distances import (
    betti_distance,
    bottleneck_distance,
    entropy_distance,
    landscape_distance,
    wasserstein_distance,
)
from tda_engine.topology.persistence_images import persistence_image
from tda_engine.topology.vectorize import (
    betti_summary,
    diagram_descriptors,
    landscape_norms,
    persistence_entropy,
)

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_RUN_BUDGET_SECONDS = 10.0
# Exact algebraic/rational oracles accumulate a few binary64 ULPs (~2e-16 per op).
EXACT_ORACLE_ABS_TOL = 1e-15
# Scaling/renormalization oracles propagate coordinate rounding through ripser and
# assignment; relative error stays well below 1e-12 for the synthetic fixtures.
SCALE_ORACLE_REL_TOL = 1e-12
BETTI_GRID = (0.0, 0.01, 0.05, 0.1)
DIAGNOSTIC_COLUMNS = (
    "window_valid",
    "has_previous",
    "derivative_valid",
    "window_normalization_applied",
    "h1_truncated",
)


def _oscillating_returns(length: int) -> np.ndarray:
    index = np.arange(length, dtype=float)
    return 0.01 * np.sin(2.0 * np.pi * index / 7.0)


def _varying_returns(length: int) -> np.ndarray:
    index = np.arange(length, dtype=float)
    return (
        0.01 * np.sin(2.0 * np.pi * index / 7.0)
        + 0.003 * np.cos(2.0 * np.pi * index / 17.3)
        + 0.0005
    )


def _small_config(**overrides: object) -> TopologicalFeatureConfig:
    defaults: dict[str, object] = {
        "window": 12,
        "stride": 1,
        "dim": 3,
        "delay": 1,
        "maxdim": 1,
        "homology_dimensions": (0, 1),
        "normalization_window": 5,
        "normalization_min_periods": 2,
        "betti_grid": BETTI_GRID,
        "feature_tiers": ("primary", "secondary"),
    }
    defaults.update(overrides)
    return TopologicalFeatureConfig(**defaults)  # type: ignore[arg-type]


def _diagrams(window: np.ndarray, dim: int = 3, delay: int = 1) -> tuple[object, object]:
    points = takens_embedding(window, dim, delay).points
    diagrams = compute_persistence(points, maxdim=1)
    return diagrams[0], diagrams[1]


def test_extractor_primary_secondary_and_exploratory_match_direct_oracles() -> None:
    """Given a deterministic oscillating return series and a small all-tier config.
    When the extractor emits rows and the row ending at index 30 is rebuilt directly
    from Takens, persistence, vectorization, distance and image primitives.
    Then every raw, normalized, derivative, z-score and exploratory value matches the
    direct oracle exactly, and the first-row derivative is NaN.
    """
    values = _oscillating_returns(35)
    dates = pd.bdate_range("2024-01-02", periods=len(values))
    config = _small_config(
        window=20,
        betti_grid=BETTI_GRID,
        normalization_window=5,
        normalization_min_periods=3,
        feature_tiers=("primary", "secondary", "exploratory"),
    )

    result = extract_topological_features(values, config=config, timestamps=dates)
    frame = result.to_frame()

    assert tuple(result.columns[:4]) == PRIMARY_FEATURE_COLUMNS
    assert len(frame) == len(values) - config.window + 1
    assert result.index.equals(pd.DatetimeIndex(dates[config.window - 1 :]))

    window = values[11:31]
    h0, h1 = _diagrams(window)
    h0_norms = landscape_norms(h0)  # type: ignore[arg-type]
    h1_norms = landscape_norms(h1)  # type: ignore[arg-type]
    h0_betti = betti_summary(h0, config.betti_grid)  # type: ignore[arg-type]
    h1_betti = betti_summary(h1, config.betti_grid)  # type: ignore[arg-type]
    h0_desc = diagram_descriptors(h0)  # type: ignore[arg-type]
    h1_desc = diagram_descriptors(h1)  # type: ignore[arg-type]

    row = frame.loc[dates[30]]
    assert row["window_valid"] == 1.0
    assert row["has_previous"] == 1.0
    assert row["derivative_valid"] == 1.0
    assert row["window_normalization_applied"] == 1.0
    assert row["h1_truncated"] == 0.0
    assert row["h1_landscape_l1_norm"] == h1_norms.l1
    assert row["h1_landscape_l2_norm"] == h1_norms.l2
    assert row["h1_landscape_linf_norm"] == h1_norms.linf
    assert row["h0_landscape_l1_norm"] == h0_norms.l1
    assert row["h0_landscape_l2_norm"] == h0_norms.l2
    assert row["h0_landscape_linf_norm"] == h0_norms.linf
    assert row["h0_persistence_entropy"] == persistence_entropy(h0)  # type: ignore[arg-type]
    assert row["h1_persistence_entropy"] == persistence_entropy(h1)  # type: ignore[arg-type]
    assert row["h0_betti_integral"] == h0_betti.integral
    assert row["h0_betti_mean"] == h0_betti.mean
    assert row["h0_betti_max"] == h0_betti.max
    assert row["h1_betti_integral"] == h1_betti.integral
    assert row["h1_betti_mean"] == h1_betti.mean
    assert row["h1_betti_max"] == h1_betti.max
    assert row["h0_bar_count"] == float(h0_desc.count)
    assert row["h1_bar_count"] == float(h1_desc.count)
    assert row["h0_total_persistence"] == h0_desc.total_persistence
    assert row["h1_total_persistence"] == h1_desc.total_persistence
    assert row["h0_max_persistence"] == h0_desc.max_persistence
    assert row["h1_max_persistence"] == h1_desc.max_persistence
    assert row["h0_inv"] == h0_desc.inv
    assert row["h1_inv"] == h1_desc.inv

    mean = float(np.mean(window))
    std = float(np.std(window, ddof=0))
    normalized_window = (window - mean) / std
    h0_normalized, h1_normalized = _diagrams(normalized_window)
    h0_norm_l2 = landscape_norms(h0_normalized).l2  # type: ignore[arg-type]
    h1_norm_l2 = landscape_norms(h1_normalized).l2  # type: ignore[arg-type]
    assert row["h0_landscape_l2_norm_window_normalized"] == h0_norm_l2
    assert row["h1_landscape_l2_norm_window_normalized"] == h1_norm_l2
    assert row["h0_landscape_l2_normalized_fraction"] == pytest.approx(
        h0_norm_l2 / (h0_norms.l2 + h0_norm_l2), rel=0.0, abs=EXACT_ORACLE_ABS_TOL
    )
    assert row["h1_landscape_l2_normalized_fraction"] == pytest.approx(
        h1_norm_l2 / (h1_norms.l2 + h1_norm_l2), rel=0.0, abs=EXACT_ORACLE_ABS_TOL
    )

    image = persistence_image(
        h1, resolution=8, sigma=0.1, weighting="linear", x_range=(0.0, 1.0), y_range=(0.0, 1.0)
    )
    assert row["h1_persistence_image_sum"] == pytest.approx(
        float(np.sum(image)), abs=EXACT_ORACLE_ABS_TOL
    )
    assert row["h1_persistence_image_l2_norm"] == pytest.approx(
        float(np.sqrt(np.sum(image * image))), abs=EXACT_ORACLE_ABS_TOL
    )
    assert row["h1_persistence_image_max"] == float(np.max(image))

    previous_window = values[10:30]
    _, previous_h1 = _diagrams(previous_window)
    _, previous_h1_norm = _diagrams(
        (previous_window - np.mean(previous_window)) / np.std(previous_window, ddof=0)
    )
    derivative_row = frame.loc[dates[30]]
    assert derivative_row["derivative_valid"] == 1.0
    assert derivative_row["h1_wasserstein2_prev"] == wasserstein_distance(
        previous_h1,
        h1,
        p=2.0,  # type: ignore[arg-type]
    )
    assert derivative_row["h1_wasserstein1_prev"] == wasserstein_distance(
        previous_h1,
        h1,
        p=1.0,  # type: ignore[arg-type]
    )
    assert derivative_row["h1_bottleneck_prev"] == bottleneck_distance(
        previous_h1,
        h1,  # type: ignore[arg-type]
    )
    assert derivative_row["h1_landscape2_distance_prev"] == landscape_distance(
        previous_h1,
        h1,
        p=2.0,  # type: ignore[arg-type]
    )
    assert derivative_row["h1_betti1_distance_prev"] == betti_distance(
        previous_h1,
        h1,
        p=1.0,  # type: ignore[arg-type]
    )
    assert derivative_row["h1_entropy_distance_prev"] == entropy_distance(
        previous_h1,
        h1,  # type: ignore[arg-type]
    )
    assert derivative_row["h1_wasserstein2_prev_window_normalized"] == wasserstein_distance(
        previous_h1_norm,
        h1_normalized,
        p=2.0,  # type: ignore[arg-type]
    )

    assert frame["window_valid"].tolist() == [1.0] * len(frame)
    assert frame["derivative_valid"].tolist() == [0.0] + [1.0] * (len(frame) - 1)
    assert frame["window_normalization_applied"].tolist() == [1.0] * len(frame)
    assert frame["h1_truncated"].tolist() == [0.0] * len(frame)
    first = frame.iloc[0]
    for column in (
        "h1_wasserstein2_prev",
        "h1_wasserstein1_prev",
        "h1_bottleneck_prev",
        "h1_landscape2_distance_prev",
        "h1_betti1_distance_prev",
        "h1_entropy_distance_prev",
        "h1_wasserstein2_prev_window_normalized",
    ):
        assert np.isnan(first[column]), column

    raw_l2 = frame["h1_landscape_l2_norm"].to_numpy(dtype=float)
    raw_derivative = frame["h1_wasserstein2_prev"].to_numpy(dtype=float)
    z_l2 = trailing_robust_z(raw_l2, lookback=5, min_periods=3)
    z_derivative = trailing_robust_z(raw_derivative, lookback=5, min_periods=3)
    assert frame["h1_landscape_l2_norm_z"].to_numpy(dtype=float).tobytes() == z_l2.tobytes()
    assert frame["h1_wasserstein2_prev_z"].to_numpy(dtype=float).tobytes() == (
        z_derivative.tobytes()
    )


def test_scaled_derivative_oracle_and_identical_windows_yield_zero() -> None:
    """Given disjoint windows with stride equal to window, a loop block and a constant block.
    When the loop block is scaled by 2 and when the same loop block is repeated consecutively.
    Then derivative distances scale linearly with 2 (window-normalized features are
    scale-invariant) and identical consecutive windows produce exact zero derivatives.
    """
    block_length = 20
    constant_block = np.full(block_length, 0.001, dtype=float)
    loop_block = _oscillating_returns(block_length)
    config = _small_config(
        window=block_length,
        stride=block_length,
        normalization_window=5,
        normalization_min_periods=1,
        feature_tiers=("primary", "secondary"),
    )

    base = extract_topological_features(np.concatenate([constant_block, loop_block]), config=config)
    scaled = extract_topological_features(
        np.concatenate([constant_block, 2.0 * loop_block]), config=config
    )
    repeated = extract_topological_features(np.concatenate([loop_block, loop_block]), config=config)

    assert list(base.index) == [block_length - 1, 2 * block_length - 1]
    base_frame = base.to_frame()
    scaled_frame = scaled.to_frame()
    repeated_frame = repeated.to_frame()

    assert base_frame.iloc[0]["derivative_valid"] == 0.0
    assert np.isnan(base_frame.iloc[0]["h1_wasserstein2_prev"])
    assert base_frame.iloc[1]["derivative_valid"] == 1.0
    base_distance = base_frame.iloc[1]["h1_wasserstein2_prev"]
    assert base_distance > 0.0
    assert scaled_frame.iloc[1]["h1_wasserstein2_prev"] == pytest.approx(
        2.0 * base_distance, rel=0.0, abs=EXACT_ORACLE_ABS_TOL
    )
    assert base_frame.iloc[1]["h1_landscape_l2_norm"] > 0.0
    assert scaled_frame.iloc[1]["h1_landscape_l2_norm"] == pytest.approx(
        (2.0**1.5) * base_frame.iloc[1]["h1_landscape_l2_norm"],
        rel=SCALE_ORACLE_REL_TOL,
        abs=0.0,
    )
    assert scaled_frame.iloc[1]["h1_landscape_l2_norm_window_normalized"] == pytest.approx(
        base_frame.iloc[1]["h1_landscape_l2_norm_window_normalized"],
        rel=SCALE_ORACLE_REL_TOL,
        abs=0.0,
    )
    assert scaled_frame.iloc[1]["h1_wasserstein2_prev_window_normalized"] == pytest.approx(
        base_frame.iloc[1]["h1_wasserstein2_prev_window_normalized"],
        rel=SCALE_ORACLE_REL_TOL,
        abs=0.0,
    )
    assert base_frame.iloc[0]["window_normalization_applied"] == 0.0
    assert base_frame.iloc[1]["window_normalization_applied"] == 1.0

    repeated_second = repeated_frame.iloc[1]
    assert repeated_second["derivative_valid"] == 1.0
    for column in (
        "h1_wasserstein2_prev",
        "h1_wasserstein1_prev",
        "h1_bottleneck_prev",
        "h1_landscape2_distance_prev",
        "h1_betti1_distance_prev",
        "h1_entropy_distance_prev",
        "h1_wasserstein2_prev_window_normalized",
    ):
        assert repeated_second[column] == 0.0, column


def test_degenerate_constant_nan_and_short_windows_are_consistent() -> None:
    """Given constant returns, all-NaN returns, an embedding-short window and a series
    shorter than the window.
    When topological features are extracted.
    Then constant windows give valid empty-H1 zeros with NaN z-scores, NaN windows give
    all-NaN feature rows with clear masks, embedding-short windows give NaN rows, and a
    short series yields an empty result with the configured columns.
    """
    config = _small_config(
        window=20,
        normalization_window=5,
        normalization_min_periods=3,
        feature_tiers=("primary", "secondary", "exploratory"),
    )
    constant = extract_topological_features(np.zeros(45, dtype=float), config=config)
    constant_frame = constant.to_frame()
    assert len(constant_frame) == 26
    assert constant_frame["window_valid"].tolist() == [1.0] * 26
    assert constant_frame["derivative_valid"].tolist() == [0.0] + [1.0] * 25
    assert constant_frame["has_previous"].tolist() == [0.0] + [1.0] * 25
    zero_columns = (
        "h0_landscape_l1_norm",
        "h0_landscape_l2_norm",
        "h0_landscape_linf_norm",
        "h1_landscape_l1_norm",
        "h1_landscape_l2_norm",
        "h1_landscape_linf_norm",
        "h0_persistence_entropy",
        "h1_persistence_entropy",
        "h0_betti_integral",
        "h0_betti_mean",
        "h0_betti_max",
        "h1_betti_integral",
        "h1_betti_mean",
        "h1_betti_max",
        "h0_bar_count",
        "h1_bar_count",
        "h0_total_persistence",
        "h0_max_persistence",
        "h1_total_persistence",
        "h1_max_persistence",
        "h0_inv",
        "h1_inv",
        "h0_landscape_l2_norm_window_normalized",
        "h1_landscape_l2_norm_window_normalized",
        "h1_persistence_image_sum",
        "h1_persistence_image_l2_norm",
        "h1_persistence_image_max",
        "h1_truncated",
    )
    assert (constant_frame[list(zero_columns)] == 0.0).all().all()
    assert constant_frame["h1_wasserstein2_prev"].iloc[1:].eq(0.0).all()
    assert np.isnan(constant_frame["h1_wasserstein2_prev"].iloc[0])
    assert constant_frame["h1_wasserstein2_prev_window_normalized"].iloc[1:].eq(0.0).all()
    assert np.isnan(constant_frame["h1_wasserstein2_prev_window_normalized"].iloc[0])
    assert constant_frame["window_normalization_applied"].eq(0.0).all()
    for column in (
        "h1_landscape_l2_norm_z",
        "h1_wasserstein2_prev_z",
        "h0_landscape_l2_normalized_fraction",
        "h1_landscape_l2_normalized_fraction",
    ):
        assert constant_frame[column].isna().all(), column

    all_nan = extract_topological_features(np.full(45, np.nan), config=config).to_frame()
    assert len(all_nan) == 26
    assert all_nan["window_valid"].eq(0.0).all()
    assert all_nan["derivative_valid"].eq(0.0).all()
    assert all_nan["window_normalization_applied"].eq(0.0).all()
    assert all_nan["h1_truncated"].eq(0.0).all()
    assert all_nan["has_previous"].tolist() == [0.0] + [1.0] * 25
    feature_columns = [column for column in all_nan.columns if column not in DIAGNOSTIC_COLUMNS]
    assert all_nan[feature_columns].isna().all().all()

    short_window_config = _small_config(
        window=4, dim=5, delay=1, normalization_window=3, normalization_min_periods=1
    )
    short = extract_topological_features(
        np.arange(12, dtype=float), config=short_window_config
    ).to_frame()
    assert len(short) == 9
    assert short["window_valid"].eq(0.0).all()
    assert short["derivative_valid"].eq(0.0).all()
    assert short.drop(columns=list(DIAGNOSTIC_COLUMNS)).isna().all().all()

    too_short_series = extract_topological_features(
        np.arange(10, dtype=float), config=_small_config(window=20)
    )
    expected_default_columns = tuple(
        entry["name"]
        for entry in feature_schema()["columns"]
        if entry["tier"] in ("primary", "secondary")
    )
    assert too_short_series.values.shape == (0, len(too_short_series.columns))
    assert too_short_series.to_frame().empty
    assert tuple(too_short_series.columns) == expected_default_columns


def test_mixed_nan_window_invalidates_rows_and_resets_derivative_to_nan() -> None:
    """Given a finite series with one NaN observation in the middle.
    When features are extracted with a ten-observation window.
    Then windows containing the NaN are invalid, the row after an invalid window has
    derivative_valid 0 and NaN derivative, and the following valid row resumes derivatives.
    """
    values = _oscillating_returns(50)
    values[25] = np.nan
    config = _small_config(window=10, normalization_window=5, normalization_min_periods=2)

    frame = extract_topological_features(values, config=config).to_frame()

    for end_index in (25, 26, 34):
        assert frame.loc[end_index, "window_valid"] == 0.0
        assert frame.loc[end_index, "derivative_valid"] == 0.0
        assert np.isnan(frame.loc[end_index, "h1_wasserstein2_prev"])
    assert frame.loc[24, "window_valid"] == 1.0
    assert frame.loc[24, "derivative_valid"] == 1.0
    assert np.isfinite(frame.loc[24, "h1_wasserstein2_prev"])
    assert frame.loc[35, "window_valid"] == 1.0
    assert frame.loc[35, "derivative_valid"] == 0.0
    assert np.isnan(frame.loc[35, "h1_wasserstein2_prev"])
    assert frame.loc[36, "window_valid"] == 1.0
    assert frame.loc[36, "derivative_valid"] == 1.0
    assert np.isfinite(frame.loc[36, "h1_wasserstein2_prev"])


def test_feature_tier_selection_controls_result_columns() -> None:
    """Given identical inputs and configs selecting primary only, default tiers and all tiers.
    When the three extractions are compared.
    Then each result exposes exactly the schema columns for its selected tiers, default
    omits exploratory columns, and shared primary columns are bit-identical.
    """
    values = _oscillating_returns(30)
    primary = extract_topological_features(
        values, config=_small_config(window=12, feature_tiers=("primary",))
    )
    default = extract_topological_features(values, config=_small_config(window=12))
    all_tiers = extract_topological_features(
        values,
        config=_small_config(window=12, feature_tiers=("primary", "secondary", "exploratory")),
    )

    assert tuple(primary.columns) == PRIMARY_FEATURE_COLUMNS
    assert "h1_persistence_image_sum" not in default.columns
    assert "h1_persistence_image_sum" in all_tiers.columns
    assert "h1_landscape_l1_norm" in default.columns
    assert len(all_tiers.columns) == len(feature_schema()["columns"])
    assert (
        primary.to_frame()[list(PRIMARY_FEATURE_COLUMNS)].to_numpy(dtype=float).tobytes()
        == all_tiers.to_frame()[list(PRIMARY_FEATURE_COLUMNS)].to_numpy(dtype=float).tobytes()
    )


def test_schema_exact_primary_set_tiers_aliases_and_tracked_artifact(tmp_path: Path) -> None:
    """Given the frozen feature schema and the tracked report artifact.
    When the exact primary tuple, aliases, version, metadata fields and canonical JSON
    serialization are inspected.
    Then the primary set is exactly the four public columns, derivative aliases map to
    the ANALYSIS_PLAN names, all required schema fields are present, and the artifact
    equals the generated schema byte-for-byte.
    """
    schema = feature_schema()
    path = ROOT / "reports" / "phase1_feature_schema.json"

    assert path.is_file()
    assert FEATURE_SCHEMA_VERSION == "1.1.0"
    assert schema["schema_version"] == FEATURE_SCHEMA_VERSION
    assert schema["protocol_version"] == "1.0.1"
    assert tuple(PRIMARY_FEATURE_COLUMNS) == (
        "h1_landscape_l2_norm",
        "h1_landscape_l2_norm_z",
        "h1_wasserstein2_prev",
        "h1_wasserstein2_prev_z",
    )
    columns = schema["columns"]
    column_count = len(columns)
    by_name = {entry["name"]: entry for entry in columns}
    assert len(by_name) == len(columns)
    primary_names = tuple(entry["name"] for entry in columns if entry["tier"] == "primary")
    assert primary_names == PRIMARY_FEATURE_COLUMNS
    assert {entry["tier"] for entry in columns} <= {
        "primary",
        "secondary",
        "exploratory",
    }
    assert {entry["tier"] for entry in columns} == {
        "primary",
        "secondary",
        "exploratory",
    }
    required_entry_keys = {
        "name",
        "dtype",
        "tier",
        "formula_id",
        "definition",
        "window_rule",
        "warmup_rule",
        "staleness_rule",
        "nan_policy",
        "units",
        "target",
    }
    for entry in columns:
        assert required_entry_keys <= set(entry), entry["name"]
        assert entry["dtype"] == "float64"
        assert isinstance(entry["formula_id"], str) and entry["formula_id"]
        for key in (
            "definition",
            "window_rule",
            "warmup_rule",
            "staleness_rule",
            "nan_policy",
            "units",
            "target",
        ):
            assert isinstance(entry[key], str) and entry[key], (entry["name"], key)
    assert schema["name_aliases"]["h1_homological_derivative_z"] == "h1_wasserstein2_prev_z"
    assert schema["name_aliases"]["h1_homological_derivative"] == "h1_wasserstein2_prev"
    assert by_name["h1_wasserstein2_prev_z"]["analysis_plan_alias"] == (
        "h1_homological_derivative_z"
    )
    assert by_name["h1_wasserstein2_prev"]["analysis_plan_alias"] == ("h1_homological_derivative")
    for name in ("h1_landscape_l2_norm_z", "h1_wasserstein2_prev_z"):
        window_rule = str(by_name[name]["window_rule"]).lower()
        assert "trading-day" in window_rule
        assert "config.stride" in window_rule
    assert "config.stride" in str(by_name["h1_wasserstein2_prev"]["window_rule"])
    assert tuple(schema["feature_order"]) == tuple(entry["name"] for entry in columns)

    canonical = json.dumps(schema, indent=2) + "\n"
    assert path.read_text(encoding="utf-8") == canonical
    scratch = tmp_path / "schema.json"
    assert export_feature_schema(scratch) == scratch
    assert scratch.read_text(encoding="utf-8") == canonical

    schema["columns"].clear()
    schema["name_aliases"]["h1_homological_derivative_z"] = "mutated"
    fresh = feature_schema()
    assert len(fresh["columns"]) == column_count
    assert fresh["name_aliases"]["h1_homological_derivative_z"] == "h1_wasserstein2_prev_z"


def test_all_features_pass_truncation_and_future_poisoning_causality() -> None:
    """Given a deterministic return series and three cutoff indices.
    When full extraction is compared with extraction on a truncated series, on a future
    NaN-poisoned series and on a future extreme-poisoned series.
    Then every output row ending at or before each cutoff is bit-identical for all
    primary, secondary and exploratory columns, and a single change at t+1 leaves row t
    unchanged.
    """
    values = _oscillating_returns(45) + 0.0005
    dates = pd.bdate_range("2025-01-02", periods=len(values))
    config = _small_config(
        window=12,
        stride=1,
        normalization_window=5,
        normalization_min_periods=2,
        feature_tiers=("primary", "secondary", "exploratory"),
    )
    baseline = extract_topological_features(values, config=config, timestamps=dates)
    assert len(baseline.columns) == len(feature_schema()["columns"])

    for cutoff in (20, 30, 38):
        cutoff_date = dates[cutoff]
        prefix_mask = baseline.index <= cutoff_date
        expected = baseline.values[prefix_mask]
        expected_index = baseline.index[prefix_mask]
        assert len(expected) > 0

        truncated = extract_topological_features(
            values[: cutoff + 1],
            config=config,
            timestamps=dates[: cutoff + 1],
        )
        assert truncated.index.equals(expected_index)
        assert truncated.values.tobytes() == expected.tobytes()

        for poison in (np.nan, 1e6):
            poisoned = values.copy()
            if np.isnan(poison):
                poisoned[cutoff + 1 :] = np.nan
            else:
                tail = np.arange(len(poisoned) - cutoff - 1)
                poisoned[cutoff + 1 :] = np.where(tail % 2 == 0, poison, -poison)
            result = extract_topological_features(poisoned, config=config, timestamps=dates)
            prefix = result.values[result.index <= cutoff_date]
            assert result.index[result.index <= cutoff_date].equals(expected_index)
            assert prefix.tobytes() == expected.tobytes()

    changed_next = values.copy()
    changed_next[26] = 1e6
    result = extract_topological_features(changed_next, config=config, timestamps=dates)
    baseline_prefix = baseline.values[baseline.index <= dates[25]]
    changed_prefix = result.values[result.index <= dates[25]]
    assert changed_prefix.tobytes() == baseline_prefix.tobytes()
    assert not np.array_equal(
        result.values[result.index == dates[26]], baseline.values[baseline.index == dates[26]]
    )


def test_determinism_read_only_result_and_input_non_mutation() -> None:
    """Given a deterministic input array and timestamps.
    When extraction is repeated with equal configs and the returned frame is mutated.
    Then both extractions are bit-identical, inputs are unmodified, result values are
    read-only and the frame is an isolated copy.
    """
    values = _oscillating_returns(35)
    original_values = values.copy()
    dates = pd.bdate_range("2025-02-03", periods=len(values))
    config = _small_config(
        window=12,
        normalization_window=5,
        normalization_min_periods=2,
        feature_tiers=("primary", "secondary", "exploratory"),
    )

    first = extract_topological_features(values, config=config, timestamps=dates)
    second = extract_topological_features(values, config=config, timestamps=dates)

    assert first.columns == second.columns
    assert first.index.equals(second.index)
    assert first.values.tobytes() == second.values.tobytes()
    assert first.values.flags.writeable is False
    with pytest.raises(ValueError):
        first.values[0, 0] = 1.0
    assert values.tobytes() == original_values.tobytes()
    assert np.array_equal(values, original_values, equal_nan=True)

    frame = first.to_frame()
    assert list(frame.columns) == list(first.columns)
    frame.iloc[0, 0] = 12345.0
    fresh_frame = first.to_frame()
    assert fresh_frame.iloc[0, 0] != 12345.0 or np.isnan(fresh_frame.iloc[0, 0])
    assert first.to_frame().equals(second.to_frame())
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.window = 13  # type: ignore[misc]


def test_homology_dimensions_is_strictly_h0_h1() -> None:
    """Given configs requesting only H0 or including H2 alongside H0/H1.
    When TopologicalFeatureConfig is constructed.
    Then any homology_dimensions other than exactly (0, 1) raises ValueError naming
    the supported contract, while the frozen (0, 1) configuration is accepted.
    """
    invalid_dims = (
        {"homology_dimensions": (0,)},
        {"homology_dimensions": (0, 1, 2), "maxdim": 2},
        {"homology_dimensions": (0, 2), "maxdim": 2},
    )
    for overrides in invalid_dims:
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            _small_config(**overrides)

    valid = TopologicalFeatureConfig(homology_dimensions=(0, 1))
    assert valid.homology_dimensions == (0, 1)
    assert valid.maxdim == 1


def test_stride_normalization_uses_daily_trading_day_window_and_alignment() -> None:
    """Given deterministic daily returns and ts business-day timestamps for strides 5 and 10.
    When features are extracted with a 252 trading-day normalization window and full
    min_periods, and compared with a direct daily-grid Takens/persistence/oracle series.
    Then emitted timestamps follow window-1 + k*stride, raw features align to daily windows,
    raw derivatives compare each emitted window with t - stride, both z-scores equal the
    252-daily-observation trailing robust z oracle, and low-warm-up rows are NaN.
    """
    window = 20
    normalization_window = 252
    values = _varying_returns(330)
    dates = pd.bdate_range("2025-04-01", periods=len(values))

    daily_h1: list[object] = []
    daily_l2: list[float] = []
    for end_index in range(window - 1, len(values)):
        current_window = values[end_index - window + 1 : end_index + 1]
        _, h1 = _diagrams(current_window)
        daily_h1.append(h1)
        daily_l2.append(landscape_norms(h1).l2)  # type: ignore[arg-type]
    daily_l2_array = np.array(daily_l2, dtype=float)

    for stride in (5, 10):
        config = _small_config(
            window=window,
            stride=stride,
            normalization_window=normalization_window,
            normalization_min_periods=normalization_window,
            feature_tiers=("primary",),
        )
        result = extract_topological_features(values, config=config, timestamps=dates)
        frame = result.to_frame()
        positions = np.arange(0, len(daily_h1), stride)

        assert result.index.equals(pd.DatetimeIndex(dates[window - 1 :: stride]))
        assert len(frame) == len(positions)
        assert tuple(result.columns) == PRIMARY_FEATURE_COLUMNS
        assert (
            frame["h1_landscape_l2_norm"].to_numpy(dtype=float).tobytes()
            == daily_l2_array[positions].tobytes()
        )

        daily_derivative = np.full(len(daily_h1), np.nan, dtype=float)
        for position in range(stride, len(daily_h1)):
            daily_derivative[position] = wasserstein_distance(
                daily_h1[position - stride],  # type: ignore[arg-type]
                daily_h1[position],  # type: ignore[arg-type]
                p=2.0,
            )
        actual_derivative = frame["h1_wasserstein2_prev"].to_numpy(dtype=float)
        expected_derivative = daily_derivative[positions]
        assert np.isnan(actual_derivative[0])
        assert np.isnan(expected_derivative[0])
        assert actual_derivative[1:].tobytes() == expected_derivative[1:].tobytes()

        expected_z_l2 = trailing_robust_z(
            daily_l2_array,
            lookback=normalization_window,
            min_periods=normalization_window,
        )
        expected_z_derivative = trailing_robust_z(
            daily_derivative,
            lookback=normalization_window,
            min_periods=normalization_window,
        )
        actual_z_l2 = frame["h1_landscape_l2_norm_z"].to_numpy(dtype=float)
        actual_z_derivative = frame["h1_wasserstein2_prev_z"].to_numpy(dtype=float)
        assert np.isnan(actual_z_l2[0])
        assert actual_z_l2.tobytes() == expected_z_l2[positions].tobytes()
        assert actual_z_derivative.tobytes() == expected_z_derivative[positions].tobytes()
        assert np.isfinite(actual_z_l2).any()
        assert np.isfinite(actual_z_derivative).any()


def test_stride_5_and_10_pass_truncation_and_future_poisoning_causality() -> None:
    """Given deterministic returns, business-day timestamps and stride 5 and 10 configs.
    When full extraction is compared with truncation and with future NaN/extreme poisoning
    at two cutoff dates for each stride.
    Then all emitted rows at or before each cutoff are bit-identical across every primary,
    secondary and exploratory column, preserving strict causality under striding.
    """
    values = _varying_returns(70)
    dates = pd.bdate_range("2025-03-03", periods=len(values))

    for stride in (5, 10):
        config = _small_config(
            window=12,
            stride=stride,
            normalization_window=20,
            normalization_min_periods=5,
            feature_tiers=("primary", "secondary", "exploratory"),
        )
        baseline = extract_topological_features(values, config=config, timestamps=dates)
        assert len(baseline.index) > 0

        for cutoff in (40, 55):
            cutoff_date = dates[cutoff]
            prefix_mask = baseline.index <= cutoff_date
            expected_index = baseline.index[prefix_mask]
            expected_values = baseline.values[prefix_mask]
            assert len(expected_index) > 0

            truncated = extract_topological_features(
                values[: cutoff + 1],
                config=config,
                timestamps=dates[: cutoff + 1],
            )
            assert truncated.index.equals(expected_index)
            assert truncated.values.tobytes() == expected_values.tobytes()

            for poison in (np.nan, 1e6):
                poisoned = values.copy()
                if np.isnan(poison):
                    poisoned[cutoff + 1 :] = np.nan
                else:
                    tail = np.arange(len(poisoned) - cutoff - 1)
                    poisoned[cutoff + 1 :] = np.where(tail % 2 == 0, poison, -poison)
                result = extract_topological_features(poisoned, config=config, timestamps=dates)
                result_prefix_mask = result.index <= cutoff_date
                assert result.index[result_prefix_mask].equals(expected_index)
                assert result.values[result_prefix_mask].tobytes() == expected_values.tobytes()


def test_invalid_config_and_inputs_raise_clear_value_errors() -> None:
    """Given invalid extractor configs, non-1D/non-numeric/non-finite values and invalid timestamps.
    When configs are constructed or extraction is invoked.
    Then each case raises ValueError naming the invalid field or condition.
    """
    invalid_configs = (
        {"window": 0},
        {"stride": 0},
        {"dim": 0},
        {"delay": 0},
        {"maxdim": -1},
        {"maxdim": 0},
        {"homology_dimensions": (1,)},
        {"homology_dimensions": (1, 0)},
        {"homology_dimensions": (0, 2)},
        {"normalization_window": 0},
        {"normalization_min_periods": 0},
        {"normalization_min_periods": 6},
        {"feature_tiers": ()},
        {"feature_tiers": ("unknown",)},
        {"betti_grid": (0.0,)},
        {"betti_grid": (0.0, 0.0)},
        {"betti_grid": (0.0, np.inf)},
    )
    for overrides in invalid_configs:
        with pytest.raises(ValueError):
            _small_config(**overrides)

    extractor = TopologicalFeatureExtractor(_small_config())
    with pytest.raises(ValueError, match="1D"):
        extractor.extract(np.ones((4, 3)))
    with pytest.raises(ValueError, match="real numeric"):
        extractor.extract(np.array(["a", "b"]))
    with pytest.raises(ValueError, match="real numeric"):
        extractor.extract(np.array([True, False, True]))
    with pytest.raises(ValueError, match="infinite"):
        extractor.extract(np.array([0.0, np.inf, 0.0]))
    valid = _oscillating_returns(15)
    with pytest.raises(ValueError, match="length"):
        extractor.extract(valid, timestamps=np.arange(3))
    with pytest.raises(ValueError, match="1D"):
        extractor.extract(valid, timestamps=np.arange(15).reshape(3, 5))
    bad_timestamps = np.arange(15).astype(object)
    bad_timestamps[14] = None
    with pytest.raises(ValueError, match="null"):
        extractor.extract(valid, timestamps=bad_timestamps)


def test_small_synthetic_extraction_completes_within_budget() -> None:
    """Given a deterministic 60-observation synthetic return series.
    When the full primary and secondary battery is extracted at stride 1.
    Then extraction completes within the generous synthetic-run budget and produces
    finite raw primary values and derivative values.
    """
    values = _oscillating_returns(60)
    config = _small_config(
        window=15,
        stride=1,
        normalization_window=5,
        normalization_min_periods=2,
        feature_tiers=("primary", "secondary"),
    )

    start = time.perf_counter()
    result = extract_topological_features(values, config=config)
    elapsed = time.perf_counter() - start
    frame = result.to_frame()

    assert elapsed < SYNTHETIC_RUN_BUDGET_SECONDS, f"extraction took {elapsed:.3f}s"
    assert len(frame) == 46
    assert frame["window_valid"].eq(1.0).all()
    assert np.isfinite(frame["h1_landscape_l2_norm"]).all()
    assert frame["h1_wasserstein2_prev"].iloc[1:].notna().all()
