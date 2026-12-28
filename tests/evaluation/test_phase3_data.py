"""Feature: Phase 3 frozen input alignment, feature-space contract and design gates.

Covers the frozen baseline/primary TDA column space, exact date/fold alignment
with the Phase 2 artifacts, identical masks, excluded pre-test rows, fold and
event counts, and strict mismatch rejection.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tda_engine.data.splits import WalkForwardSplit
from tda_engine.evaluation.phase3 import (
    B_VOL_COLUMNS,
    BASELINE_COLUMNS,
    EXPECTED_EVENT_COUNTS_BY_FOLD,
    EXPECTED_EVENTS,
    EXPECTED_FOLD_COUNT,
    EXPECTED_LOCKED_ROWS,
    EXPECTED_VALID_ROWS,
    EXPECTED_ZERO_EVENT_FOLDS,
    PRIMARY_AUGMENTED_COLUMNS,
    PRIMARY_TDA_FEATURES,
    validate_design,
)
from tda_engine.io.phase3 import load_phase3_inputs

ROOT = Path(__file__).resolve().parents[2]


def _small_splitter() -> WalkForwardSplit:
    return WalkForwardSplit(
        train_years=1,
        test_months=6,
        embargo_days=5,
        horizon_days=5,
        expanding=True,
        min_train_days=100,
    )


def _synthetic_design(
    length: int = 620,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, WalkForwardSplit]:
    rng = np.random.default_rng(20261228)
    dates = pd.bdate_range("2018-01-01", periods=length)
    features = pd.DataFrame(index=dates)
    for column in PRIMARY_AUGMENTED_COLUMNS:
        features[column] = rng.normal(size=length)
    features.index.name = "date"
    logits = -1.4 + 0.8 * features["rv20"] + 0.4 * features["h1_landscape_l2_norm_z"]
    labels = pd.Series(
        (rng.random(length) < 1.0 / (1.0 + np.exp(-logits))).astype(float),
        index=dates,
        name="label",
    )
    labels.iloc[-5:] = np.nan
    splitter = _small_splitter()
    folds = list(splitter.split(dates))
    locked = np.zeros(length, dtype=bool)
    for fold in folds:
        locked[fold.test_idx] = True
    features["is_locked_test_row"] = locked
    features["mask_B"] = True
    features["mask_T_primary"] = True
    features["mask_B_T_primary"] = True
    fold_params = pd.DataFrame(
        [
            {
                "fold": fold.fold,
                "train_start": fold.train_start,
                "train_end": fold.train_end,
                "test_start": fold.test_start,
                "test_end": fold.test_end,
                "train_rows": fold.n_train,
                "test_rows": fold.n_test,
            }
            for fold in folds
        ]
    )
    return features, labels, fold_params, splitter


def test_phase3_feature_space_matches_frozen_protocol() -> None:
    """Given the frozen Phase 3 feature-space constants.
    When the baseline and augmented column tuples are inspected.
    Then they contain exactly the 7 baseline columns plus the 2 primary z TDA
    columns, with no raw, earnings, H2 or persistence-image features.
    """
    assert BASELINE_COLUMNS == (
        "rv20",
        "rv60",
        "vix_log",
        "corr_mean_60",
        "corr_eig1_60",
        "csd_ar1_60",
        "csd_var_60",
    )
    assert PRIMARY_TDA_FEATURES == (
        "h1_landscape_l2_norm_z",
        "h1_wasserstein2_prev_z",
    )
    assert B_VOL_COLUMNS == ("rv20", "rv60", "vix_log")
    assert PRIMARY_AUGMENTED_COLUMNS == (*BASELINE_COLUMNS, *PRIMARY_TDA_FEATURES)
    assert "h1_homological_derivative_z" not in PRIMARY_AUGMENTED_COLUMNS
    for forbidden in (
        "h1_landscape_l2_norm",
        "h1_wasserstein2_prev",
        "earnings_density_20d",
        "earnings_count_1d",
        "corr_eig1_60_std",
    ):
        assert forbidden not in PRIMARY_AUGMENTED_COLUMNS


def test_validate_design_synthetic_alignment_masks_and_fold_counts() -> None:
    """Given a synthetic date-aligned panel with locked test rows and a small splitter.
    When validate_design is called with strict=False.
    Then fold boundaries, locked/pre-test counts, valid labels, events and
    identical masks are computed consistently from the splitter.
    """
    features, labels, fold_params, splitter = _synthetic_design()
    summary = validate_design(features, labels, fold_params, splitter=splitter, strict=False)

    folds = list(splitter.split(features.index))
    locked = features["is_locked_test_row"].to_numpy(dtype=bool)
    assert summary["fold_count"] == len(folds)
    assert summary["locked_rows"] == int(locked.sum())
    assert summary["pre_test_rows"] == int((~locked).sum())
    assert summary["valid_label_rows"] == int(labels.loc[locked].notna().sum())
    assert summary["missing_label_rows"] == int(labels.loc[locked].isna().sum())
    assert summary["events"] == int((labels.loc[locked] == 1).sum())
    assert summary["masks_identical_locked"] is True
    assert summary["min_gap_sessions"] >= splitter.horizon_days + splitter.embargo_days

    fold_table = summary["fold_table"]
    expected_columns = {
        "fold",
        "test_start",
        "test_end",
        "test_rows",
        "locked_rows",
        "valid_label_rows",
        "n_events",
        "n_non_events",
        "event_rate",
        "single_class",
        "eligible",
    }
    assert expected_columns.issubset(fold_table.columns)
    assert int(fold_table["valid_label_rows"].sum()) == summary["valid_label_rows"]
    assert int(fold_table["n_events"].sum()) == summary["events"]
    eligible = fold_table["n_events"].gt(0) & fold_table["n_non_events"].gt(0)
    assert fold_table["eligible"].tolist() == eligible.tolist()


def test_validate_design_rejects_mask_mismatch_and_unsorted_dates() -> None:
    """Given a synthetic design with a mismatched locked mask or unsorted dates.
    When validate_design is called.
    Then it raises ValueError instead of silently evaluating divergent masks.
    """
    features, labels, fold_params, splitter = _synthetic_design()
    tampered = features.copy()
    locked_index = tampered.index[tampered["is_locked_test_row"]][0]
    tampered.loc[locked_index, "mask_B_T_primary"] = False
    with pytest.raises(ValueError, match="mask"):
        validate_design(tampered, labels, fold_params, splitter=splitter, strict=False)

    unsorted = features.iloc[::-1].copy()
    with pytest.raises(ValueError, match="increasing"):
        validate_design(
            unsorted,
            labels,
            fold_params,
            splitter=splitter,
            strict=False,
        )


def test_validate_design_rejects_fold_parameter_mismatch() -> None:
    """Given a synthetic design whose fold parameter row disagrees with the splitter.
    When validate_design is called.
    Then it raises ValueError naming the fold mismatch.
    """
    features, labels, fold_params, splitter = _synthetic_design()
    tampered = fold_params.copy()
    tampered.loc[0, "test_rows"] = int(tampered.loc[0, "test_rows"]) + 1
    with pytest.raises(ValueError, match="fold"):
        validate_design(features, labels, tampered, splitter=splitter, strict=False)


@pytest.mark.integration
def test_committed_phase2_inputs_align_with_frozen_design() -> None:
    """Given the frozen Phase 2 market features, labels and fold parameters.
    When they are loaded and validated with the frozen design gate.
    Then dates align exactly, masks are identical and the expected 38 folds,
    4,772 locked rows, 4,752 valid labels, 486 events, 15 zero-event folds and
    23 eligible folds are reproduced.
    """
    manifest_path = ROOT / "reports" / "phase2_feature_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Phase 2 frozen artifacts are not present locally")
    try:
        inputs = load_phase3_inputs(ROOT)
    except FileNotFoundError:
        pytest.skip("Phase 2 frozen data files are not present locally")

    summary = validate_design(
        inputs.features,
        inputs.labels,
        inputs.fold_params,
        strict=True,
    )
    assert summary["fold_count"] == EXPECTED_FOLD_COUNT == 38
    assert summary["locked_rows"] == EXPECTED_LOCKED_ROWS == 4772
    assert summary["pre_test_rows"] == 1258
    assert summary["valid_label_rows"] == EXPECTED_VALID_ROWS == 4752
    assert summary["missing_label_rows"] == 20
    assert summary["events"] == EXPECTED_EVENTS == 486
    assert summary["masks_identical_locked"] is True
    assert tuple(summary["events_by_fold"]) == EXPECTED_EVENT_COUNTS_BY_FOLD
    assert summary["zero_event_folds"] == list(EXPECTED_ZERO_EVENT_FOLDS)
    assert len(summary["eligible_folds"]) == 23
    assert summary["min_gap_sessions"] == 41
    assert len(inputs.episodes) == 12
    assert inputs.features.index.equals(inputs.labels.index)
    assert inputs.features.index.is_monotonic_increasing
    assert not inputs.features.index.has_duplicates
