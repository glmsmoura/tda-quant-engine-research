"""Feature: Phase 3 pre-registered controls and surrogate TDA pipeline.

Covers frozen shuffled k-fold, label-permutation and surrogate control
constants and seeds, exact parity of the permuted walk-forward helper against
the frozen feature-set evaluation, train-only seed composition, control
pass/fail summaries, surrogate return construction for all four methods, and
fold-locked/causal surrogate TDA block reconstruction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from tda_engine.data.splits import Fold, WalkForwardSplit
from tda_engine.evaluation import phase3 as phase3_eval
from tda_engine.evaluation.controls import evaluate_feature_sets
from tda_engine.evaluation.phase3 import (
    BASELINE_COLUMNS,
    CONTROL_DELTA_LIMIT,
    PERMUTATION_BLOCK_LENGTH,
    PERMUTATION_MAX_PR_AUC_BT,
    PERMUTATION_MAX_ROC_AUC,
    PERMUTATION_SEEDS,
    PRIMARY_AUGMENTED_COLUMNS,
    PRIMARY_TDA_FEATURES,
    SHUFFLED_KFOLD_N_SPLITS,
    SHUFFLED_KFOLD_SEED,
    SURROGATE_BLOCK_LENGTH,
    SURROGATE_METHODS,
    SURROGATE_SEEDS,
    build_surrogate_returns,
    build_tda_block_from_returns,
    evaluate_permuted_walk_forward,
    evaluate_shuffled_control,
    summarize_permutation_control,
    summarize_surrogate_control,
)


def _synthetic_features_and_labels(
    length: int = 620, seed: int = 20261230
) -> tuple[pd.DataFrame, pd.Series, WalkForwardSplit]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=length)
    features = pd.DataFrame(index=dates)
    for column in PRIMARY_AUGMENTED_COLUMNS:
        features[column] = rng.normal(size=length)
    features.index.name = "date"
    logits = -1.5 + 0.7 * features["rv20"] + 0.3 * features["h1_landscape_l2_norm_z"]
    labels = pd.Series(
        (rng.random(length) < expit(logits)).astype(float),
        index=dates,
        name="label",
    )
    labels.iloc[-5:] = np.nan
    splitter = WalkForwardSplit(
        train_years=1,
        test_months=4,
        embargo_days=5,
        horizon_days=5,
        expanding=True,
        min_train_days=100,
    )
    return features, labels, splitter


def test_pre_registered_control_constants_and_seeds_are_fixed() -> None:
    """Given the frozen Phase 3 control constants.
    When they are inspected.
    Then the shuffled, permutation and surrogate split/seed grids match the
    architect-approved pre-execution plan.
    """
    assert SHUFFLED_KFOLD_N_SPLITS == 5
    assert SHUFFLED_KFOLD_SEED == 0
    assert PERMUTATION_BLOCK_LENGTH == 60
    assert PERMUTATION_SEEDS == tuple(range(20262219, 20262239))
    assert len(PERMUTATION_SEEDS) == 20
    assert SURROGATE_BLOCK_LENGTH == 60
    assert SURROGATE_METHODS == (
        "phase_randomized",
        "iaaft",
        "moving_block_bootstrap",
        "garch_t",
    )
    assert SURROGATE_SEEDS == {
        "phase_randomized": (20263219, 20263220, 20263221),
        "iaaft": (20264219, 20264220, 20264221),
        "moving_block_bootstrap": (20265219, 20265220, 20265221),
        "garch_t": (20266219, 20266220, 20266221),
    }
    assert sum(len(values) for values in SURROGATE_SEEDS.values()) == 12
    assert CONTROL_DELTA_LIMIT == 0.01
    assert PERMUTATION_MAX_PR_AUC_BT == 0.5
    assert PERMUTATION_MAX_ROC_AUC == 0.65


def test_evaluate_shuffled_control_rows_metrics_and_pass_flag() -> None:
    """Given locked synthetic rows and deterministic purged metrics.
    When the shuffled k-fold control is evaluated for B and B + T.
    Then both feature sets use identical rows and the pass flag requires
    shuffled augmented ROC-AUC and PR-AUC strictly above the purged values.
    """
    features, labels, _ = _synthetic_features_and_labels(length=320)
    valid = labels.notna()
    locked_features = features.loc[valid]
    locked_labels = labels.loc[valid]

    result = evaluate_shuffled_control(
        locked_features,
        locked_labels,
        purged_baseline_metrics={"average_precision": 0.1, "roc_auc": 0.5},
        purged_augmented_metrics={"average_precision": 0.1, "roc_auc": 0.5},
    )
    assert result["n_splits"] == 5
    assert result["seed"] == 0
    assert result["rows_baseline"] == result["rows_augmented"] == int(valid.sum())
    assert result["same_rows"] is True
    assert np.isfinite(result["shuffled_baseline"]["average_precision"])
    assert np.isfinite(result["shuffled_augmented"]["roc_auc"])
    assert result["delta_pr_auc"] == pytest.approx(
        result["shuffled_augmented"]["average_precision"]
        - result["shuffled_baseline"]["average_precision"]
    )
    expected_pass = (
        result["shuffled_augmented"]["average_precision"] > 0.1
        and result["shuffled_augmented"]["roc_auc"] > 0.5
    )
    assert result["pass"] is expected_pass

    inflated = evaluate_shuffled_control(
        locked_features,
        locked_labels,
        purged_baseline_metrics={"average_precision": 0.0, "roc_auc": 0.0},
        purged_augmented_metrics={"average_precision": 0.0, "roc_auc": 0.0},
    )
    assert inflated["pass"] is True


def test_evaluate_permuted_walk_forward_matches_unpermuted_with_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given an identity label permutation stand-in.
    When the permuted walk-forward helper is evaluated.
    Then its baseline and augmented pooled metrics exactly match the frozen
    feature-set comparison and each fold passes seed + fold id to the block
    permutation helper with block length 60.
    """
    features, labels, splitter = _synthetic_features_and_labels()
    reference = evaluate_feature_sets(
        features,
        labels,
        BASELINE_COLUMNS,
        PRIMARY_AUGMENTED_COLUMNS,
        model="logistic",
        splitter=splitter,
    )
    calls: list[tuple[int, int]] = []

    def identity_permutation(
        labels_series: pd.Series, *, block_length: int, seed: int
    ) -> pd.Series:
        calls.append((int(block_length), int(seed)))
        return labels_series.copy()

    monkeypatch.setattr(phase3_eval, "permute_labels_in_blocks", identity_permutation)
    result = evaluate_permuted_walk_forward(
        features,
        labels,
        splitter=splitter,
        permutation_seed=20262219,
        block_length=60,
    )
    expected_seeds = [20262219 + int(fold.fold) for fold in splitter.split(features.index)]
    assert [seed for _, seed in calls] == expected_seeds
    assert all(block_length == 60 for block_length, _ in calls)
    assert result["pr_auc_baseline"] == pytest.approx(
        reference.baseline.pooled_metrics["average_precision"]
    )
    assert result["pr_auc_augmented"] == pytest.approx(
        reference.augmented.pooled_metrics["average_precision"]
    )
    assert result["roc_auc_baseline"] == pytest.approx(reference.baseline.pooled_metrics["roc_auc"])
    assert result["roc_auc_augmented"] == pytest.approx(
        reference.augmented.pooled_metrics["roc_auc"]
    )
    assert result["delta_pr_auc"] == pytest.approx(reference.delta_pr_auc)
    assert result["rows"] == len(reference.augmented.predictions)


def test_summarize_permutation_control_threshold_boundaries() -> None:
    """Given fabricated permutation-run records at and beyond each threshold.
    When summarize_permutation_control is called.
    Then inclusive absolute/level limits determine the pass flag.
    """
    base = {
        "permutation_seed": 1,
        "block_length": 60,
        "rows": 100,
        "pr_auc_baseline": 0.11,
        "pr_auc_augmented": 0.12,
        "delta_pr_auc": 0.01,
        "roc_auc_baseline": 0.60,
        "roc_auc_augmented": 0.61,
        "delta_roc_auc": 0.01,
    }
    summary = summarize_permutation_control([base, {**base, "permutation_seed": 2}])
    assert summary["n_runs"] == 2
    assert summary["mean_delta_pr_auc"] == pytest.approx(0.01)
    assert summary["mean_abs_delta_pr_auc"] == pytest.approx(0.01)
    assert summary["pass"] is True

    negative_bias = summarize_permutation_control(
        [
            {**base, "delta_pr_auc": -0.02},
            {**base, "delta_pr_auc": -0.02, "permutation_seed": 2},
        ]
    )
    assert negative_bias["mean_delta_pr_auc"] == pytest.approx(-0.02)
    assert negative_bias["mean_abs_delta_pr_auc"] == pytest.approx(0.02)
    assert negative_bias["pass"] is False

    high_pr = summarize_permutation_control([{**base, "pr_auc_augmented": 0.51}])
    assert high_pr["pass"] is False
    high_roc = summarize_permutation_control([{**base, "roc_auc_baseline": 0.66}])
    assert high_roc["pass"] is False
    high_aug_roc = summarize_permutation_control([{**base, "roc_auc_augmented": 0.66}])
    assert high_aug_roc["pass"] is False


def test_summarize_surrogate_control_requires_complete_grid_and_limits() -> None:
    """Given complete and incomplete fabricated surrogate record grids.
    When summarize_surrogate_control is called.
    Then each method mean delta and the global mean must be <= 0.01, the fixed
    12-run grid must be complete and every run must match primary rows.
    """
    records: list[dict[str, object]] = []
    for method in SURROGATE_METHODS:
        for seed in SURROGATE_SEEDS[method]:
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    "pr_auc_baseline": 0.11,
                    "pr_auc_augmented": 0.115,
                    "delta_pr_auc": 0.005,
                    "roc_auc_baseline": 0.60,
                    "roc_auc_augmented": 0.605,
                    "delta_roc_auc": 0.005,
                    "rows_match_primary": True,
                }
            )
    summary = summarize_surrogate_control(records)
    assert summary["n_runs"] == 12
    assert summary["pass"] is True
    assert summary["global_mean_delta_pr_auc"] == pytest.approx(0.005)
    assert all(summary["per_method"][method]["n_runs"] == 3 for method in SURROGATE_METHODS)

    missing = summarize_surrogate_control(records[:-1])
    assert missing["pass"] is False

    mismatched = [dict(record) for record in records]
    mismatched[0]["rows_match_primary"] = False
    assert summarize_surrogate_control(mismatched)["pass"] is False

    excessive = [dict(record) for record in records]
    excessive[0]["delta_pr_auc"] = 0.03
    excessive[1]["delta_pr_auc"] = 0.03
    excessive[2]["delta_pr_auc"] = 0.03
    summary_excessive = summarize_surrogate_control(excessive)
    assert summary_excessive["pass"] is False
    assert summary_excessive["per_method"]["phase_randomized"]["mean_delta_pr_auc"] > 0.01


def test_build_surrogate_returns_methods_preserve_index_and_leading_nan() -> None:
    """Given a synthetic return series with the frozen leading NaN structure.
    When each surrogate method is generated with a fixed seed.
    Then the result preserves the date index and leading NaN, is finite
    elsewhere, deterministic per seed and varies with the method/seed.
    """
    dates = pd.bdate_range("2020-01-02", periods=81)
    rng = np.random.default_rng(42)
    values = np.concatenate([[np.nan], rng.normal(0.0, 0.01, size=80)])
    returns = pd.Series(values, index=dates, name="log_return")

    outputs: dict[str, np.ndarray] = {}
    for method in SURROGATE_METHODS:
        first = build_surrogate_returns(returns, method=method, seed=7, block_length=20)
        second = build_surrogate_returns(returns, method=method, seed=7, block_length=20)
        assert first.index.equals(returns.index)
        assert first.name == returns.name
        assert np.isnan(first.iloc[0])
        assert np.isfinite(first.iloc[1:].to_numpy(dtype=float)).all()
        assert np.array_equal(first.to_numpy(), second.to_numpy(), equal_nan=True)
        outputs[method] = first.iloc[1:].to_numpy(dtype=float)

    assert not np.allclose(outputs["phase_randomized"], outputs["iaaft"], rtol=0.0, atol=1e-6)
    for method in SURROGATE_METHODS:
        other_seed = build_surrogate_returns(returns, method=method, seed=8, block_length=20)
        assert not np.allclose(other_seed.iloc[1:].to_numpy(), outputs[method])

    finite_only = pd.Series(values[1:], index=dates[1:], name="log_return")
    surrogate = build_surrogate_returns(
        finite_only, method="moving_block_bootstrap", seed=7, block_length=20
    )
    assert np.isfinite(surrogate.to_numpy()).all()

    with pytest.raises(ValueError, match="method"):
        build_surrogate_returns(returns, method="unknown", seed=1)


def test_build_tda_block_from_returns_is_fold_locked_and_causal() -> None:
    """Given synthetic returns with two explicit fold-locked embedding pairs.
    When the TDA block is reconstructed and the final return is poisoned.
    Then fold test rows use their assigned pair and every earlier row is
    bit-identical under the future poisoning.
    """
    length = 150
    dates = pd.bdate_range("2018-01-01", periods=length)
    rng = np.random.default_rng(20261231)
    values = np.concatenate([[np.nan], rng.normal(0.0, 0.01, size=length - 1)])
    returns = pd.Series(values, index=dates, name="log_return")
    folds = [
        Fold(
            fold=0,
            train_start=dates[0],
            train_end=dates[89],
            test_start=dates[90],
            test_end=dates[114],
            train_idx=np.arange(0, 90),
            test_idx=np.arange(90, 115),
        ),
        Fold(
            fold=1,
            train_start=dates[0],
            train_end=dates[124],
            test_start=dates[125],
            test_end=dates[149],
            train_idx=np.arange(0, 125),
            test_idx=np.arange(125, 150),
        ),
    ]
    fold_params = pd.DataFrame(
        {
            "fold": [0, 1],
            "embedding_dim": [3, 4],
            "embedding_delay": [1, 2],
        }
    )
    block = build_tda_block_from_returns(
        returns,
        folds=folds,
        fold_params=fold_params,
        window=30,
        normalization_window=20,
        normalization_min_periods=5,
    )
    assert list(block.columns) == [
        "h1_landscape_l2_norm",
        "h1_landscape_l2_norm_z",
        "h1_wasserstein2_prev",
        "h1_wasserstein2_prev_z",
    ]
    assert set(PRIMARY_TDA_FEATURES).issubset(block.columns)
    assert block.index.equals(returns.index)
    assert block.loc[dates[90:150], "h1_landscape_l2_norm_z"].notna().all()
    assert block.loc[dates[0:29], "h1_landscape_l2_norm"].isna().all()

    poisoned = returns.copy()
    poisoned.iloc[-1] = poisoned.iloc[-1] * 25.0 + 0.05
    poisoned_block = build_tda_block_from_returns(
        poisoned,
        folds=folds,
        fold_params=fold_params,
        window=30,
        normalization_window=20,
        normalization_min_periods=5,
    )
    original_prefix = block.iloc[:-1].to_numpy(dtype=float)
    poisoned_prefix = poisoned_block.iloc[:-1].to_numpy(dtype=float)
    assert np.array_equal(original_prefix, poisoned_prefix, equal_nan=True)
