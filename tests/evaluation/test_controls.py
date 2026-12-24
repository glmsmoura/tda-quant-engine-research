"""Feature: Purged walk-forward controls, leakage detection and lead diagnostics.

Covers deterministic model construction, train-only scaling and fitting,
walk-forward prediction alignment and pooled/fold metrics, single-class fold
accounting, shared baseline/augmented test masks, fold sign counts, the
shuffled k-fold leakage control against purged walk-forward, block label
permutation and event lead-time diagnostics.
"""

from __future__ import annotations

# ruff: noqa: I001 - keep tda_engine import grouping stable across the red/implementation commits.

from collections import Counter

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tda_engine.data.splits import Fold, WalkForwardSplit
from tda_engine.evaluation.controls import (
    ComparisonResult,
    WalkForwardResult,
    build_model,
    evaluate_feature_sets,
    evaluate_walk_forward,
    lead_times,
    permute_labels_in_blocks,
    shuffled_kfold_evaluate,
)
from tda_engine.evaluation.metrics import (
    average_precision,
    brier_score,
    confusion_metrics,
    log_loss_score,
    roc_auc,
)

# Scores are produced by the same sklearn pipeline; compare at binary64
# accumulation tolerance.
SCORE_TOL = 1e-9
METRIC_TOL = 1e-12
SCALE_INVARIANCE_TOL = 1e-7
TREE_REPRODUCIBILITY_TOL = 1e-12

# Leaky block-identity dataset: random k-fold trains on rows from each block
# and test rows share the exact one-hot block column, so a linear model can
# memorize block labels; purged walk-forward only sees unseen block columns.
LEAKY_SHIFTED_MIN_AUC = 0.95
PURGED_MAX_AUC = 0.65
LEAK_SEPARATION_MARGIN = 0.25

FOLD_METRIC_COLUMNS = (
    "average_precision",
    "roc_auc",
    "brier_score",
    "log_loss",
    "precision",
    "recall",
)


def _small_splitter() -> WalkForwardSplit:
    return WalkForwardSplit(
        train_years=1,
        test_months=3,
        embargo_days=5,
        horizon_days=5,
        min_train_days=120,
    )


def _small_dataset(
    length: int = 700, seed: int = 20261224
) -> tuple[pd.DataFrame, pd.Series, WalkForwardSplit]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=length)
    x1 = rng.normal(size=length)
    x2 = rng.normal(size=length)
    x3 = rng.normal(size=length)
    linear = -0.2 + 1.1 * x1 + 0.35 * x3
    labels = (rng.random(length) < expit(linear)).astype(float)
    features = pd.DataFrame(
        {"x1": x1, "x2": x2, "x3": x3},
        index=dates,
    )
    return features, pd.Series(labels, index=dates, name="label"), _small_splitter()


def _reference_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(alpha=1.0, solver="lbfgs", max_iter=1000),
            ),
        ]
    )


def _positive_probability(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(features)
    positive_column = int(np.flatnonzero(model.named_steps["model"].classes_ == 1.0)[0])
    return np.asarray(probabilities[:, positive_column], dtype=float)


def _manual_walk_forward(
    features: pd.DataFrame,
    labels: pd.Series,
    columns: list[str],
    splitter: WalkForwardSplit,
) -> tuple[pd.DataFrame, list[tuple[int, np.ndarray, np.ndarray]]]:
    rows: list[dict[str, object]] = []
    fold_data: list[tuple[int, np.ndarray, np.ndarray]] = []
    for fold in splitter.split(features.index):
        train_dates = features.index[fold.train_idx]
        test_dates = features.index[fold.test_idx]
        x_train = features.loc[train_dates, columns]
        y_train = labels.reindex(train_dates)
        train_mask = y_train.notna() & x_train.notna().all(axis=1)
        model = _reference_pipeline()
        model.fit(x_train.loc[train_mask], y_train.loc[train_mask])

        x_test = features.loc[test_dates, columns]
        y_test = labels.reindex(test_dates)
        test_mask = y_test.notna() & x_test.notna().all(axis=1)
        test_rows = test_dates[test_mask.to_numpy()]
        if len(test_rows) == 0:
            continue
        probabilities = _positive_probability(model, x_test.loc[test_mask])
        fold_y = y_test.loc[test_mask].to_numpy(dtype=float)
        for date, target, score in zip(test_rows, fold_y, probabilities, strict=True):
            rows.append({"date": date, "fold": fold.fold, "y_true": target, "score": score})
        fold_data.append((fold.fold, fold_y, probabilities))
    predictions = (
        pd.DataFrame(rows).set_index("date")
        if rows
        else pd.DataFrame(columns=["fold", "y_true", "score"])
    )
    return predictions, fold_data


def _metrics_for_predictions(
    y_true: np.ndarray, score: np.ndarray, threshold: float
) -> dict[str, float]:
    confusion = confusion_metrics(y_true, score, threshold=threshold)
    return {
        "average_precision": average_precision(y_true, score),
        "roc_auc": roc_auc(y_true, score),
        "brier_score": brier_score(y_true, score),
        "log_loss": log_loss_score(y_true, score),
        "precision": float(confusion.precision),
        "recall": float(confusion.recall),
    }


def test_build_model_is_fresh_deterministic_scaled_and_validated() -> None:
    """Given a small two-class dataset and both supported model kinds.
    When build_model logistic is fit on scaled and unscaled copies, tree is fit
    twice and an unknown kind is requested.
    Then repeated construction yields fresh instances, logistic predictions are
    scale-invariant and deterministic, tree predictions are reproducible and
    probabilities are valid, and the unknown kind raises ValueError.
    """
    rng = np.random.default_rng(20261224)
    dates = pd.bdate_range("2020-01-02", periods=120)
    features = pd.DataFrame(
        {
            "x1": rng.normal(size=120),
            "x2": rng.normal(size=120),
        },
        index=dates,
    )
    labels = pd.Series(
        (features["x1"] + 0.5 * rng.normal(size=120) > 0.0).astype(float),
        index=dates,
    )

    logistic_a = build_model("logistic")
    logistic_b = build_model("logistic")
    assert logistic_a is not logistic_b
    scaled = features * 1000.0

    logistic_a.fit(features, labels)
    logistic_b.fit(scaled, labels)
    probability_a = logistic_a.predict_proba(features)[:, 1]
    probability_b = logistic_b.predict_proba(scaled)[:, 1]
    assert np.all(np.isfinite(probability_a))
    assert np.all((probability_a >= 0.0) & (probability_a <= 1.0))
    assert np.allclose(probability_a, probability_b, atol=SCALE_INVARIANCE_TOL)

    tree_a = build_model("tree")
    tree_b = build_model("tree")
    assert tree_a is not tree_b
    tree_a.fit(features, labels)
    tree_b.fit(features, labels)
    tree_probability_a = tree_a.predict_proba(features)
    tree_probability_b = tree_b.predict_proba(features)
    assert np.allclose(tree_probability_a, tree_probability_b, atol=TREE_REPRODUCIBILITY_TOL)
    assert np.all(np.isfinite(tree_probability_a))
    assert np.all((tree_probability_a >= 0.0) & (tree_probability_a <= 1.0))

    with pytest.raises(ValueError, match="kind"):
        build_model("unsupported")


def test_evaluate_walk_forward_matches_manual_train_only_pipeline_and_metrics() -> None:
    """Given a deterministic feature frame, labels and the existing purged
    walk-forward splitter.
    When evaluate_walk_forward fits the primary logistic model.
    Then predictions cover exactly the valid test dates in fold order with fold,
    y_true and score matching a manual per-fold pipeline fit on training rows
    only, and fold/pooled metrics match the metrics module on those predictions.
    """
    features, labels, splitter = _small_dataset()
    folds = list(splitter.split(features.index))
    assert len(folds) >= 3

    expected_predictions, fold_data = _manual_walk_forward(features, labels, ["x1", "x2"], splitter)
    result = evaluate_walk_forward(
        features,
        labels,
        model="logistic",
        feature_columns=["x1", "x2"],
        splitter=splitter,
        threshold=0.5,
    )

    assert isinstance(result, WalkForwardResult)
    assert list(result.predictions.index) == list(expected_predictions.index)
    assert result.predictions["fold"].to_numpy().tolist() == (
        expected_predictions["fold"].to_numpy().tolist()
    )
    assert np.allclose(
        result.predictions["y_true"].to_numpy(dtype=float),
        expected_predictions["y_true"].to_numpy(dtype=float),
        atol=0.0,
    )
    assert np.allclose(
        result.predictions["score"].to_numpy(dtype=float),
        expected_predictions["score"].to_numpy(dtype=float),
        atol=SCORE_TOL,
    )
    assert result.n_single_class_folds == 0

    assert set(FOLD_METRIC_COLUMNS).issubset(set(result.fold_metrics.columns))
    assert result.fold_metrics.index.tolist() == [fold_id for fold_id, _, _ in fold_data]
    for fold_id, fold_y, fold_score in fold_data:
        expected_fold_metrics = _metrics_for_predictions(fold_y, fold_score, 0.5)
        for metric_name in FOLD_METRIC_COLUMNS:
            assert float(result.fold_metrics.loc[fold_id, metric_name]) == pytest.approx(
                expected_fold_metrics[metric_name], abs=METRIC_TOL
            )

    pooled_expected = _metrics_for_predictions(
        result.predictions["y_true"].to_numpy(dtype=float),
        result.predictions["score"].to_numpy(dtype=float),
        0.5,
    )
    for metric_name in FOLD_METRIC_COLUMNS:
        assert float(result.pooled_metrics[metric_name]) == pytest.approx(
            pooled_expected[metric_name], abs=METRIC_TOL
        )


def test_walk_forward_threshold_only_changes_confusion_rates() -> None:
    """Given the same deterministic walk-forward data evaluated at 0.5 and 0.2.
    When the two results are compared.
    Then threshold-free ranking and calibration metrics are unchanged while fold
    precision/recall follow the confusion metrics at the requested threshold.
    """
    features, labels, splitter = _small_dataset()
    low = evaluate_walk_forward(
        features,
        labels,
        model="logistic",
        feature_columns=["x1", "x2"],
        splitter=splitter,
        threshold=0.5,
    )
    high_recall = evaluate_walk_forward(
        features,
        labels,
        model="logistic",
        feature_columns=["x1", "x2"],
        splitter=splitter,
        threshold=0.2,
    )

    for metric_name in ("average_precision", "roc_auc", "brier_score", "log_loss"):
        assert float(high_recall.pooled_metrics[metric_name]) == pytest.approx(
            float(low.pooled_metrics[metric_name]), abs=METRIC_TOL
        )
    assert not np.isclose(
        float(high_recall.pooled_metrics["recall"]),
        float(low.pooled_metrics["recall"]),
        atol=1e-12,
    )
    confusion_expected = confusion_metrics(
        high_recall.predictions["y_true"].to_numpy(dtype=float),
        high_recall.predictions["score"].to_numpy(dtype=float),
        threshold=0.2,
    )
    for fold_id, row in high_recall.fold_metrics.iterrows():
        fold_pred = high_recall.predictions[high_recall.predictions["fold"] == fold_id]
        fold_confusion = confusion_metrics(
            fold_pred["y_true"].to_numpy(dtype=float),
            fold_pred["score"].to_numpy(dtype=float),
            threshold=0.2,
        )
        assert float(row["precision"]) == pytest.approx(
            float(fold_confusion.precision), abs=METRIC_TOL
        )
        assert float(row["recall"]) == pytest.approx(float(fold_confusion.recall), abs=METRIC_TOL)
    assert float(high_recall.pooled_metrics["precision"]) == pytest.approx(
        float(confusion_expected.precision), abs=METRIC_TOL
    )


def test_walk_forward_counts_single_class_test_folds_as_nan_metrics() -> None:
    """Given labels whose second walk-forward test fold contains only negatives.
    When evaluate_walk_forward is run.
    Then the fold is counted in n_single_class_folds, its fold metric entries are
    NaN rather than zero, its predictions are still present, and pooled metrics
    remain finite over all pooled valid test rows.
    """
    features, labels, splitter = _small_dataset()
    folds = list(splitter.split(features.index))
    assert len(folds) >= 3
    single_class_fold = folds[1]
    single_dates = features.index[single_class_fold.test_idx]
    labels = labels.copy()
    labels.loc[single_dates] = 0.0

    result = evaluate_walk_forward(
        features,
        labels,
        model="logistic",
        feature_columns=["x1", "x2"],
        splitter=splitter,
        threshold=0.5,
    )
    assert result.n_single_class_folds == 1
    fold_row = result.fold_metrics.loc[single_class_fold.fold]
    for metric_name in FOLD_METRIC_COLUMNS:
        assert np.isnan(float(fold_row[metric_name]))
    assert set(single_dates).issubset(set(result.predictions.index))
    assert np.isfinite(float(result.pooled_metrics["average_precision"]))
    assert np.isfinite(float(result.pooled_metrics["roc_auc"]))


def test_evaluate_feature_sets_uses_shared_mask_alignment_and_fold_sign_counts() -> None:
    """Given baseline columns and an augmented set containing an extra column that
    is NaN on one test date, plus NaN labels at the tail of the sample.
    When evaluate_feature_sets is evaluated.
    Then both models predict on exactly the same valid test index excluding the
    NaN rows, pooled deltas equal augmented minus baseline metrics, fold deltas
    equal fold-metric differences and positive/negative sign counts match finite
    fold deltas.
    """
    features, labels, splitter = _small_dataset()
    folds = list(splitter.split(features.index))
    missing_test_date = features.index[folds[1].test_idx[3]]
    features = features.copy()
    features.loc[missing_test_date, "x3"] = np.nan
    labels = labels.copy()
    labels.iloc[-5:] = np.nan

    baseline_columns = ["x1", "x2"]
    augmented_columns = ["x1", "x2", "x3"]
    comparison = evaluate_feature_sets(
        features,
        labels,
        baseline_columns,
        augmented_columns,
        model="logistic",
        splitter=splitter,
    )

    assert isinstance(comparison, ComparisonResult)
    assert comparison.baseline.predictions.index.equals(comparison.augmented.predictions.index)
    assert missing_test_date not in comparison.baseline.predictions.index
    assert missing_test_date not in comparison.augmented.predictions.index
    assert not comparison.baseline.predictions.index.isin(labels.index[-5:]).any()

    baseline_expected = evaluate_walk_forward(
        features,
        labels,
        model="logistic",
        feature_columns=baseline_columns,
        splitter=splitter,
    )
    augmented_expected = evaluate_walk_forward(
        features,
        labels,
        model="logistic",
        feature_columns=augmented_columns,
        splitter=splitter,
    )
    assert set(comparison.baseline.predictions.index).issubset(
        set(baseline_expected.predictions.index)
    )
    assert set(comparison.augmented.predictions.index).issubset(
        set(augmented_expected.predictions.index)
    )

    shared_y = comparison.baseline.predictions["y_true"].to_numpy(dtype=float)
    shared_score = comparison.baseline.predictions["score"].to_numpy(dtype=float)
    shared_metrics = _metrics_for_predictions(shared_y, shared_score, 0.5)
    assert float(comparison.baseline.pooled_metrics["average_precision"]) == pytest.approx(
        shared_metrics["average_precision"], abs=METRIC_TOL
    )

    assert float(comparison.delta_pr_auc) == pytest.approx(
        float(comparison.augmented.pooled_metrics["average_precision"])
        - float(comparison.baseline.pooled_metrics["average_precision"]),
        abs=METRIC_TOL,
    )
    assert float(comparison.delta_roc_auc) == pytest.approx(
        float(comparison.augmented.pooled_metrics["roc_auc"])
        - float(comparison.baseline.pooled_metrics["roc_auc"]),
        abs=METRIC_TOL,
    )

    common_folds = comparison.baseline.fold_metrics.index.intersection(
        comparison.augmented.fold_metrics.index
    )
    assert comparison.fold_deltas.index.tolist() == common_folds.tolist()
    assert {"delta_pr_auc", "delta_roc_auc"}.issubset(set(comparison.fold_deltas.columns))
    expected_pr_delta = (
        comparison.augmented.fold_metrics.loc[common_folds, "average_precision"]
        - comparison.baseline.fold_metrics.loc[common_folds, "average_precision"]
    )
    expected_roc_delta = (
        comparison.augmented.fold_metrics.loc[common_folds, "roc_auc"]
        - comparison.baseline.fold_metrics.loc[common_folds, "roc_auc"]
    )
    assert np.allclose(
        comparison.fold_deltas["delta_pr_auc"].to_numpy(dtype=float),
        expected_pr_delta.to_numpy(dtype=float),
        atol=METRIC_TOL,
        equal_nan=True,
    )
    assert np.allclose(
        comparison.fold_deltas["delta_roc_auc"].to_numpy(dtype=float),
        expected_roc_delta.to_numpy(dtype=float),
        atol=METRIC_TOL,
        equal_nan=True,
    )
    finite_pr = comparison.fold_deltas["delta_pr_auc"].dropna()
    finite_roc = comparison.fold_deltas["delta_roc_auc"].dropna()
    assert comparison.n_positive_folds_pr_auc == int((finite_pr > 0.0).sum())
    assert comparison.n_negative_folds_pr_auc == int((finite_pr < 0.0).sum())
    assert comparison.n_positive_folds_roc_auc == int((finite_roc > 0.0).sum())
    assert comparison.n_negative_folds_roc_auc == int((finite_roc < 0.0).sum())


def _leaky_block_dataset() -> tuple[pd.DataFrame, pd.Series]:
    n_blocks = 20
    rows_per_block = 15
    total = n_blocks * rows_per_block
    dates = pd.bdate_range("2015-01-02", periods=total)
    block_ids = np.repeat(np.arange(n_blocks), rows_per_block)
    block_labels = np.array([block % 2 for block in range(n_blocks)], dtype=float)
    labels = pd.Series(block_labels[block_ids], index=dates, name="label")
    matrix = np.eye(n_blocks, dtype=float)[block_ids]
    columns = [f"block_{block:02d}" for block in range(n_blocks)]
    features = pd.DataFrame(matrix, columns=columns, index=dates)
    return features, labels


class _PurgedBlockSplitter:
    def split(self, dates: pd.DatetimeIndex) -> list[Fold]:
        intervals = (
            (0, 75, 90, 120),
            (0, 150, 165, 195),
            (0, 225, 240, 270),
            (0, 255, 270, 300),
        )
        return [
            Fold(
                fold=fold_number,
                train_start=dates[train_start],
                train_end=dates[train_end - 1],
                test_start=dates[test_start],
                test_end=dates[test_end - 1],
                train_idx=np.arange(train_start, train_end),
                test_idx=np.arange(test_start, test_end),
            )
            for fold_number, (train_start, train_end, test_start, test_end) in enumerate(intervals)
        ]


def test_shuffled_kfold_detects_leaky_block_feature_but_purged_walk_forward_does_not() -> None:
    """Given a deterministic overlapping-window dataset whose one-hot block
    identity feature is pure per block and whose block labels alternate.
    When shuffled k-fold evaluation is compared with purged chronological
    walk-forward evaluation.
    Then shuffled k-fold is inflated to near-perfect discrimination because test
    rows share block columns with training rows, while purged walk-forward sees
    unseen future blocks and remains near chance with a clear separation margin.
    """
    features, labels = _leaky_block_dataset()
    shuffled = shuffled_kfold_evaluate(
        features,
        labels,
        model="logistic",
        n_splits=5,
        seed=0,
        threshold=0.5,
    )
    purged = evaluate_walk_forward(
        features,
        labels,
        model="logistic",
        splitter=_PurgedBlockSplitter(),
        threshold=0.5,
    )

    assert shuffled.pooled_metrics["roc_auc"] >= LEAKY_SHIFTED_MIN_AUC
    assert shuffled.pooled_metrics["average_precision"] >= LEAKY_SHIFTED_MIN_AUC
    assert purged.pooled_metrics["roc_auc"] <= PURGED_MAX_AUC
    assert purged.pooled_metrics["average_precision"] <= PURGED_MAX_AUC
    assert (
        shuffled.pooled_metrics["roc_auc"] - purged.pooled_metrics["roc_auc"]
        >= LEAK_SEPARATION_MARGIN
    )


def test_shuffled_kfold_is_deterministic_and_validated() -> None:
    """Given a small deterministic feature/label frame and distinct seeds.
    When shuffled_kfold_evaluate is called twice with one seed and once with
    another, and with invalid inputs.
    Then the repeated seed gives identical predictions and metrics, the alternate
    seed is still valid probabilities, and invalid feature columns or n_splits
    raise ValueError.
    """
    features, labels, _ = _small_dataset(length=240)
    first = shuffled_kfold_evaluate(
        features,
        labels,
        model="logistic",
        feature_columns=["x1", "x2"],
        n_splits=5,
        seed=11,
    )
    repeated = shuffled_kfold_evaluate(
        features,
        labels,
        model="logistic",
        feature_columns=["x1", "x2"],
        n_splits=5,
        seed=11,
    )
    assert first.predictions.equals(repeated.predictions)
    assert first.pooled_metrics["average_precision"] == pytest.approx(
        repeated.pooled_metrics["average_precision"], abs=METRIC_TOL
    )

    other_seed = shuffled_kfold_evaluate(
        features,
        labels,
        model="logistic",
        feature_columns=["x1", "x2"],
        n_splits=5,
        seed=12,
    )
    assert len(other_seed.predictions) == len(first.predictions)
    assert np.isfinite(other_seed.pooled_metrics["average_precision"])

    with pytest.raises(ValueError):
        shuffled_kfold_evaluate(
            features,
            labels,
            feature_columns=["x1", "missing"],
            n_splits=5,
            seed=0,
        )
    with pytest.raises(ValueError):
        shuffled_kfold_evaluate(features, labels, n_splits=1, seed=0)


def test_permute_labels_in_blocks_preserves_blocks_index_and_determinism() -> None:
    """Given a deterministic indexed label series and a block length dividing its
    length.
    When permute_labels_in_blocks is called twice with the same seed and once with
    an invalid block length.
    Then the output preserves the index and the multiset of unchanged blocks,
    repeated calls match, the original series is not mutated and zero block length
    raises ValueError.
    """
    dates = pd.bdate_range("2021-01-04", periods=24)
    values = np.array(
        [
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
        ]
    )
    labels = pd.Series(values.copy(), index=dates, name="label")
    original = labels.copy()

    permuted = permute_labels_in_blocks(labels, block_length=4, seed=20261224)
    repeated = permute_labels_in_blocks(labels, block_length=4, seed=20261224)
    assert isinstance(permuted, pd.Series)
    assert permuted.index.equals(labels.index)
    assert permuted.equals(repeated)
    assert not permuted.equals(labels)
    assert labels.equals(original)
    assert Counter(permuted.to_numpy(dtype=float)) == Counter(values)
    original_blocks = [tuple(values[start : start + 4]) for start in range(0, len(values), 4)]
    permuted_blocks = [
        tuple(permuted.iloc[start : start + 4].to_numpy(dtype=float))
        for start in range(0, len(values), 4)
    ]
    assert Counter(permuted_blocks) == Counter(original_blocks)

    with pytest.raises(ValueError):
        permute_labels_in_blocks(labels, block_length=0, seed=0)


def test_lead_times_returns_positive_trading_day_leads_and_nan_for_misses() -> None:
    """Given a signal with alarms at selected dates and contiguous event blocks.
    When lead_times is computed with a threshold and max_lead window.
    Then each event block start receives the trading-day lead of the earliest
    qualifying alarm inside [start-max_lead, start], positive before the event,
    zero on the event start, while missed or post-event-only alarms yield NaN.
    """
    dates = pd.bdate_range("2022-01-03", periods=24)
    signal = pd.Series(np.zeros(24, dtype=float), index=dates)
    signal.iloc[2] = 0.9
    signal.iloc[4] = 0.8
    signal.iloc[10] = 0.7
    signal.iloc[17] = 0.9
    event_mask = pd.Series(False, index=dates)
    event_mask.iloc[5] = True
    event_mask.iloc[6] = True
    event_mask.iloc[12] = True
    event_mask.iloc[16] = True

    result = lead_times(signal, event_mask, threshold=0.5, max_lead=5)
    assert isinstance(result, pd.Series)
    assert result.index.tolist() == [dates[5], dates[12], dates[16]]
    assert float(result.loc[dates[5]]) == pytest.approx(3.0, abs=0.0)
    assert float(result.loc[dates[12]]) == pytest.approx(2.0, abs=0.0)
    assert np.isnan(float(result.loc[dates[16]]))

    # An alarm earlier than the max_lead window is ignored, and an alarm on the
    # event start day itself yields zero lead.
    isolated = lead_times(signal, event_mask, threshold=0.5, max_lead=1)
    assert float(isolated.loc[dates[5]]) == pytest.approx(1.0, abs=0.0)
    assert np.isnan(float(isolated.loc[dates[12]]))
    assert np.isnan(float(isolated.loc[dates[16]]))

    zero_signal = pd.Series(np.zeros(10, dtype=float), index=dates[:10])
    zero_signal.iloc[5] = 0.9
    zero_event = pd.Series(False, index=dates[:10])
    zero_event.iloc[5] = True
    zero_lead = lead_times(zero_signal, zero_event, threshold=0.5, max_lead=5)
    assert float(zero_lead.loc[dates[5]]) == pytest.approx(0.0, abs=0.0)

    with pytest.raises(ValueError):
        lead_times(signal.iloc[:-1], event_mask, threshold=0.5)
    with pytest.raises(ValueError):
        lead_times(signal, event_mask, threshold=0.5, max_lead=0)
    with pytest.raises(ValueError):
        lead_times(signal, event_mask.astype(float), threshold=0.5)
    with pytest.raises(ValueError):
        lead_times(signal, event_mask, threshold=float("nan"))
