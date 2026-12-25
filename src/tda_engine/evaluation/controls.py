"""Purged walk-forward controls, leakage diagnostics and lead-time helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from tda_engine.data.splits import WalkForwardSplit
from tda_engine.evaluation.metrics import (
    average_precision,
    brier_score,
    confusion_metrics,
    log_loss_score,
    roc_auc,
)

FOLD_METRIC_COLUMNS: tuple[str, ...] = (
    "average_precision",
    "roc_auc",
    "brier_score",
    "log_loss",
    "precision",
    "recall",
)


@dataclass(frozen=True)
class WalkForwardResult:
    """Out-of-sample predictions and pooled/per-fold metrics."""

    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    pooled_metrics: dict[str, float]
    n_single_class_folds: int = 0


@dataclass(frozen=True)
class ComparisonResult:
    """Baseline versus augmented feature-set comparison on a shared test mask."""

    baseline: WalkForwardResult
    augmented: WalkForwardResult
    delta_pr_auc: float
    delta_roc_auc: float
    fold_deltas: pd.DataFrame
    n_positive_folds_pr_auc: int
    n_negative_folds_pr_auc: int
    n_positive_folds_roc_auc: int
    n_negative_folds_roc_auc: int


def build_model(kind: str = "logistic") -> Pipeline:
    """Build a fresh deterministic model pipeline.

    ``logistic`` is the primary model (standardized unpenalized-equivalent
    L2 logistic regression with ``alpha=1.0``, i.e. ``C=1.0`` in the
    pre-1.10 scikit-learn parameterization). ``tree`` is a deterministic
    secondary option with a fixed random state.
    """
    if kind == "logistic":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(alpha=1.0, solver="lbfgs", max_iter=1000),
                ),
            ]
        )
    if kind == "tree":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", DecisionTreeClassifier(random_state=0)),
            ]
        )
    raise ValueError("kind must be 'logistic' or 'tree'")


def _validate_frame_inputs(
    features: object,
    labels: object,
    feature_columns: Sequence[str] | None,
    threshold: float,
) -> tuple[pd.DataFrame, pd.Series, list[str], float]:
    if not isinstance(features, pd.DataFrame):
        raise ValueError("features must be a pandas DataFrame")
    if not isinstance(labels, pd.Series):
        raise ValueError("labels must be a pandas Series")
    if feature_columns is None:
        columns = list(features.columns)
    else:
        columns = list(feature_columns)
    if not columns:
        raise ValueError("feature_columns must not be empty")
    missing = [column for column in columns if column not in features.columns]
    if missing:
        raise ValueError(f"feature_columns contains missing columns: {missing}")
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("threshold must be a finite real number")
    cutoff = float(threshold)
    if not np.isfinite(cutoff):
        raise ValueError("threshold must be a finite real number")
    return features, labels, columns, cutoff


def _metric_values(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    if labels.size == 0 or np.unique(labels).size < 2:
        return {name: float("nan") for name in FOLD_METRIC_COLUMNS}
    confusion = confusion_metrics(labels, scores, threshold=threshold)
    return {
        "average_precision": average_precision(labels, scores),
        "roc_auc": roc_auc(labels, scores),
        "brier_score": brier_score(labels, scores),
        "log_loss": log_loss_score(labels, scores),
        "precision": float(confusion.precision),
        "recall": float(confusion.recall),
    }


def _positive_probabilities(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    model_step = model.named_steps.get("model", model)
    classes = np.asarray(model_step.classes_)
    positive = np.flatnonzero(classes == 1)
    if positive.size == 0:
        return np.zeros(features.shape[0], dtype=float)
    return np.asarray(probabilities[:, int(positive[0])], dtype=float)


def _predict_with_fallback(
    model: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
) -> tuple[Pipeline, np.ndarray]:
    model.fit(x_train, y_train)
    return model, _positive_probabilities(model, x_test)


def _fit_and_predict(
    kind: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
) -> np.ndarray:
    if x_train.shape[0] == 0 or x_test.shape[0] == 0:
        return np.full(x_test.shape[0], np.nan, dtype=float)
    unique = np.unique(y_train.to_numpy(dtype=float))
    if unique.size < 2:
        constant = float(unique[0]) if unique.size == 1 else 0.0
        return np.full(x_test.shape[0], constant, dtype=float)
    model = build_model(kind)
    model.fit(x_train, y_train)
    return _positive_probabilities(model, x_test)


def _empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fold": pd.Series(dtype="int64"),
            "y_true": pd.Series(dtype="float64"),
            "score": pd.Series(dtype="float64"),
        },
        index=pd.DatetimeIndex([], name="date"),
    )


def _walk_forward_core(
    features: pd.DataFrame,
    labels: pd.Series,
    columns: list[str],
    required_columns: list[str],
    model_kind: str,
    splitter: object,
    threshold: float,
) -> WalkForwardResult:
    rows: list[dict[str, object]] = []
    fold_records: dict[int, dict[str, float]] = {}
    fold_order: list[int] = []
    n_single_class_folds = 0

    split_method = getattr(splitter, "split", None)
    if not callable(split_method):
        raise ValueError("splitter must provide a split(dates) method")

    for fold in split_method(features.index):
        train_dates = features.index[fold.train_idx]
        test_dates = features.index[fold.test_idx]
        x_train_all = features.loc[train_dates, required_columns]
        y_train = labels.reindex(train_dates).astype("float64")
        train_mask = (
            y_train.notna()
            & np.isfinite(y_train.to_numpy(dtype=float))
            & x_train_all.notna().all(axis=1)
            & np.isfinite(x_train_all.to_numpy(dtype=float)).all(axis=1)
        )

        x_test_all = features.loc[test_dates, required_columns]
        y_test = labels.reindex(test_dates).astype("float64")
        test_mask = (
            y_test.notna()
            & np.isfinite(y_test.to_numpy(dtype=float))
            & x_test_all.notna().all(axis=1)
            & np.isfinite(x_test_all.to_numpy(dtype=float)).all(axis=1)
        )
        test_rows = test_dates[test_mask.to_numpy()]
        if len(test_rows) == 0:
            continue

        x_train = features.loc[train_dates[train_mask.to_numpy()], columns]
        y_train_clean = y_train.loc[train_mask]
        x_test = features.loc[test_rows, columns]
        probabilities = _fit_and_predict(model_kind, x_train, y_train_clean, x_test)
        fold_y = y_test.loc[test_rows].to_numpy(dtype=float)

        fold_id = int(fold.fold)
        fold_order.append(fold_id)
        if np.unique(fold_y).size < 2:
            n_single_class_folds += 1
        fold_records[fold_id] = _metric_values(fold_y, probabilities, threshold)

        for date, target, score in zip(test_rows, fold_y, probabilities, strict=True):
            rows.append(
                {
                    "date": date,
                    "fold": fold_id,
                    "y_true": float(target),
                    "score": float(score),
                }
            )

    if rows:
        predictions = pd.DataFrame(rows).set_index("date")[["fold", "y_true", "score"]]
    else:
        predictions = _empty_predictions()

    fold_metrics = pd.DataFrame(
        [fold_records[fold_id] for fold_id in fold_order],
        index=pd.Index(fold_order, name="fold"),
        columns=list(FOLD_METRIC_COLUMNS),
        dtype=float,
    )

    if predictions.shape[0] > 0:
        pooled = _metric_values(
            predictions["y_true"].to_numpy(dtype=float),
            predictions["score"].to_numpy(dtype=float),
            threshold,
        )
    else:
        pooled = {name: float("nan") for name in FOLD_METRIC_COLUMNS}

    return WalkForwardResult(
        predictions=predictions,
        fold_metrics=fold_metrics,
        pooled_metrics=pooled,
        n_single_class_folds=n_single_class_folds,
    )


def evaluate_walk_forward(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    model: str = "logistic",
    feature_columns: Sequence[str] | None = None,
    splitter: object | None = None,
    threshold: float = 0.5,
) -> WalkForwardResult:
    """Evaluate a model with purged walk-forward splits and train-only scaling."""
    frame, target, columns, cutoff = _validate_frame_inputs(
        features, labels, feature_columns, threshold
    )
    active_splitter = WalkForwardSplit() if splitter is None else splitter
    return _walk_forward_core(
        frame,
        target,
        columns,
        columns,
        model,
        active_splitter,
        cutoff,
    )


def evaluate_feature_sets(
    features: pd.DataFrame,
    labels: pd.Series,
    baseline_columns: Sequence[str],
    augmented_columns: Sequence[str],
    *,
    model: str = "logistic",
    splitter: object | None = None,
    threshold: float = 0.5,
) -> ComparisonResult:
    """Compare baseline and baseline+TDA feature sets on an identical test mask."""
    frame, target, _, cutoff = _validate_frame_inputs(features, labels, None, threshold)
    baseline = list(baseline_columns)
    augmented = list(augmented_columns)
    missing = [column for column in (*baseline, *augmented) if column not in frame.columns]
    if missing:
        raise ValueError(f"feature sets contain missing columns: {missing}")
    if not baseline or not augmented:
        raise ValueError("baseline_columns and augmented_columns must not be empty")
    required = list(dict.fromkeys([*baseline, *augmented]))
    active_splitter = WalkForwardSplit() if splitter is None else splitter

    baseline_result = _walk_forward_core(
        frame,
        target,
        baseline,
        required,
        model,
        active_splitter,
        cutoff,
    )
    augmented_result = _walk_forward_core(
        frame,
        target,
        augmented,
        required,
        model,
        active_splitter,
        cutoff,
    )

    delta_pr = float(
        augmented_result.pooled_metrics["average_precision"]
        - baseline_result.pooled_metrics["average_precision"]
    )
    delta_roc = float(
        augmented_result.pooled_metrics["roc_auc"] - baseline_result.pooled_metrics["roc_auc"]
    )
    common_folds = baseline_result.fold_metrics.index.intersection(
        augmented_result.fold_metrics.index
    )
    fold_deltas = pd.DataFrame(
        {
            "delta_pr_auc": (
                augmented_result.fold_metrics.loc[common_folds, "average_precision"]
                - baseline_result.fold_metrics.loc[common_folds, "average_precision"]
            ),
            "delta_roc_auc": (
                augmented_result.fold_metrics.loc[common_folds, "roc_auc"]
                - baseline_result.fold_metrics.loc[common_folds, "roc_auc"]
            ),
        },
        index=common_folds,
    )
    finite_pr = fold_deltas["delta_pr_auc"].dropna()
    finite_roc = fold_deltas["delta_roc_auc"].dropna()
    return ComparisonResult(
        baseline=baseline_result,
        augmented=augmented_result,
        delta_pr_auc=delta_pr,
        delta_roc_auc=delta_roc,
        fold_deltas=fold_deltas,
        n_positive_folds_pr_auc=int((finite_pr > 0.0).sum()),
        n_negative_folds_pr_auc=int((finite_pr < 0.0).sum()),
        n_positive_folds_roc_auc=int((finite_roc > 0.0).sum()),
        n_negative_folds_roc_auc=int((finite_roc < 0.0).sum()),
    )


def shuffled_kfold_evaluate(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    model: str = "logistic",
    feature_columns: Sequence[str] | None = None,
    n_splits: int = 5,
    seed: int = 0,
    threshold: float = 0.5,
) -> WalkForwardResult:
    """Isolated shuffled k-fold negative control (never used for primary evaluation).

    This deliberately uses a random split so leakage diagnostics can detect
    overlapping-window or block-identity leakage that purged walk-forward
    evaluation avoids. Invalid ``n_splits`` or columns raise ``ValueError``.
    """
    frame, target, columns, cutoff = _validate_frame_inputs(
        features, labels, feature_columns, threshold
    )
    if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)):
        raise ValueError("n_splits must be an integer >= 2")
    splits_count = int(n_splits)
    if splits_count < 2:
        raise ValueError("n_splits must be an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")

    x_all = frame[columns]
    y_all = target.reindex(frame.index).astype("float64")
    valid_mask = (
        y_all.notna()
        & np.isfinite(y_all.to_numpy(dtype=float))
        & x_all.notna().all(axis=1)
        & np.isfinite(x_all.to_numpy(dtype=float)).all(axis=1)
    )
    if int(valid_mask.sum()) < splits_count:
        raise ValueError("n_splits must not exceed the number of valid rows")
    x_valid = x_all.loc[valid_mask]
    y_valid = y_all.loc[valid_mask]
    fold_assignment = np.full(x_valid.shape[0], -1, dtype=int)
    scores = np.full(x_valid.shape[0], np.nan, dtype=float)
    fold_records: dict[int, dict[str, float]] = {}
    n_single_class_folds = 0

    splitter = KFold(n_splits=splits_count, shuffle=True, random_state=int(seed))
    for fold_id, (train_pos, test_pos) in enumerate(splitter.split(x_valid)):
        x_train = x_valid.iloc[train_pos]
        y_train = y_valid.iloc[train_pos]
        x_test = x_valid.iloc[test_pos]
        probabilities = _fit_and_predict(model, x_train, y_train, x_test)
        fold_assignment[test_pos] = fold_id
        scores[test_pos] = probabilities
        fold_y = y_valid.iloc[test_pos].to_numpy(dtype=float)
        if np.unique(fold_y).size < 2:
            n_single_class_folds += 1
        fold_records[fold_id] = _metric_values(fold_y, probabilities, cutoff)

    predictions = pd.DataFrame(
        {
            "fold": fold_assignment,
            "y_true": y_valid.to_numpy(dtype=float),
            "score": scores,
        },
        index=x_valid.index,
    )
    fold_metrics = pd.DataFrame(
        [fold_records[index] for index in range(splits_count)],
        index=pd.Index(range(splits_count), name="fold"),
        columns=list(FOLD_METRIC_COLUMNS),
        dtype=float,
    )
    pooled = _metric_values(
        predictions["y_true"].to_numpy(dtype=float),
        predictions["score"].to_numpy(dtype=float),
        cutoff,
    )
    return WalkForwardResult(
        predictions=predictions,
        fold_metrics=fold_metrics,
        pooled_metrics=pooled,
        n_single_class_folds=n_single_class_folds,
    )


def permute_labels_in_blocks(
    labels: pd.Series,
    *,
    block_length: int = 20,
    seed: int = 0,
) -> pd.Series:
    """Return a copy of ``labels`` with contiguous blocks randomly permuted."""
    if not isinstance(labels, pd.Series):
        raise ValueError("labels must be a pandas Series")
    if isinstance(block_length, bool) or not isinstance(block_length, (int, np.integer)):
        raise ValueError("block_length must be an integer >= 1")
    block = int(block_length)
    if block < 1:
        raise ValueError("block_length must be an integer >= 1")
    if labels.size == 0:
        raise ValueError("labels must not be empty")
    if block > labels.size:
        raise ValueError("block_length must not exceed len(labels)")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")

    values = labels.to_numpy(copy=True)
    blocks = [values[start : start + block] for start in range(0, labels.size, block)]
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(blocks))
    permuted = np.concatenate([blocks[int(position)] for position in order])
    return pd.Series(permuted, index=labels.index.copy(), name=labels.name)


def lead_times(
    signal: pd.Series,
    event_mask: pd.Series,
    *,
    threshold: float,
    max_lead: int = 252,
) -> pd.Series:
    """Return trading-day lead from the earliest alarm to each event-block start."""
    if not isinstance(signal, pd.Series) or not isinstance(event_mask, pd.Series):
        raise ValueError("signal and event_mask must be pandas Series")
    if signal.size != event_mask.size:
        raise ValueError("signal and event_mask must have the same length")
    if not signal.index.equals(event_mask.index):
        raise ValueError("signal and event_mask must share the same index")
    if not pd.api.types.is_bool_dtype(event_mask.dtype):
        raise ValueError("event_mask must have boolean dtype")
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("threshold must be a finite real number")
    cutoff = float(threshold)
    if not np.isfinite(cutoff):
        raise ValueError("threshold must be a finite real number")
    if isinstance(max_lead, bool) or not isinstance(max_lead, (int, np.integer)):
        raise ValueError("max_lead must be an integer >= 1")
    window = int(max_lead)
    if window < 1:
        raise ValueError("max_lead must be an integer >= 1")
    try:
        signal_values = signal.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("signal must contain numeric values") from exc
    events = event_mask.to_numpy(dtype=bool)
    block_starts: list[int] = []
    for position in range(events.size):
        if events[position] and (position == 0 or not events[position - 1]):
            block_starts.append(position)

    results: list[float] = []
    for start in block_starts:
        earliest = start - window
        lead = float("nan")
        for position in range(max(0, earliest), start + 1):
            value = signal_values[position]
            if np.isfinite(value) and value >= cutoff:
                lead = float(start - position)
                break
        results.append(lead)
    result_index = signal.index[block_starts]
    return pd.Series(results, index=result_index, dtype=float, name="lead_time")
