"""Binary classification metrics, calibration and threshold diagnostics.

Every scalar metric validates one-dimensional aligned inputs, binary finite
labels, finite scores and probability ranges where applicable. Empty inputs or
single-class labels return ``NaN`` rather than a silent zero so that callers
can exclude undefined folds explicitly.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

_EPS = float(np.finfo(np.float64).eps)
_FPR_TOL = 1e-12


@dataclass(frozen=True)
class ConfusionMetrics:
    """Confusion counts and rates at a fixed probability threshold."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    fpr: float
    accuracy: float


def _as_1d_float(values: object, name: str) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional numeric array") from exc
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if raw.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError(f"{name} must contain numeric values")
    array = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validate_labels(y_true: object, name: str = "y_true") -> np.ndarray:
    labels = _as_1d_float(y_true, name)
    binary = (labels == 0.0) | (labels == 1.0)
    if not bool(binary.all()):
        raise ValueError("y_true must contain only binary 0/1 labels")
    return labels


def _validate_pair(
    y_true: object,
    scores: object,
    *,
    scores_name: str = "scores",
    probability: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    labels = _validate_labels(y_true)
    values = _as_1d_float(scores, scores_name)
    if labels.size != values.size:
        raise ValueError("y_true and scores must have the same length")
    if probability and values.size and bool(((values < 0.0) | (values > 1.0)).any()):
        raise ValueError("probabilities must lie in [0, 1]")
    return labels, values


def _single_class(labels: np.ndarray) -> bool:
    return labels.size == 0 or np.unique(labels).size < 2


def _validate_real_parameter(value: object, name: str, *, lower: float, upper: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not np.isfinite(result) or not lower < result <= upper:
        raise ValueError(f"{name} must satisfy {lower} < {name} <= {upper}")
    return result


def average_precision(y_true: object, scores: object) -> float:
    """Return average precision (area under the PR curve), or NaN if undefined."""
    labels, values = _validate_pair(y_true, scores)
    if _single_class(labels):
        return float("nan")
    order = np.argsort(-values, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = values[order]
    true_positives = np.cumsum(sorted_labels)
    false_positives = np.cumsum(1.0 - sorted_labels)
    group_end = np.empty(sorted_labels.size, dtype=bool)
    group_end[:-1] = sorted_scores[1:] != sorted_scores[:-1]
    group_end[-1] = True
    tp_at = true_positives[group_end]
    fp_at = false_positives[group_end]
    denominators = tp_at + fp_at
    precision = np.divide(tp_at, denominators, out=np.zeros_like(tp_at), where=denominators > 0)
    positives = float(true_positives[-1])
    recall = tp_at / positives
    previous_recall = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - previous_recall) * precision))


def roc_auc(y_true: object, scores: object) -> float:
    """Return the ROC-AUC score, or NaN when only one class is present."""
    labels, values = _validate_pair(y_true, scores)
    if _single_class(labels):
        return float("nan")
    return float(roc_auc_score(labels, values))


def brier_score(y_true: object, probabilities: object) -> float:
    """Return the mean squared error of probabilities, or NaN if single-class."""
    labels, values = _validate_pair(y_true, probabilities, probability=True)
    if _single_class(labels):
        return float("nan")
    return float(brier_score_loss(labels, values))


def log_loss_score(y_true: object, probabilities: object) -> float:
    """Return binary log loss with sklearn-compatible probability clipping."""
    labels, values = _validate_pair(y_true, probabilities, probability=True)
    if _single_class(labels):
        return float("nan")
    return float(log_loss(labels, values))


def calibration_slope_intercept(y_true: object, probabilities: object) -> tuple[float, float]:
    """Fit unpenalized logistic calibration on ``logit(clip(p))``.

    Returns ``(intercept, slope)``. Perfect separation, a degenerate constant
    design or non-convergence returns a pair of NaNs rather than an arbitrary
    finite line.
    """
    labels, values = _validate_pair(y_true, probabilities, probability=True)
    if _single_class(labels):
        return float("nan"), float("nan")
    clipped = np.clip(values, _EPS, 1.0 - _EPS)
    design_values = logit(clipped)
    if float(np.ptp(design_values)) == 0.0:
        return float("nan"), float("nan")
    negative = design_values[labels == 0.0]
    positive = design_values[labels == 1.0]
    if float(negative.max()) < float(positive.min()) or float(positive.max()) < float(
        negative.min()
    ):
        return float("nan"), float("nan")
    design = design_values.reshape(-1, 1)
    model = LogisticRegression(alpha=0.0, solver="lbfgs", max_iter=5000)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(design, labels)
    except ConvergenceWarning, ValueError, FloatingPointError, np.linalg.LinAlgError:
        return float("nan"), float("nan")
    intercept = float(model.intercept_[0])
    slope = float(model.coef_[0, 0])
    if not (np.isfinite(intercept) and np.isfinite(slope)):
        return float("nan"), float("nan")
    return intercept, slope


def lift_at_top_fraction(y_true: object, scores: object, *, fraction: float) -> float:
    """Return precision in the top ``fraction`` of scored rows divided by prevalence."""
    labels, values = _validate_pair(y_true, scores)
    share = _validate_real_parameter(fraction, "fraction", lower=0.0, upper=1.0)
    if _single_class(labels):
        return float("nan")
    count = labels.size
    selected = max(1, int(np.ceil(share * count - 1e-12)))
    order = np.argsort(-values, kind="mergesort")
    precision = float(np.mean(labels[order[:selected]]))
    prevalence = float(np.mean(labels))
    if prevalence <= 0.0:
        return float("nan")
    return precision / prevalence


def recall_at_fpr(y_true: object, scores: object, *, max_fpr: float) -> float:
    """Return the maximum recall whose false-positive rate is at most ``max_fpr``."""
    labels, values = _validate_pair(y_true, scores)
    cap = _validate_real_parameter(max_fpr, "max_fpr", lower=0.0, upper=1.0)
    if _single_class(labels):
        return float("nan")
    positives = float(np.sum(labels == 1.0))
    negatives = float(np.sum(labels == 0.0))
    thresholds = np.concatenate(
        [np.unique(values), np.array([float(np.max(values)) + 1.0], dtype=float)]
    )
    best = 0.0
    for threshold in thresholds:
        predicted = values >= threshold
        false_positive_rate = float(np.sum(predicted & (labels == 0.0))) / negatives
        if false_positive_rate <= cap + _FPR_TOL:
            recall = float(np.sum(predicted & (labels == 1.0))) / positives
            best = max(best, recall)
    return float(best)


def confusion_metrics(
    y_true: object, probabilities: object, *, threshold: float = 0.5
) -> ConfusionMetrics:
    """Compute confusion counts and rates with prediction ``p >= threshold``."""
    labels, values = _validate_pair(y_true, probabilities, probability=True)
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("threshold must be a finite real number")
    cutoff = float(threshold)
    if not np.isfinite(cutoff):
        raise ValueError("threshold must be a finite real number")
    predicted = values >= cutoff
    positive = labels == 1.0
    negative = labels == 0.0
    tp = int(np.sum(predicted & positive))
    fp = int(np.sum(predicted & negative))
    tn = int(np.sum((~predicted) & negative))
    fn = int(np.sum((~predicted) & positive))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    total = tp + fp + tn + fn
    accuracy = float((tp + tn) / total) if total > 0 else float("nan")
    return ConfusionMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        fpr=fpr,
        accuracy=accuracy,
    )
