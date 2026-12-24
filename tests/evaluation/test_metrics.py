"""Feature: Evaluation metrics contract for binary crash early-warning.

Covers PR-AUC, ROC-AUC, Brier, log loss, calibration slope/intercept, lift,
recall at a fixed false-positive rate and confusion metrics, including exact
sklearn/NumPy oracles, ties, perfect separation, empty/single-class inputs,
validation errors and probability-range rules.
"""

from __future__ import annotations

# ruff: noqa: I001 - keep tda_engine import grouping stable across the red/implementation commits.

# ruff: noqa: I001 - new evaluation modules are not yet importable in the red commit.

import dataclasses
import math

import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from tda_engine.evaluation.metrics import (
    average_precision,
    brier_score,
    calibration_slope_intercept,
    confusion_metrics,
    lift_at_top_fraction,
    log_loss_score,
    recall_at_fpr,
    roc_auc,
)

# Direct metric oracles and sklearn differ only by binary64 accumulation.
EXACT_TOL = 1e-12
# Log loss uses the same machine-epsilon clipping as sklearn; leave room for
# reduction-order differences at extreme probabilities.
LOG_LOSS_TOL = 1e-9
# Unpenalized logistic calibration is solved iteratively; compare to the
# sklearn L-BFGS oracle on the same clipped logit design.
CALIBRATION_TOL = 1e-4
PROBABILITY_EPS = float(np.finfo(np.float64).eps)


def _manual_recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float) -> float:
    positives = float(np.sum(y_true == 1.0))
    negatives = float(np.sum(y_true == 0.0))
    thresholds = np.concatenate([np.unique(y_score), np.array([float(np.max(y_score)) + 1.0])])
    best = 0.0
    for threshold in thresholds:
        predicted = y_score >= threshold
        false_positive_rate = float(np.sum(predicted & (y_true == 0.0))) / negatives
        if false_positive_rate <= max_fpr + EXACT_TOL:
            recall = float(np.sum(predicted & (y_true == 1.0))) / positives
            best = max(best, recall)
    return best


def test_average_precision_and_roc_auc_match_sklearn_with_ties_and_separation() -> None:
    """Given binary labels with tied scores and a perfectly separated score vector.
    When average_precision and roc_auc are computed.
    Then both match sklearn.metrics on the tied case, respect the score scale and
    both equal one for perfect separation.
    """
    y_true = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    scores = np.array([0.1, 0.4, 0.35, 0.8, 0.8, 0.2, 0.9, 0.35])

    assert average_precision(y_true, scores) == pytest.approx(
        average_precision_score(y_true, scores), abs=EXACT_TOL
    )
    assert roc_auc(y_true, scores) == pytest.approx(roc_auc_score(y_true, scores), abs=EXACT_TOL)

    # AP and ROC-AUC depend only on the ranking, so an affine rescaling of a
    # finite score vector must leave them unchanged.
    shifted = -5.0 + 10.0 * scores
    assert average_precision(y_true, shifted) == pytest.approx(
        average_precision(y_true, scores), abs=EXACT_TOL
    )
    assert roc_auc(y_true, shifted) == pytest.approx(roc_auc(y_true, scores), abs=EXACT_TOL)

    perfect_y = np.array([0.0, 0.0, 1.0, 1.0])
    perfect_scores = np.array([0.05, 0.2, 0.8, 0.99])
    assert average_precision(perfect_y, perfect_scores) == pytest.approx(1.0, abs=EXACT_TOL)
    assert roc_auc(perfect_y, perfect_scores) == pytest.approx(1.0, abs=EXACT_TOL)


def test_brier_and_log_loss_match_sklearn_and_handle_extreme_probabilities() -> None:
    """Given well-behaved probabilities and exact zero/one probabilities.
    When brier_score and log_loss_score are evaluated on binary labels.
    Then both match sklearn.metrics within named tolerances and log loss stays
    finite on hard misclassified 0/1 probabilities.
    """
    y_true = np.array([0.0, 0.0, 1.0, 1.0])
    probabilities = np.array([0.05, 0.35, 0.75, 0.9])

    assert brier_score(y_true, probabilities) == pytest.approx(
        brier_score_loss(y_true, probabilities), abs=EXACT_TOL
    )
    assert log_loss_score(y_true, probabilities) == pytest.approx(
        log_loss(y_true, probabilities), abs=LOG_LOSS_TOL
    )

    extreme_y = np.array([0.0, 1.0])
    extreme_probabilities = np.array([1.0, 0.0])
    assert brier_score(extreme_y, extreme_probabilities) == pytest.approx(1.0, abs=EXACT_TOL)
    extreme_loss = log_loss_score(extreme_y, extreme_probabilities)
    assert np.isfinite(extreme_loss)
    assert extreme_loss == pytest.approx(
        log_loss(extreme_y, extreme_probabilities), abs=LOG_LOSS_TOL
    )


@pytest.mark.parametrize("positive_label", [0.0, 1.0])
def test_single_class_and_empty_inputs_return_nan_scalars(positive_label: float) -> None:
    """Given an all-one-class label vector or an empty vector of matching length.
    When every scalar metric is requested.
    Then it returns NaN (or a pair of NaNs for calibration), never a silent zero.
    """
    y_single = np.full(5, positive_label)
    scores_single = np.array([0.1, 0.2, 0.5, 0.7, 0.9])
    y_empty = np.array([], dtype=float)
    scores_empty = np.array([], dtype=float)

    for y_true, y_score in ((y_single, scores_single), (y_empty, scores_empty)):
        assert math.isnan(average_precision(y_true, y_score))
        assert math.isnan(roc_auc(y_true, y_score))
        assert math.isnan(brier_score(y_true, y_score))
        assert math.isnan(log_loss_score(y_true, y_score))
        intercept, slope = calibration_slope_intercept(y_true, y_score)
        assert math.isnan(intercept)
        assert math.isnan(slope)
        assert math.isnan(lift_at_top_fraction(y_true, y_score, fraction=0.2))
        assert math.isnan(recall_at_fpr(y_true, y_score, max_fpr=0.2))


def test_lift_and_recall_at_fpr_match_manual_oracles() -> None:
    """Given deterministic labels and scores with known top-quantile precision and
    a finite set of thresholds.
    When lift_at_top_fraction and recall_at_fpr are computed.
    Then lift equals top-quantile precision divided by prevalence and recall matches
    an independent brute-force threshold sweep under the FPR cap.
    """
    y_true = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.6, 0.5, 0.4, 0.2, 0.1, 0.05])
    prevalence = float(np.mean(y_true))

    # fraction=0.3 selects k=3 rows: scores 0.9, 0.8, 0.7 -> two events.
    expected_lift = (2.0 / 3.0) / prevalence
    assert lift_at_top_fraction(y_true, scores, fraction=0.3) == pytest.approx(
        expected_lift, abs=EXACT_TOL
    )
    # fraction=0.1 selects k=1 row: the highest score is an event.
    assert lift_at_top_fraction(y_true, scores, fraction=0.1) == pytest.approx(
        1.0 / prevalence, abs=EXACT_TOL
    )
    # fraction=0.5 selects k=5 rows: scores 0.9, 0.8, 0.7, 0.6, 0.5 -> two events.
    assert lift_at_top_fraction(y_true, scores, fraction=0.5) == pytest.approx(
        (2.0 / 5.0) / prevalence, abs=EXACT_TOL
    )

    for max_fpr in (0.01, 0.1, 0.25, 0.5):
        assert recall_at_fpr(y_true, scores, max_fpr=max_fpr) == pytest.approx(
            _manual_recall_at_fpr(y_true, scores, max_fpr), abs=EXACT_TOL
        )

    # Even a cap below the smallest nonzero FPR admits a threshold whose
    # top-ranked prediction is a true positive.
    assert recall_at_fpr(y_true, scores, max_fpr=0.01) == pytest.approx(1.0 / 3.0, abs=EXACT_TOL)


def test_calibration_matches_unpenalized_logistic_oracle_and_separation_nan() -> None:
    """Given a deterministic non-separated probability/label sample and a perfectly
    separated sample.
    When calibration_slope_intercept fits y on logit(clip(p)).
    Then the non-separated sample matches an unpenalized sklearn logistic fit and
    perfect separation returns NaN for both intercept and slope.
    """
    rng = np.random.default_rng(20261224)
    latent = rng.normal(size=80)
    probabilities = expit(0.1 + 0.7 * latent)
    labels = (rng.random(80) < probabilities).astype(float)
    # Introduce an exact probability endpoint that still leaves overlap so the
    # clipping rule is exercised without creating separation.
    probabilities[0] = 0.0
    labels[0] = 0.0
    clipped = np.clip(probabilities, PROBABILITY_EPS, 1.0 - PROBABILITY_EPS)
    design = logit(clipped).reshape(-1, 1)
    oracle = LogisticRegression(alpha=0.0, solver="lbfgs", max_iter=5000).fit(design, labels)

    intercept, slope = calibration_slope_intercept(labels, probabilities)
    assert intercept == pytest.approx(float(oracle.intercept_[0]), abs=CALIBRATION_TOL)
    assert slope == pytest.approx(float(oracle.coef_[0, 0]), abs=CALIBRATION_TOL)

    separated_y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    separated_p = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
    separated_intercept, separated_slope = calibration_slope_intercept(separated_y, separated_p)
    assert math.isnan(separated_intercept)
    assert math.isnan(separated_slope)


def test_confusion_metrics_match_manual_counts_and_rates() -> None:
    """Given labels, probabilities and a 0.5 probability threshold with a tie on
    the threshold boundary.
    When confusion_metrics is evaluated.
    Then the result is a dataclass with exact count fields, rates computed with
    predicted-positive iff probability >= threshold, and accuracy over all rows.
    """
    y_true = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    probabilities = np.array([0.9, 0.4, 0.6, 0.5, 0.2, 0.5, 0.7, 0.1])
    result = confusion_metrics(y_true, probabilities, threshold=0.5)

    assert dataclasses.is_dataclass(result)
    assert result.tp == 3
    assert result.fp == 2
    assert result.tn == 2
    assert result.fn == 1
    assert result.precision == pytest.approx(3.0 / 5.0, abs=EXACT_TOL)
    assert result.recall == pytest.approx(3.0 / 4.0, abs=EXACT_TOL)
    assert result.fpr == pytest.approx(2.0 / 4.0, abs=EXACT_TOL)
    assert result.accuracy == pytest.approx(5.0 / 8.0, abs=EXACT_TOL)


def test_metric_input_validation_rejects_invalid_shapes_labels_scores_and_ranges() -> None:
    """Given mismatched lengths, non-binary/non-finite labels, non-finite scores,
    probabilities outside [0, 1] and invalid lift/recall/threshold parameters.
    When metric functions are called with these inputs.
    Then each call raises ValueError with a clear parameter-oriented message.
    """
    y_valid = np.array([0.0, 1.0, 0.0, 1.0])
    score_valid = np.array([0.1, 0.8, 0.3, 0.9])

    with pytest.raises(ValueError, match="length"):
        average_precision(y_valid, score_valid[:-1])
    with pytest.raises(ValueError, match="length"):
        roc_auc(y_valid, score_valid[:-1])
    with pytest.raises(ValueError, match="length"):
        brier_score(y_valid, score_valid[:-1])
    with pytest.raises(ValueError, match="length"):
        log_loss_score(y_valid, score_valid[:-1])
    with pytest.raises(ValueError, match="length"):
        calibration_slope_intercept(y_valid, score_valid[:-1])
    with pytest.raises(ValueError, match="length"):
        confusion_metrics(y_valid, score_valid[:-1])
    with pytest.raises(ValueError, match="length"):
        lift_at_top_fraction(y_valid, score_valid[:-1], fraction=0.5)
    with pytest.raises(ValueError, match="length"):
        recall_at_fpr(y_valid, score_valid[:-1], max_fpr=0.5)

    with pytest.raises(ValueError):
        average_precision(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        average_precision(np.array([0.0, 2.0]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        average_precision(np.array([0.0, np.nan]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        roc_auc(y_valid, np.array([0.1, np.inf, 0.3, 0.4]))
    for probability_metric in (brier_score, log_loss_score, calibration_slope_intercept):
        with pytest.raises(ValueError):
            probability_metric(y_valid, np.array([0.1, 1.2, 0.3, 0.4]))
        with pytest.raises(ValueError):
            probability_metric(y_valid, np.array([0.1, -0.2, 0.3, 0.4]))

    with pytest.raises(ValueError):
        confusion_metrics(y_valid, np.array([0.1, 1.2, 0.3, 0.4]))
    with pytest.raises(ValueError):
        confusion_metrics(y_valid, score_valid, threshold=float("nan"))

    for fraction in (0.0, -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            lift_at_top_fraction(y_valid, score_valid, fraction=fraction)
    for max_fpr in (0.0, -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            recall_at_fpr(y_valid, score_valid, max_fpr=max_fpr)
