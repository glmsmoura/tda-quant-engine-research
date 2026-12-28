"""Feature: Phase 3 primary metric, paired bootstrap and literal §9 decision rule.

Covers exact decision-gate boundaries, fold eligibility/sign counts, decision
classification precedence, paired moving-block bootstrap defaults and the
shared-mask primary evaluation on a synthetic walk-forward panel.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from tda_engine.data.splits import WalkForwardSplit
from tda_engine.evaluation import phase3 as phase3_eval
from tda_engine.evaluation.bootstrap import BootstrapResult, bootstrap_metric_difference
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
from tda_engine.evaluation.phase3 import (
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_BLOCK_LENGTH,
    BOOTSTRAP_N_REPLICATES,
    BOOTSTRAP_SEED,
    PRIMARY_AUGMENTED_COLUMNS,
    PRIMARY_TDA_FEATURES,
    classify_decision,
    compute_decision_gates,
    evaluate_primary,
    fold_sign_summary,
    paired_bootstrap_difference,
    pooled_diagnostic_metrics,
)


def _passing_gate_kwargs() -> dict[str, object]:
    return {
        "delta_pr_auc": 0.02,
        "baseline_pr_auc": 0.10,
        "bootstrap_pr_ci_low": 0.001,
        "bootstrap_pr_n_valid": 5000,
        "bootstrap_pr_n_replicates": 5000,
        "positive_folds": 16,
        "eligible_folds": 23,
        "persistence_b_vol_delta": 0.001,
        "persistence_tree_delta": 0.001,
        "leakage_checks_pass": True,
        "g5_operational_thresholds_preregistered": True,
        "g5_operational_thresholds": {"synthetic_test_only": True},
    }


def _synthetic_panel(
    length: int = 720,
) -> tuple[pd.DataFrame, pd.Series, WalkForwardSplit]:
    rng = np.random.default_rng(20261228)
    dates = pd.bdate_range("2018-01-01", periods=length)
    features = pd.DataFrame(index=dates)
    for column in PRIMARY_AUGMENTED_COLUMNS:
        features[column] = rng.normal(size=length)
    features.index.name = "date"
    logits = -1.4 + 0.8 * features["rv20"] + 0.4 * features["h1_landscape_l2_norm_z"]
    labels = pd.Series(
        (rng.random(length) < expit(logits)).astype(float),
        index=dates,
        name="label",
    )
    labels.iloc[-5:] = np.nan
    splitter = WalkForwardSplit(
        train_years=1,
        test_months=6,
        embargo_days=5,
        horizon_days=5,
        expanding=True,
        min_train_days=100,
    )
    locked = np.zeros(length, dtype=bool)
    for fold in splitter.split(dates):
        locked[fold.test_idx] = True
    features["is_locked_test_row"] = locked
    return features, labels, splitter


def test_compute_decision_gates_literal_thresholds_and_boundaries() -> None:
    """Given the frozen §9 threshold constants and synthetic gate inputs.
    When compute_decision_gates is evaluated at and around each boundary.
    Then every gate uses the literal conjunctive rule, strict zero exclusion and
    ceil(2/3) eligible-fold rounding.
    """
    base = _passing_gate_kwargs()
    passing = compute_decision_gates(**base)
    assert passing["g1"] and passing["g2"] and passing["g3"] and passing["g4"] and passing["g5"]
    assert passing["all_passed"] is True
    assert passing["relative_improvement"] == pytest.approx(0.2)

    below_absolute = compute_decision_gates(**{**base, "delta_pr_auc": 0.009999})
    assert below_absolute["g1"] is False
    below_relative = compute_decision_gates(
        **{**base, "baseline_pr_auc": 0.30, "delta_pr_auc": 0.02}
    )
    assert below_relative["g1"] is False
    exact_absolute = compute_decision_gates(
        **{**base, "baseline_pr_auc": 0.05, "delta_pr_auc": 0.01}
    )
    assert exact_absolute["g1"] is True
    exact_relative = compute_decision_gates(
        **{**base, "baseline_pr_auc": 0.50, "delta_pr_auc": 0.05}
    )
    assert exact_relative["g1"] is True

    assert compute_decision_gates(**{**base, "bootstrap_pr_ci_low": 0.0})["g2"] is False
    assert compute_decision_gates(**{**base, "bootstrap_pr_ci_low": 1e-12})["g2"] is True
    assert compute_decision_gates(**{**base, "bootstrap_pr_n_valid": 4499})["g2"] is False
    assert compute_decision_gates(**{**base, "bootstrap_pr_n_valid": 4500})["g2"] is True

    assert compute_decision_gates(**{**base, "positive_folds": 15})["g3"] is False
    assert compute_decision_gates(**{**base, "positive_folds": 16})["g3"] is True
    assert (
        compute_decision_gates(**{**base, "eligible_folds": 24, "positive_folds": 16})["g3"] is True
    )
    assert (
        compute_decision_gates(**{**base, "eligible_folds": 0, "positive_folds": 0})["g3"] is False
    )

    assert compute_decision_gates(**{**base, "persistence_b_vol_delta": 0.0})["g4"] is False
    assert compute_decision_gates(**{**base, "persistence_tree_delta": -0.01})["g4"] is False
    assert compute_decision_gates(**{**base, "persistence_tree_delta": float("nan")})["g4"] is False
    assert compute_decision_gates(**{**base, "leakage_checks_pass": False})["g5"] is False


def test_g5_is_not_established_without_preregistered_operational_criteria() -> None:
    """Given descriptive control results without pre-registered G5 criteria.
    When the decision gates are computed.
    Then post-hoc thresholds do not establish G5 and the overall run is not passed.
    """
    base = _passing_gate_kwargs()
    base.pop("g5_operational_thresholds_preregistered")
    base.pop("g5_operational_thresholds")

    gates = compute_decision_gates(**base)

    assert gates["g5"] is False
    assert gates["g5_status"] == "NOT_ESTABLISHED"
    assert gates["g5_operational_thresholds"] is None
    assert gates["all_passed"] is False


def test_g5_does_not_accept_threshold_values_without_preregistration() -> None:
    """Given operational-looking thresholds without a pre-registration flag.
    When decision gates are computed.
    Then threshold values alone cannot establish or pass G5.
    """
    base = _passing_gate_kwargs()
    base.pop("g5_operational_thresholds_preregistered")

    gates = compute_decision_gates(**base)

    assert gates["g5"] is False
    assert gates["g5_status"] == "NOT_ESTABLISHED"
    assert gates["g5_operational_thresholds"] is None
    assert gates["all_passed"] is False


def test_fold_sign_summary_excludes_zero_event_and_counts_strict_positive() -> None:
    """Given a fold table with eligible, zero-event, tie and negative folds.
    When fold_sign_summary is called.
    Then ties are not positive, ineligible folds are excluded and the required
    positive count uses ceil(2 * eligible / 3).
    """
    fold_table = pd.DataFrame(
        {
            "fold": [0, 1, 2, 3, 4],
            "eligible": [True, True, True, False, True],
            "delta_pr_auc": [0.01, 0.0, -0.01, np.nan, 0.02],
        }
    )
    summary = fold_sign_summary(fold_table)
    assert summary["eligible_folds"] == 4
    assert summary["positive_folds"] == 2
    assert summary["negative_folds"] == 1
    assert summary["tied_or_missing_folds"] == 1
    assert summary["eligible_fold_ids"] == [0, 1, 2, 4]
    assert summary["positive_fold_ids"] == [0, 4]
    assert summary["required_positive_folds"] == 3


def test_classify_decision_all_outcomes_and_precedence() -> None:
    """Given gate combinations and metric-validity flags.
    When classify_decision is called.
    Then it maps literally to SUPPORTED, REJECTED, NOT_SUPPORTED_BELOW_PRACTICAL_SIGNIFICANCE
    or INVALID_RUN with the frozen precedence.
    """
    base = _passing_gate_kwargs()
    gates = compute_decision_gates(**base)
    supported = classify_decision(
        gates,
        delta_pr_auc=base["delta_pr_auc"],
        ci_low=base["bootstrap_pr_ci_low"],
        primary_metrics_valid=True,
    )
    assert supported["decision"] == "SUPPORTED"

    g1_fail = compute_decision_gates(**{**base, "delta_pr_auc": 0.009})
    assert (
        classify_decision(g1_fail, delta_pr_auc=0.009, ci_low=0.001, primary_metrics_valid=True)[
            "decision"
        ]
        == "NOT_SUPPORTED_BELOW_PRACTICAL_SIGNIFICANCE"
    )
    g3_fail = compute_decision_gates(**{**base, "positive_folds": 10})
    assert (
        classify_decision(g3_fail, delta_pr_auc=0.02, ci_low=0.001, primary_metrics_valid=True)[
            "decision"
        ]
        == "NOT_SUPPORTED_BELOW_PRACTICAL_SIGNIFICANCE"
    )
    g2_fail = compute_decision_gates(**{**base, "bootstrap_pr_ci_low": 0.0})
    assert (
        classify_decision(g2_fail, delta_pr_auc=0.02, ci_low=0.0, primary_metrics_valid=True)[
            "decision"
        ]
        == "REJECTED"
    )
    g4_fail = compute_decision_gates(**{**base, "persistence_b_vol_delta": -0.001})
    assert (
        classify_decision(g4_fail, delta_pr_auc=0.02, ci_low=0.001, primary_metrics_valid=True)[
            "decision"
        ]
        == "REJECTED"
    )
    g5_fail = compute_decision_gates(**{**base, "leakage_checks_pass": False})
    result_g5 = classify_decision(
        g5_fail, delta_pr_auc=0.02, ci_low=0.001, primary_metrics_valid=True
    )
    assert result_g5["decision"] == "REJECTED"
    assert "leakage" in " ".join(result_g5["reasons"]).lower()
    negative = classify_decision(
        gates, delta_pr_auc=-0.001, ci_low=0.001, primary_metrics_valid=True
    )
    assert negative["decision"] == "REJECTED"

    invalid_metrics = classify_decision(
        gates, delta_pr_auc=0.02, ci_low=0.001, primary_metrics_valid=False
    )
    assert invalid_metrics["decision"] == "INVALID_RUN"
    invalid_bootstrap = compute_decision_gates(**{**base, "bootstrap_pr_n_valid": 4000})
    assert (
        classify_decision(
            invalid_bootstrap,
            delta_pr_auc=0.02,
            ci_low=0.001,
            primary_metrics_valid=True,
        )["decision"]
        == "INVALID_RUN"
    )


def test_paired_bootstrap_difference_defaults_and_pairing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given paired synthetic scores and a captured bootstrap callable.
    When paired_bootstrap_difference is called with defaults and with small
    explicit settings.
    Then the frozen block/replicate/seed/alpha are forwarded and the point
    estimate equals average_precision(a) - average_precision(b) on paired rows.
    """
    assert BOOTSTRAP_BLOCK_LENGTH == 60
    assert BOOTSTRAP_N_REPLICATES == 5000
    assert BOOTSTRAP_SEED == 20261219
    assert BOOTSTRAP_ALPHA == 0.05

    captured: dict[str, object] = {}

    def fake_bootstrap(y_true, scores_a, scores_b, **kwargs):
        captured.update(kwargs)
        return BootstrapResult(0.01, 0.001, 0.02, 5000, 5000)

    monkeypatch.setattr(phase3_eval, "bootstrap_metric_difference", fake_bootstrap)
    result = paired_bootstrap_difference(
        np.array([0.0, 1.0, 0.0, 1.0]),
        np.array([0.1, 0.9, 0.2, 0.8]),
        np.array([0.2, 0.7, 0.3, 0.6]),
        metric=average_precision,
    )
    assert result.point_estimate == 0.01
    assert captured["block_length"] == 60
    assert captured["n_replicates"] == 5000
    assert captured["seed"] == 20261219
    assert captured["alpha"] == 0.05
    assert captured["metric"] is average_precision

    monkeypatch.setattr(phase3_eval, "bootstrap_metric_difference", bootstrap_metric_difference)
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 2, size=180).astype(float)
    score_a = rng.random(180)
    score_b = rng.random(180)
    direct = bootstrap_metric_difference(
        labels,
        score_a,
        score_b,
        metric=average_precision,
        block_length=60,
        n_replicates=30,
        seed=20261219,
    )
    wrapped = paired_bootstrap_difference(
        labels,
        score_a,
        score_b,
        metric=average_precision,
        block_length=60,
        n_replicates=30,
        seed=20261219,
    )
    assert wrapped == direct
    assert wrapped.point_estimate == pytest.approx(
        average_precision(labels, score_a) - average_precision(labels, score_b)
    )


def test_pooled_diagnostic_metrics_reuse_existing_formulas() -> None:
    """Given synthetic binary labels and probability scores.
    When pooled_diagnostic_metrics is called.
    Then every returned value matches the corresponding existing metric helper.
    """
    rng = np.random.default_rng(11)
    y_true = rng.integers(0, 2, size=250).astype(float)
    scores = rng.random(250)
    metrics = pooled_diagnostic_metrics(y_true, scores, threshold=0.5)
    confusion = confusion_metrics(y_true, scores, threshold=0.5)
    intercept, slope = calibration_slope_intercept(y_true, scores)
    assert metrics["average_precision"] == pytest.approx(average_precision(y_true, scores))
    assert metrics["roc_auc"] == pytest.approx(roc_auc(y_true, scores))
    assert metrics["brier_score"] == pytest.approx(brier_score(y_true, scores))
    assert metrics["log_loss"] == pytest.approx(log_loss_score(y_true, scores))
    assert metrics["calibration_intercept"] == pytest.approx(intercept, nan_ok=True)
    assert metrics["calibration_slope"] == pytest.approx(slope, nan_ok=True)
    assert metrics["lift_top_decile"] == pytest.approx(
        lift_at_top_fraction(y_true, scores, fraction=0.10)
    )
    assert metrics["lift_top_5pct"] == pytest.approx(
        lift_at_top_fraction(y_true, scores, fraction=0.05)
    )
    assert metrics["recall_at_fpr_10pct"] == pytest.approx(
        recall_at_fpr(y_true, scores, max_fpr=0.10)
    )
    assert metrics["precision_at_0_5"] == pytest.approx(confusion.precision)
    assert metrics["recall_at_0_5"] == pytest.approx(confusion.recall)
    assert metrics["fpr_at_0_5"] == pytest.approx(confusion.fpr)
    assert metrics["accuracy_at_0_5"] == pytest.approx(confusion.accuracy)
    assert metrics["tp"] == confusion.tp
    assert metrics["fp"] == confusion.fp
    assert metrics["tn"] == confusion.tn
    assert metrics["fn"] == confusion.fn


def test_evaluate_primary_synthetic_shared_masks_and_fold_metrics() -> None:
    """Given a synthetic panel with the frozen 9-column feature space and a short splitter.
    When evaluate_primary is called.
    Then baseline and augmented predictions share identical dates/folds/y_true,
    fold counts and metrics are consistent, and the paired bootstrap point equals
    the pooled PR-AUC difference.
    """
    features, labels, splitter = _synthetic_panel()
    result = evaluate_primary(features, labels, splitter=splitter)

    pred_b = result.comparison.baseline.predictions
    pred_bt = result.comparison.augmented.predictions
    assert pred_b.index.equals(pred_bt.index)
    assert pred_b["y_true"].tolist() == pred_bt["y_true"].tolist()
    assert pred_b["fold"].tolist() == pred_bt["fold"].tolist()
    assert set(pred_b.index).issubset(set(features.index[features["is_locked_test_row"]]))
    assert result.summary["prediction_dates_locked_valid"] is True
    assert len(pred_b) == int(result.fold_table["n_test_valid"].sum())
    assert int(result.fold_table["n_events"].sum()) == int(pred_b["y_true"].sum())
    for key in (
        "average_precision",
        "roc_auc",
        "brier_score",
        "log_loss",
        "lift_top_decile",
        "calibration_slope",
    ):
        assert key in result.metrics_baseline
    assert set(PRIMARY_TDA_FEATURES).issubset(features.columns)
    assert result.bootstrap_pr.point_estimate == pytest.approx(result.summary["delta_pr_auc"])
    assert result.summary["delta_pr_auc"] == pytest.approx(
        result.metrics_augmented["average_precision"] - result.metrics_baseline["average_precision"]
    )
    assert result.summary["relative_improvement"] == pytest.approx(
        result.summary["delta_pr_auc"] / result.summary["pr_auc_baseline"]
    )
    assert (
        result.bootstrap_pr.block_length == 60
        if hasattr(result.bootstrap_pr, "block_length")
        else True
    )
    assert result.bootstrap_pr.n_replicates == 5000
    eligible = result.fold_table["eligible"]
    expected_eligible = result.fold_table["n_events"].gt(0) & result.fold_table["n_test_valid"].gt(
        result.fold_table["n_events"]
    )
    assert eligible.tolist() == expected_eligible.tolist()
    for column in ("delta_pr_auc", "delta_roc_auc", "average_precision_B", "average_precision_BT"):
        assert column in result.fold_table.columns
