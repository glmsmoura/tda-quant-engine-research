"""Phase 3 pre-registered walk-forward evaluation, controls, episodes and sensitivities.

This module implements the frozen protocol in ``docs/ANALYSIS_PLAN.md``
(v1.0.2) on top of the frozen Phase 2 artifacts. It reuses existing metric,
bootstrap, control, label and TDA building blocks and introduces no alternative
features, hyperparameters or decision criteria.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tda_engine.data.splits import Fold, WalkForwardSplit
from tda_engine.evaluation.bootstrap import BootstrapResult, bootstrap_metric_difference
from tda_engine.evaluation.controls import (
    _fit_and_predict,
    _positive_probabilities,
    build_model,
    evaluate_feature_sets,
    permute_labels_in_blocks,
    shuffled_kfold_evaluate,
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
from tda_engine.features.market import (
    DEFAULT_NORMALIZATION_MIN_PERIODS,
    DEFAULT_NORMALIZATION_WINDOW,
    PRIMARY_TDA_COLUMNS,
    extract_primary_tda,
)
from tda_engine.synthetic.surrogates import (
    garch_t_returns,
    iaaft_surrogate,
    moving_block_bootstrap,
    phase_randomized_surrogate,
)

ANALYSIS_PLAN_VERSION = "1.0.2"

BASELINE_COLUMNS: tuple[str, ...] = (
    "rv20",
    "rv60",
    "vix_log",
    "corr_mean_60",
    "corr_eig1_60",
    "csd_ar1_60",
    "csd_var_60",
)
B_VOL_COLUMNS: tuple[str, ...] = ("rv20", "rv60", "vix_log")
PRIMARY_TDA_FEATURES: tuple[str, ...] = (
    "h1_landscape_l2_norm_z",
    "h1_wasserstein2_prev_z",
)
PRIMARY_AUGMENTED_COLUMNS: tuple[str, ...] = (
    *BASELINE_COLUMNS,
    *PRIMARY_TDA_FEATURES,
)
RAW_TDA_FEATURES: tuple[str, ...] = (
    "h1_landscape_l2_norm",
    "h1_wasserstein2_prev",
)

EXPECTED_FOLD_COUNT = 38
EXPECTED_LOCKED_ROWS = 4772
EXPECTED_PRE_TEST_ROWS = 1258
EXPECTED_VALID_ROWS = 4752
EXPECTED_MISSING_LABEL_ROWS = 20
EXPECTED_EVENTS = 486
EXPECTED_ZERO_EVENT_FOLDS: tuple[int, ...] = (
    3,
    6,
    10,
    11,
    12,
    14,
    16,
    17,
    18,
    19,
    22,
    23,
    26,
    31,
    35,
)
EXPECTED_EVENT_COUNTS_BY_FOLD: tuple[int, ...] = (
    28,
    74,
    36,
    0,
    34,
    2,
    0,
    38,
    6,
    2,
    0,
    0,
    0,
    2,
    0,
    33,
    0,
    0,
    0,
    0,
    16,
    28,
    0,
    0,
    35,
    6,
    0,
    12,
    43,
    31,
    1,
    0,
    3,
    4,
    33,
    0,
    4,
    15,
)
EXPECTED_ELIGIBLE_FOLDS: tuple[int, ...] = (
    0,
    1,
    2,
    4,
    5,
    7,
    8,
    9,
    13,
    15,
    20,
    21,
    24,
    25,
    27,
    28,
    29,
    30,
    32,
    33,
    34,
    36,
    37,
)

BOOTSTRAP_BLOCK_LENGTH = 60
BOOTSTRAP_N_REPLICATES = 5000
BOOTSTRAP_SEED = 20261219
BOOTSTRAP_ALPHA = 0.05
BOOTSTRAP_MIN_VALID = 4500

G1_MIN_DELTA_PR_AUC = 0.01
G1_MIN_RELATIVE_IMPROVEMENT = 0.10

SHUFFLED_KFOLD_N_SPLITS = 5
SHUFFLED_KFOLD_SEED = 0

PERMUTATION_BLOCK_LENGTH = 60
PERMUTATION_SEEDS: tuple[int, ...] = tuple(range(20262219, 20262239))
CONTROL_DELTA_LIMIT = 0.01
PERMUTATION_MAX_PR_AUC_BT = 0.5
PERMUTATION_MAX_ROC_AUC = 0.65

SURROGATE_BLOCK_LENGTH = 60
SURROGATE_METHODS: tuple[str, ...] = (
    "phase_randomized",
    "iaaft",
    "moving_block_bootstrap",
    "garch_t",
)
SURROGATE_SEEDS: dict[str, tuple[int, ...]] = {
    "phase_randomized": (20263219, 20263220, 20263221),
    "iaaft": (20264219, 20264220, 20264221),
    "moving_block_bootstrap": (20265219, 20265220, 20265221),
    "garch_t": (20266219, 20266220, 20266221),
}

EPISODE_RULES: tuple[str, ...] = (
    "B_top10",
    "B_top5",
    "B_T_top10",
    "B_T_top5",
    "feature_landscape_p90",
    "feature_wasserstein_p90",
)
EPISODE_FEATURE_RULES: dict[str, tuple[str, str]] = {
    "feature_landscape_p90": ("h1_landscape_l2_norm_z", "h1_landscape_l2_norm_z_p90"),
    "feature_wasserstein_p90": ("h1_wasserstein2_prev_z", "h1_wasserstein2_prev_z_p90"),
}
EPISODE_SCORE_RULES: dict[str, tuple[str, str]] = {
    "B_top10": ("B", "logistic_B_top10"),
    "B_top5": ("B", "logistic_B_top5"),
    "B_T_top10": ("B_T", "logistic_BT_top10"),
    "B_T_top5": ("B_T", "logistic_BT_top5"),
}
EPISODE_SEARCH_SESSIONS = 252

THRESHOLD_COLUMNS: tuple[str, ...] = (
    "logistic_B_top10",
    "logistic_B_top5",
    "logistic_BT_top10",
    "logistic_BT_top5",
    "h1_landscape_l2_norm_z_p90",
    "h1_wasserstein2_prev_z_p90",
)


@dataclass(frozen=True)
class PrimaryEvaluationResult:
    """Primary shared-mask walk-forward comparison with fold and bootstrap detail."""

    comparison: Any
    summary: dict[str, Any]
    fold_table: pd.DataFrame
    metrics_baseline: dict[str, Any]
    metrics_augmented: dict[str, Any]
    bootstrap_pr: BootstrapResult
    bootstrap_roc: BootstrapResult
    fold_signs: dict[str, Any]


@dataclass(frozen=True)
class EpisodeDiagnosticsResult:
    """Per-episode detection diagnostics, feature timing and missed-rule lists."""

    diagnostics: pd.DataFrame
    feature_timing: pd.DataFrame
    missed_by_rule: dict[str, list[int]]


def frozen_splitter() -> WalkForwardSplit:
    """Return the frozen §6.1 walk-forward splitter."""
    return WalkForwardSplit(
        train_years=5,
        test_months=6,
        embargo_days=20,
        horizon_days=20,
        expanding=True,
        min_train_days=252,
    )


def _require_bool_column(features: pd.DataFrame, column: str, *, mask: bool) -> np.ndarray:
    if column not in features.columns:
        kind = "mask" if mask else "locked-row"
        raise ValueError(f"features missing required {kind} column {column!r}")
    try:
        return features[column].to_numpy(dtype=bool)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"features column {column!r} must be boolean") from exc


def _same_date(left: object, right: object) -> bool:
    try:
        return bool(pd.Timestamp(left) == pd.Timestamp(right))
    except TypeError, ValueError:
        return False


def validate_design(
    features: pd.DataFrame,
    labels: pd.Series,
    fold_params: pd.DataFrame,
    *,
    splitter: WalkForwardSplit | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Validate frozen date/fold alignment, masks and expected Phase 3 counts."""
    if not isinstance(features, pd.DataFrame):
        raise ValueError("features must be a pandas DataFrame")
    if not isinstance(labels, pd.Series):
        raise ValueError("labels must be a pandas Series")
    if not isinstance(fold_params, pd.DataFrame):
        raise ValueError("fold_params must be a pandas DataFrame")
    index = features.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("features index must be a DatetimeIndex")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("features dates must be unique and increasing")
    if not labels.index.equals(index):
        raise ValueError("labels index must match features dates")

    locked = _require_bool_column(features, "is_locked_test_row", mask=False)
    mask_b = _require_bool_column(features, "mask_B", mask=True)
    mask_t = _require_bool_column(features, "mask_T_primary", mask=True)
    mask_bt = _require_bool_column(features, "mask_B_T_primary", mask=True)
    if not np.array_equal(mask_b[locked], mask_bt[locked]):
        raise ValueError("baseline and B+T masks differ on locked test rows: mask mismatch")
    if not np.array_equal(mask_bt[locked], mask_b[locked] & mask_t[locked]):
        raise ValueError("B+T mask does not equal B & T on locked test rows: mask mismatch")

    active_splitter = frozen_splitter() if splitter is None else splitter
    folds = list(active_splitter.split(index))
    fold_ids = [int(fold.fold) for fold in folds]
    if len(fold_params) != len(folds):
        raise ValueError(
            f"fold parameter count mismatch: expected {len(folds)} folds, got {len(fold_params)}"
        )
    if "fold" not in fold_params.columns:
        raise ValueError("fold_params missing 'fold' column")
    sorted_params = fold_params.sort_values("fold").reset_index(drop=True)
    if sorted_params["fold"].tolist() != fold_ids:
        raise ValueError("fold ids in fold_params disagree with splitter folds")
    required_params = {"test_start", "test_end", "train_rows", "test_rows"}
    missing_params = required_params.difference(fold_params.columns)
    if missing_params:
        raise ValueError(f"fold_params missing columns: {sorted(missing_params)}")
    for fold, (_, row) in zip(folds, sorted_params.iterrows(), strict=True):
        fold_id = int(fold.fold)
        if not _same_date(row["test_start"], fold.test_start):
            raise ValueError(f"fold {fold_id} test_start mismatch with splitter")
        if not _same_date(row["test_end"], fold.test_end):
            raise ValueError(f"fold {fold_id} test_end mismatch with splitter")
        if int(row["test_rows"]) != int(fold.n_test):
            raise ValueError(f"fold {fold_id} test_rows mismatch with splitter")
        if int(row["train_rows"]) != int(fold.n_train):
            raise ValueError(f"fold {fold_id} train_rows mismatch with splitter")

    union_test = np.zeros(len(index), dtype=bool)
    for fold in folds:
        union_test[np.asarray(fold.test_idx, dtype=int)] = True
    if not np.array_equal(union_test, locked):
        raise ValueError("is_locked_test_row must equal the union of walk-forward test rows")

    label_values = labels.to_numpy(dtype=float)
    valid_locked = locked & np.isfinite(label_values)
    locked_rows = int(locked.sum())
    pre_test_rows = int((~locked).sum())
    valid_label_rows = int(valid_locked.sum())
    missing_label_rows = locked_rows - valid_label_rows
    events = int((label_values[valid_locked] == 1.0).sum())

    fold_records: list[dict[str, Any]] = []
    min_gap = None
    for fold in folds:
        fold_id = int(fold.fold)
        positions = np.asarray(fold.test_idx, dtype=int)
        locked_positions = positions[locked[positions]]
        fold_labels = label_values[locked_positions]
        fold_valid = np.isfinite(fold_labels)
        n_valid = int(fold_valid.sum())
        n_events = int((fold_labels[fold_valid] == 1.0).sum())
        n_non_events = n_valid - n_events
        eligible = bool(n_events > 0 and n_non_events > 0)
        fold_records.append(
            {
                "fold": fold_id,
                "train_start": str(fold.train_start.date()),
                "train_end": str(fold.train_end.date()),
                "test_start": str(fold.test_start.date()),
                "test_end": str(fold.test_end.date()),
                "train_rows": int(fold.n_train),
                "test_rows": int(fold.n_test),
                "locked_rows": int(locked_positions.size),
                "valid_label_rows": n_valid,
                "n_events": n_events,
                "n_non_events": n_non_events,
                "event_rate": float(n_events / n_valid) if n_valid > 0 else float("nan"),
                "single_class": not eligible,
                "eligible": eligible,
            }
        )
        gap = int(positions[0] - int(np.asarray(fold.train_idx, dtype=int)[-1]))
        min_gap = gap if min_gap is None else min(min_gap, gap)

    fold_table = pd.DataFrame(fold_records)
    events_by_fold = [int(value) for value in fold_table["n_events"].tolist()]
    zero_event_folds = [
        int(fold_id)
        for fold_id, n_events in zip(
            fold_table["fold"].tolist(), fold_table["n_events"].tolist(), strict=True
        )
        if int(n_events) == 0
    ]
    eligible_folds = [
        int(fold_id)
        for fold_id, eligible in zip(
            fold_table["fold"].tolist(), fold_table["eligible"].tolist(), strict=True
        )
        if bool(eligible)
    ]
    summary: dict[str, Any] = {
        "fold_count": len(folds),
        "locked_rows": locked_rows,
        "pre_test_rows": pre_test_rows,
        "valid_label_rows": valid_label_rows,
        "missing_label_rows": missing_label_rows,
        "events": events,
        "event_rate": float(events / valid_label_rows) if valid_label_rows > 0 else float("nan"),
        "masks_identical_locked": True,
        "min_gap_sessions": 0 if min_gap is None else int(min_gap),
        "fold_table": fold_table,
        "events_by_fold": events_by_fold,
        "zero_event_folds": zero_event_folds,
        "eligible_folds": eligible_folds,
        "dates": int(len(index)),
    }

    if strict:
        expected = {
            "fold_count": EXPECTED_FOLD_COUNT,
            "locked_rows": EXPECTED_LOCKED_ROWS,
            "pre_test_rows": EXPECTED_PRE_TEST_ROWS,
            "valid_label_rows": EXPECTED_VALID_ROWS,
            "missing_label_rows": EXPECTED_MISSING_LABEL_ROWS,
            "events": EXPECTED_EVENTS,
        }
        for key, value in expected.items():
            if summary[key] != value:
                raise ValueError(
                    f"strict design check failed for {key}: expected {value}, got {summary[key]}"
                )
        if tuple(events_by_fold) != EXPECTED_EVENT_COUNTS_BY_FOLD:
            raise ValueError("strict design check failed: per-fold event counts changed")
        if tuple(zero_event_folds) != EXPECTED_ZERO_EVENT_FOLDS:
            raise ValueError("strict design check failed: zero-event folds changed")
        if tuple(eligible_folds) != EXPECTED_ELIGIBLE_FOLDS:
            raise ValueError("strict design check failed: eligible folds changed")
        if summary["min_gap_sessions"] < (
            int(active_splitter.horizon_days) + int(active_splitter.embargo_days)
        ):
            raise ValueError("strict design check failed: fold gap below purge plus embargo")
    return summary


def pooled_diagnostic_metrics(
    y_true: object,
    score: object,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute all pooled discrimination, calibration and confusion diagnostics."""
    labels = np.asarray(y_true, dtype=float)
    scores = np.asarray(score, dtype=float)
    intercept, slope = calibration_slope_intercept(labels, scores)
    confusion = confusion_metrics(labels, scores, threshold=threshold)
    return {
        "average_precision": average_precision(labels, scores),
        "roc_auc": roc_auc(labels, scores),
        "brier_score": brier_score(labels, scores),
        "log_loss": log_loss_score(labels, scores),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "lift_top_decile": lift_at_top_fraction(labels, scores, fraction=0.10),
        "lift_top_5pct": lift_at_top_fraction(labels, scores, fraction=0.05),
        "recall_at_fpr_10pct": recall_at_fpr(labels, scores, max_fpr=0.10),
        "precision_at_0_5": confusion.precision,
        "recall_at_0_5": confusion.recall,
        "fpr_at_0_5": confusion.fpr,
        "accuracy_at_0_5": confusion.accuracy,
        "tp": confusion.tp,
        "fp": confusion.fp,
        "tn": confusion.tn,
        "fn": confusion.fn,
    }


def paired_bootstrap_difference(
    y_true: object,
    scores_a: object,
    scores_b: object,
    *,
    metric: Any = average_precision,
    block_length: int = BOOTSTRAP_BLOCK_LENGTH,
    n_replicates: int = BOOTSTRAP_N_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = BOOTSTRAP_ALPHA,
) -> BootstrapResult:
    """Paired moving-block bootstrap for ``metric(scores_a) - metric(scores_b)``."""
    return bootstrap_metric_difference(
        y_true,
        scores_a,
        scores_b,
        metric=metric,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=seed,
        alpha=alpha,
    )


def compute_decision_gates(
    *,
    delta_pr_auc: float,
    baseline_pr_auc: float,
    bootstrap_pr_ci_low: float,
    bootstrap_pr_n_valid: int,
    bootstrap_pr_n_replicates: int,
    positive_folds: int,
    eligible_folds: int,
    persistence_b_vol_delta: float,
    persistence_tree_delta: float,
    leakage_checks_pass: bool,
    g5_operational_thresholds_preregistered: bool = False,
    g5_operational_thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the literal five §9 gates without alternative criteria."""
    delta = float(delta_pr_auc)
    baseline = float(baseline_pr_auc)
    relative = delta / baseline if np.isfinite(baseline) and baseline > 0.0 else float("nan")
    g1 = bool(np.isfinite(delta) and delta >= G1_MIN_DELTA_PR_AUC)
    g1 = bool(g1 and np.isfinite(relative) and relative >= G1_MIN_RELATIVE_IMPROVEMENT)

    ci_low = float(bootstrap_pr_ci_low)
    n_valid = int(bootstrap_pr_n_valid)
    g2 = bool(np.isfinite(ci_low) and ci_low > 0.0 and n_valid >= BOOTSTRAP_MIN_VALID)

    eligible = int(eligible_folds)
    required_positive = math.ceil((2 * eligible) / 3) if eligible > 0 else 0
    g3 = bool(
        eligible > 0
        and int(positive_folds) >= required_positive
        and int(positive_folds) <= eligible
    )

    b_vol_delta = float(persistence_b_vol_delta)
    tree_delta = float(persistence_tree_delta)
    g4 = bool(
        np.isfinite(b_vol_delta)
        and b_vol_delta > 0.0
        and np.isfinite(tree_delta)
        and tree_delta > 0.0
    )
    g5_established = bool(
        g5_operational_thresholds_preregistered and g5_operational_thresholds is not None
    )
    g5 = bool(g5_established and leakage_checks_pass)
    g5_status = "PASS" if g5 else "FAIL" if g5_established else "NOT_ESTABLISHED"
    g5_thresholds = g5_operational_thresholds if g5_established else None
    all_passed = bool(g1 and g2 and g3 and g4 and g5)
    return {
        "g1": g1,
        "g2": g2,
        "g3": g3,
        "g4": g4,
        "g5": g5,
        "g5_status": g5_status,
        "g5_operational_thresholds": dict(g5_thresholds) if g5_thresholds is not None else None,
        "all_passed": all_passed,
        "relative_improvement": relative,
        "required_positive_folds": required_positive,
        "bootstrap_n_valid": n_valid,
        "bootstrap_n_replicates": int(bootstrap_pr_n_replicates),
    }


def fold_sign_summary(fold_table: pd.DataFrame) -> dict[str, Any]:
    """Count strict positive/negative PR-AUC deltas over eligible folds only."""
    if "fold" not in fold_table.columns:
        raise ValueError("fold_table must contain a fold column")
    eligible_mask = fold_table["eligible"].astype(bool)
    eligible_rows = fold_table.loc[eligible_mask]
    values = eligible_rows["delta_pr_auc"].astype(float)
    positive_mask = values > 0.0
    negative_mask = values < 0.0
    positive_ids = [int(fold) for fold in eligible_rows.loc[positive_mask, "fold"].tolist()]
    negative_ids = [int(fold) for fold in eligible_rows.loc[negative_mask, "fold"].tolist()]
    eligible_ids = [int(fold) for fold in eligible_rows["fold"].tolist()]
    positive = int(positive_mask.sum())
    negative = int(negative_mask.sum())
    tied_or_missing = int(len(eligible_rows) - positive - negative)
    eligible_count = len(eligible_rows)
    required_positive = math.ceil((2 * eligible_count) / 3) if eligible_count > 0 else 0
    return {
        "eligible_folds": eligible_count,
        "positive_folds": positive,
        "negative_folds": negative,
        "tied_or_missing_folds": tied_or_missing,
        "required_positive_folds": required_positive,
        "eligible_fold_ids": eligible_ids,
        "positive_fold_ids": positive_ids,
        "negative_fold_ids": negative_ids,
    }


def classify_decision(
    gates: Mapping[str, Any],
    *,
    delta_pr_auc: float,
    ci_low: float,
    primary_metrics_valid: bool,
) -> dict[str, Any]:
    """Map gates and validity flags to the frozen decision with precedence."""
    reasons: list[str] = []
    delta = float(delta_pr_auc)
    lower = float(ci_low)
    n_valid = int(gates.get("bootstrap_n_valid", 0))
    if not primary_metrics_valid:
        reasons.append("primary metrics are invalid or non-finite")
        return {"decision": "INVALID_RUN", "reasons": reasons}
    if n_valid < BOOTSTRAP_MIN_VALID:
        reasons.append(f"bootstrap valid replicates {n_valid} below minimum {BOOTSTRAP_MIN_VALID}")
        return {"decision": "INVALID_RUN", "reasons": reasons}
    if not bool(gates.get("g5", False)):
        if gates.get("g5_status") == "NOT_ESTABLISHED":
            reasons.append("G5 not established: operational criteria were not pre-registered")
        else:
            reasons.append("leakage or negative-control check failed")
    if not np.isfinite(delta) or delta <= 0.0:
        reasons.append("Delta_PR_AUC <= 0 or non-finite")
    if not np.isfinite(lower) or lower <= 0.0:
        reasons.append("95% bootstrap CI lower bound <= 0")
    if not bool(gates.get("g4", False)):
        reasons.append("incremental gain did not persist against B_vol and secondary tree")
    if reasons:
        return {"decision": "REJECTED", "reasons": reasons}
    if not bool(gates.get("g1", False)):
        reasons.append("point improvement below absolute or relative practical threshold")
    if not bool(gates.get("g3", False)):
        reasons.append("positive fold share below two-thirds of eligible folds")
    if reasons:
        return {
            "decision": "NOT_SUPPORTED_BELOW_PRACTICAL_SIGNIFICANCE",
            "reasons": reasons,
        }
    if not bool(gates.get("g2", False)):
        reasons.append("95% bootstrap CI criterion not met")
        return {"decision": "REJECTED", "reasons": reasons}
    if not bool(gates.get("all_passed", False)):
        reasons.append("not all frozen §9 gates passed")
        return {"decision": "REJECTED", "reasons": reasons}
    reasons.append("all frozen §9 gates passed")
    return {"decision": "SUPPORTED", "reasons": reasons}


def build_fold_diagnostic_table(
    predictions_b: pd.DataFrame,
    predictions_bt: pd.DataFrame,
    folds: Sequence[Fold],
) -> pd.DataFrame:
    """Build per-fold counts and PR/ROC metric deltas from aligned predictions."""
    if not predictions_b.index.equals(predictions_bt.index):
        raise ValueError("baseline and augmented predictions must share identical dates")
    records: list[dict[str, Any]] = []
    for fold in folds:
        fold_id = int(fold.fold)
        mask = predictions_b["fold"].to_numpy(dtype=int) == fold_id
        y_true = predictions_b.loc[mask, "y_true"].to_numpy(dtype=float)
        score_b = predictions_b.loc[mask, "score"].to_numpy(dtype=float)
        score_bt = predictions_bt.loc[mask, "score"].to_numpy(dtype=float)
        n_test_valid = int(y_true.size)
        n_events = int((y_true == 1.0).sum())
        n_non_events = n_test_valid - n_events
        eligible = bool(n_events > 0 and n_non_events > 0)
        ap_b = average_precision(y_true, score_b) if n_test_valid else float("nan")
        ap_bt = average_precision(y_true, score_bt) if n_test_valid else float("nan")
        roc_b = roc_auc(y_true, score_b) if n_test_valid else float("nan")
        roc_bt = roc_auc(y_true, score_bt) if n_test_valid else float("nan")
        records.append(
            {
                "fold": fold_id,
                "test_start": str(fold.test_start.date()),
                "test_end": str(fold.test_end.date()),
                "n_test_valid": n_test_valid,
                "n_events": n_events,
                "n_non_events": n_non_events,
                "event_rate": float(n_events / n_test_valid) if n_test_valid else float("nan"),
                "eligible": eligible,
                "average_precision_B": ap_b,
                "average_precision_BT": ap_bt,
                "delta_pr_auc": ap_bt - ap_b,
                "roc_auc_B": roc_b,
                "roc_auc_BT": roc_bt,
                "delta_roc_auc": roc_bt - roc_b,
            }
        )
    return pd.DataFrame(records)


def evaluate_primary(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    splitter: WalkForwardSplit | None = None,
    threshold: float = 0.5,
) -> PrimaryEvaluationResult:
    """Run the pre-registered shared-mask B versus B+T walk-forward comparison."""
    active_splitter = frozen_splitter() if splitter is None else splitter
    comparison = evaluate_feature_sets(
        features,
        labels,
        BASELINE_COLUMNS,
        PRIMARY_AUGMENTED_COLUMNS,
        model="logistic",
        splitter=active_splitter,
        threshold=threshold,
    )
    predictions_b = comparison.baseline.predictions
    predictions_bt = comparison.augmented.predictions
    if not predictions_b.index.equals(predictions_bt.index):
        raise ValueError("baseline and augmented predictions must share identical dates")
    folds = list(active_splitter.split(features.index))
    fold_table = build_fold_diagnostic_table(predictions_b, predictions_bt, folds)

    y_true = predictions_b["y_true"].to_numpy(dtype=float)
    score_b = predictions_b["score"].to_numpy(dtype=float)
    score_bt = predictions_bt["score"].to_numpy(dtype=float)
    metrics_baseline = pooled_diagnostic_metrics(y_true, score_b, threshold=threshold)
    metrics_augmented = pooled_diagnostic_metrics(y_true, score_bt, threshold=threshold)
    pr_baseline = float(metrics_baseline["average_precision"])
    pr_augmented = float(metrics_augmented["average_precision"])
    delta_pr = float(pr_augmented - pr_baseline)
    relative = (
        delta_pr / pr_baseline if np.isfinite(pr_baseline) and pr_baseline > 0 else float("nan")
    )
    delta_roc = float(metrics_augmented["roc_auc"] - metrics_baseline["roc_auc"])

    bootstrap_pr = paired_bootstrap_difference(
        y_true,
        score_bt,
        score_b,
        metric=average_precision,
    )
    bootstrap_roc = paired_bootstrap_difference(
        y_true,
        score_bt,
        score_b,
        metric=roc_auc,
    )

    if "is_locked_test_row" in features.columns:
        locked = features["is_locked_test_row"].reindex(predictions_b.index)
        locked_ok = bool(locked.notna().all() and locked.astype(bool).all())
    else:
        locked_ok = False
    labels_pred = labels.reindex(predictions_b.index)
    labels_ok = bool(labels_pred.notna().all())
    targets_match = bool(
        labels_ok
        and np.array_equal(
            labels_pred.to_numpy(dtype=float),
            predictions_b["y_true"].to_numpy(dtype=float),
        )
    )
    prediction_dates_locked_valid = bool(locked_ok and labels_ok and targets_match)
    summary: dict[str, Any] = {
        "prediction_dates_locked_valid": prediction_dates_locked_valid,
        "rows": int(len(predictions_b)),
        "events": int(y_true.sum()),
        "pr_auc_baseline": pr_baseline,
        "pr_auc_augmented": pr_augmented,
        "delta_pr_auc": delta_pr,
        "relative_improvement": float(relative),
        "roc_auc_baseline": float(metrics_baseline["roc_auc"]),
        "roc_auc_augmented": float(metrics_augmented["roc_auc"]),
        "delta_roc_auc": delta_roc,
        "bootstrap_pr_point": float(bootstrap_pr.point_estimate),
        "bootstrap_pr_ci_low": float(bootstrap_pr.ci_low),
        "bootstrap_pr_ci_high": float(bootstrap_pr.ci_high),
        "bootstrap_pr_n_valid": int(bootstrap_pr.n_valid),
        "bootstrap_pr_n_replicates": int(bootstrap_pr.n_replicates),
        "bootstrap_roc_point": float(bootstrap_roc.point_estimate),
        "bootstrap_roc_ci_low": float(bootstrap_roc.ci_low),
        "bootstrap_roc_ci_high": float(bootstrap_roc.ci_high),
        "bootstrap_roc_n_valid": int(bootstrap_roc.n_valid),
        "bootstrap_roc_n_replicates": int(bootstrap_roc.n_replicates),
    }
    return PrimaryEvaluationResult(
        comparison=comparison,
        summary=summary,
        fold_table=fold_table,
        metrics_baseline=metrics_baseline,
        metrics_augmented=metrics_augmented,
        bootstrap_pr=bootstrap_pr,
        bootstrap_roc=bootstrap_roc,
        fold_signs=fold_sign_summary(fold_table),
    )


def evaluate_shuffled_control(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    purged_baseline_metrics: Mapping[str, Any],
    purged_augmented_metrics: Mapping[str, Any],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run the frozen shuffled k-fold negative control for B and B+T."""
    baseline = shuffled_kfold_evaluate(
        features,
        labels,
        model="logistic",
        feature_columns=BASELINE_COLUMNS,
        n_splits=SHUFFLED_KFOLD_N_SPLITS,
        seed=SHUFFLED_KFOLD_SEED,
        threshold=threshold,
    )
    augmented = shuffled_kfold_evaluate(
        features,
        labels,
        model="logistic",
        feature_columns=PRIMARY_AUGMENTED_COLUMNS,
        n_splits=SHUFFLED_KFOLD_N_SPLITS,
        seed=SHUFFLED_KFOLD_SEED,
        threshold=threshold,
    )
    pred_b = baseline.predictions
    pred_bt = augmented.predictions
    same_rows = bool(pred_b.index.equals(pred_bt.index))
    if same_rows:
        same_rows = bool(
            np.array_equal(
                pred_b["y_true"].to_numpy(dtype=float),
                pred_bt["y_true"].to_numpy(dtype=float),
            )
        )
        same_rows = bool(same_rows and np.array_equal(pred_b["fold"], pred_bt["fold"]))
    shuffled_baseline = dict(baseline.pooled_metrics)
    shuffled_augmented = dict(augmented.pooled_metrics)
    delta_pr = float(
        shuffled_augmented["average_precision"] - shuffled_baseline["average_precision"]
    )
    delta_roc = float(shuffled_augmented["roc_auc"] - shuffled_baseline["roc_auc"])
    purged_baseline = dict(purged_baseline_metrics)
    purged_augmented = dict(purged_augmented_metrics)
    inflated_pr = bool(
        np.isfinite(shuffled_augmented["average_precision"])
        and np.isfinite(purged_augmented.get("average_precision", float("nan")))
        and shuffled_augmented["average_precision"] > float(purged_augmented["average_precision"])
    )
    inflated_roc = bool(
        np.isfinite(shuffled_augmented["roc_auc"])
        and np.isfinite(purged_augmented.get("roc_auc", float("nan")))
        and shuffled_augmented["roc_auc"] > float(purged_augmented["roc_auc"])
    )
    return {
        "n_splits": SHUFFLED_KFOLD_N_SPLITS,
        "seed": SHUFFLED_KFOLD_SEED,
        "rows_baseline": int(len(pred_b)),
        "rows_augmented": int(len(pred_bt)),
        "same_rows": same_rows,
        "shuffled_baseline": shuffled_baseline,
        "shuffled_augmented": shuffled_augmented,
        "purged_baseline": purged_baseline,
        "purged_augmented": purged_augmented,
        "delta_pr_auc": delta_pr,
        "delta_roc_auc": delta_roc,
        "inflated_pr_auc": inflated_pr,
        "inflated_roc_auc": inflated_roc,
        "pass": bool(same_rows and inflated_pr and inflated_roc),
    }


def evaluate_permuted_walk_forward(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    splitter: WalkForwardSplit | None = None,
    permutation_seed: int = PERMUTATION_SEEDS[0],
    block_length: int = PERMUTATION_BLOCK_LENGTH,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run purged walk-forward with training-fold block-permuted labels only."""
    active_splitter = frozen_splitter() if splitter is None else splitter
    required = list(dict.fromkeys([*BASELINE_COLUMNS, *PRIMARY_AUGMENTED_COLUMNS]))
    rows: list[dict[str, Any]] = []
    fold_order: list[int] = []
    for fold in active_splitter.split(features.index):
        train_dates = features.index[fold.train_idx]
        test_dates = features.index[fold.test_idx]
        x_train_all = features.loc[train_dates, required]
        y_train = labels.reindex(train_dates).astype("float64")
        train_mask = (
            y_train.notna()
            & np.isfinite(y_train.to_numpy(dtype=float))
            & x_train_all.notna().all(axis=1)
            & np.isfinite(x_train_all.to_numpy(dtype=float)).all(axis=1)
        )
        x_test_all = features.loc[test_dates, required]
        y_test = labels.reindex(test_dates).astype("float64")
        test_mask = (
            y_test.notna()
            & np.isfinite(y_test.to_numpy(dtype=float))
            & x_test_all.notna().all(axis=1)
            & np.isfinite(x_test_all.to_numpy(dtype=float)).all(axis=1)
        )
        test_positions = test_mask.to_numpy(dtype=bool)
        test_rows = test_dates[test_positions]
        train_positions = train_mask.to_numpy(dtype=bool)
        permuted_y = permute_labels_in_blocks(
            y_train.loc[train_positions],
            block_length=block_length,
            seed=int(permutation_seed) + int(fold.fold),
        )
        if len(test_rows) == 0:
            continue
        x_train_base = features.loc[train_dates[train_positions], list(BASELINE_COLUMNS)]
        x_train_aug = features.loc[train_dates[train_positions], list(PRIMARY_AUGMENTED_COLUMNS)]
        x_test_base = features.loc[test_rows, list(BASELINE_COLUMNS)]
        x_test_aug = features.loc[test_rows, list(PRIMARY_AUGMENTED_COLUMNS)]
        scores_b = _fit_and_predict("logistic", x_train_base, permuted_y, x_test_base)
        scores_bt = _fit_and_predict("logistic", x_train_aug, permuted_y, x_test_aug)
        fold_y = y_test.loc[test_rows].to_numpy(dtype=float)
        fold_id = int(fold.fold)
        fold_order.append(fold_id)
        for date, target, score_b, score_bt in zip(
            test_rows, fold_y, scores_b, scores_bt, strict=True
        ):
            rows.append(
                {
                    "date": date,
                    "fold": fold_id,
                    "y_true": float(target),
                    "score_B": float(score_b),
                    "score_BT": float(score_bt),
                }
            )

    if rows:
        frame = pd.DataFrame(rows).set_index("date")
        y_all = frame["y_true"].to_numpy(dtype=float)
        pr_b = average_precision(y_all, frame["score_B"].to_numpy(dtype=float))
        pr_bt = average_precision(y_all, frame["score_BT"].to_numpy(dtype=float))
        roc_b = roc_auc(y_all, frame["score_B"].to_numpy(dtype=float))
        roc_bt = roc_auc(y_all, frame["score_BT"].to_numpy(dtype=float))
        n_rows = int(len(frame))
    else:
        pr_b = pr_bt = roc_b = roc_bt = float("nan")
        n_rows = 0
    return {
        "permutation_seed": int(permutation_seed),
        "block_length": int(block_length),
        "rows": n_rows,
        "pr_auc_baseline": float(pr_b),
        "pr_auc_augmented": float(pr_bt),
        "delta_pr_auc": float(pr_bt - pr_b),
        "roc_auc_baseline": float(roc_b),
        "roc_auc_augmented": float(roc_bt),
        "delta_roc_auc": float(roc_bt - roc_b),
        "n_folds": len(fold_order),
        "threshold": float(threshold),
    }


def summarize_permutation_control(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize block-permutation runs against the frozen null thresholds."""
    if not records:
        return {
            "n_runs": 0,
            "mean_delta_pr_auc": float("nan"),
            "mean_abs_delta_pr_auc": float("nan"),
            "mean_pr_auc_baseline": float("nan"),
            "mean_pr_auc_augmented": float("nan"),
            "mean_roc_auc_baseline": float("nan"),
            "mean_roc_auc_augmented": float("nan"),
            "max_abs_delta_pr_auc": float("nan"),
            "pass": False,
        }
    deltas = np.asarray([float(record["delta_pr_auc"]) for record in records], dtype=float)
    pr_b = np.asarray([float(record["pr_auc_baseline"]) for record in records], dtype=float)
    pr_bt = np.asarray([float(record["pr_auc_augmented"]) for record in records], dtype=float)
    roc_b = np.asarray([float(record["roc_auc_baseline"]) for record in records], dtype=float)
    roc_bt = np.asarray([float(record["roc_auc_augmented"]) for record in records], dtype=float)
    mean_delta = float(np.mean(deltas))
    mean_abs_delta = float(np.mean(np.abs(deltas)))
    mean_pr_b = float(np.mean(pr_b))
    mean_pr_bt = float(np.mean(pr_bt))
    mean_roc_b = float(np.mean(roc_b))
    mean_roc_bt = float(np.mean(roc_bt))
    max_abs_delta = float(np.max(np.abs(deltas)))
    finite = bool(
        np.all(np.isfinite([mean_delta, mean_abs_delta, mean_pr_bt, mean_roc_b, mean_roc_bt]))
    )
    passed = bool(
        finite
        and abs(mean_delta) <= CONTROL_DELTA_LIMIT + 1e-12
        and mean_pr_bt <= PERMUTATION_MAX_PR_AUC_BT
        and mean_roc_b <= PERMUTATION_MAX_ROC_AUC
        and mean_roc_bt <= PERMUTATION_MAX_ROC_AUC
    )
    return {
        "n_runs": len(records),
        "mean_delta_pr_auc": mean_delta,
        "mean_abs_delta_pr_auc": mean_abs_delta,
        "mean_pr_auc_baseline": mean_pr_b,
        "mean_pr_auc_augmented": mean_pr_bt,
        "mean_roc_auc_baseline": mean_roc_b,
        "mean_roc_auc_augmented": mean_roc_bt,
        "max_abs_delta_pr_auc": max_abs_delta,
        "pass": passed,
    }


def summarize_surrogate_control(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize surrogate-TDA runs, requiring the full fixed grid and null limits."""
    by_method: dict[str, list[Mapping[str, Any]]] = {
        method: [record for record in records if record.get("method") == method]
        for method in SURROGATE_METHODS
    }
    per_method: dict[str, dict[str, Any]] = {}
    method_means: list[float] = []
    all_rows_match = True
    for method in SURROGATE_METHODS:
        subset = by_method[method]
        deltas = np.asarray([float(record["delta_pr_auc"]) for record in subset], dtype=float)
        if subset:
            mean_delta = float(np.mean(deltas))
            mean_pr_b = float(np.mean([float(record["pr_auc_baseline"]) for record in subset]))
            mean_pr_bt = float(np.mean([float(record["pr_auc_augmented"]) for record in subset]))
            mean_roc_b = float(np.mean([float(record["roc_auc_baseline"]) for record in subset]))
            mean_roc_bt = float(np.mean([float(record["roc_auc_augmented"]) for record in subset]))
            if not bool(
                np.all(np.isfinite([mean_delta, mean_pr_b, mean_pr_bt, mean_roc_b, mean_roc_bt]))
            ):
                all_rows_match = False
        else:
            mean_delta = mean_pr_b = mean_pr_bt = mean_roc_b = mean_roc_bt = float("nan")
        per_method[method] = {
            "n_runs": len(subset),
            "mean_delta_pr_auc": mean_delta,
            "mean_pr_auc_baseline": mean_pr_b,
            "mean_pr_auc_augmented": mean_pr_bt,
            "mean_roc_auc_baseline": mean_roc_b,
            "mean_roc_auc_augmented": mean_roc_bt,
        }
        method_means.append(mean_delta)
        for record in subset:
            if not bool(record.get("rows_match_primary", False)):
                all_rows_match = False

    expected_pairs = {
        (method, seed) for method in SURROGATE_METHODS for seed in SURROGATE_SEEDS[method]
    }
    actual_pairs = [(str(record.get("method")), int(record.get("seed", -1))) for record in records]
    complete = bool(
        len(actual_pairs) == len(expected_pairs)
        and len(set(actual_pairs)) == len(actual_pairs)
        and set(actual_pairs) == expected_pairs
    )
    all_deltas = np.asarray([float(record["delta_pr_auc"]) for record in records], dtype=float)
    global_mean = float(np.mean(all_deltas)) if all_deltas.size else float("nan")
    finite_means = bool(np.isfinite(global_mean) and np.all(np.isfinite(method_means)))
    max_method_mean = (
        float(np.nanmax(method_means)) if method_means and finite_means else float("nan")
    )
    passed = bool(
        complete
        and all_rows_match
        and finite_means
        and max_method_mean <= CONTROL_DELTA_LIMIT + 1e-12
        and global_mean <= CONTROL_DELTA_LIMIT + 1e-12
    )
    return {
        "n_runs": len(records),
        "per_method": per_method,
        "global_mean_delta_pr_auc": global_mean,
        "max_method_mean_delta_pr_auc": max_method_mean,
        "complete_grid": complete,
        "all_rows_match_primary": all_rows_match,
        "pass": passed,
    }


def build_surrogate_returns(
    returns: pd.Series,
    *,
    method: str,
    seed: int,
    block_length: int = SURROGATE_BLOCK_LENGTH,
) -> pd.Series:
    """Build one deterministic surrogate return series preserving NaN positions."""
    if not isinstance(returns, pd.Series):
        raise ValueError("returns must be a pandas Series")
    if method not in SURROGATE_METHODS:
        raise ValueError(f"method must be one of {SURROGATE_METHODS}, got {method!r}")
    values = returns.to_numpy(dtype=float, copy=True)
    finite_mask = np.isfinite(values)
    if not bool(finite_mask.any()):
        raise ValueError("returns must contain at least one finite observation")
    finite_values = values[finite_mask]
    if method == "phase_randomized":
        surrogate = phase_randomized_surrogate(finite_values, seed=int(seed))
    elif method == "iaaft":
        surrogate = iaaft_surrogate(finite_values, seed=int(seed)).values
    elif method == "moving_block_bootstrap":
        surrogate = moving_block_bootstrap(
            finite_values,
            block_length=int(block_length),
            seed=int(seed),
        )
    else:
        surrogate = garch_t_returns(len(finite_values), seed=int(seed))
    output = np.full(values.shape, np.nan, dtype=float)
    output[finite_mask] = np.asarray(surrogate, dtype=float)
    return pd.Series(output, index=returns.index.copy(), name=returns.name)


def build_tda_block_from_returns(
    returns: pd.Series,
    *,
    folds: Sequence[Fold],
    fold_params: pd.DataFrame,
    window: int = 100,
    normalization_window: int = DEFAULT_NORMALIZATION_WINDOW,
    normalization_min_periods: int = DEFAULT_NORMALIZATION_MIN_PERIODS,
) -> pd.DataFrame:
    """Recompute the fold-locked causal TDA block for arbitrary returns."""
    if not isinstance(returns, pd.Series):
        raise ValueError("returns must be a pandas Series")
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns must have a DatetimeIndex")
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise ValueError("returns index must be unique and increasing")
    if not folds:
        raise ValueError("folds must not be empty")
    if "fold" not in fold_params.columns:
        raise ValueError("fold_params missing fold column")
    params_by_fold: dict[int, tuple[int, int]] = {}
    for row in fold_params.itertuples(index=False):
        record = row._asdict()
        params_by_fold[int(record["fold"])] = (
            int(record["embedding_dim"]),
            int(record["embedding_delay"]),
        )
    ordered_folds = sorted(folds, key=lambda fold: int(fold.fold))
    index = returns.index
    fold_for_position = np.full(len(index), -1, dtype=int)
    first_fold = int(ordered_folds[0].fold)
    first_test_start = int(np.asarray(ordered_folds[0].test_idx, dtype=int)[0])
    if first_test_start > 0:
        fold_for_position[:first_test_start] = first_fold
    for fold in ordered_folds:
        positions = np.asarray(fold.test_idx, dtype=int)
        fold_for_position[positions] = int(fold.fold)
    current_fold = first_fold
    for position in range(len(index)):
        if fold_for_position[position] < 0:
            fold_for_position[position] = current_fold
        else:
            current_fold = int(fold_for_position[position])

    pairs = sorted(set(params_by_fold.values()))
    extractions: dict[tuple[int, int], pd.DataFrame] = {}
    for dim_value, delay_value in pairs:
        extractions[(dim_value, delay_value)] = extract_primary_tda(
            returns,
            dim=dim_value,
            delay=delay_value,
            window=window,
            normalization_window=normalization_window,
            normalization_min_periods=normalization_min_periods,
        )
    block = pd.DataFrame(
        np.nan,
        index=index,
        columns=list(PRIMARY_TDA_COLUMNS),
    )
    for fold_id in sorted(set(fold_for_position.tolist())):
        if fold_id not in params_by_fold:
            raise ValueError(f"fold {fold_id} has no embedding parameters")
        pair = params_by_fold[int(fold_id)]
        target_dates = index[fold_for_position == fold_id]
        aligned = extractions[pair].reindex(target_dates)
        block.loc[target_dates, list(PRIMARY_TDA_COLUMNS)] = aligned.to_numpy(dtype=float)
    return block


def evaluate_surrogate_run(
    *,
    returns: pd.Series,
    folds: Sequence[Fold],
    fold_params: pd.DataFrame,
    features: pd.DataFrame,
    labels: pd.Series,
    method: str,
    seed: int,
    primary_dates: pd.DatetimeIndex,
    block_length: int = SURROGATE_BLOCK_LENGTH,
    window: int = 100,
    normalization_window: int = DEFAULT_NORMALIZATION_WINDOW,
    normalization_min_periods: int = DEFAULT_NORMALIZATION_MIN_PERIODS,
    splitter: WalkForwardSplit | None = None,
) -> dict[str, Any]:
    """Evaluate one fixed surrogate TDA block on real baseline features and labels."""
    surrogate = build_surrogate_returns(
        returns,
        method=method,
        seed=seed,
        block_length=block_length,
    )
    block = build_tda_block_from_returns(
        surrogate,
        folds=folds,
        fold_params=fold_params,
        window=window,
        normalization_window=normalization_window,
        normalization_min_periods=normalization_min_periods,
    )
    surrogate_features = features.copy()
    for column in PRIMARY_TDA_COLUMNS:
        surrogate_features[column] = block[column].reindex(features.index).to_numpy(dtype=float)
    active_splitter = frozen_splitter() if splitter is None else splitter
    comparison = evaluate_feature_sets(
        surrogate_features,
        labels,
        BASELINE_COLUMNS,
        PRIMARY_AUGMENTED_COLUMNS,
        model="logistic",
        splitter=active_splitter,
    )
    pred_b = comparison.baseline.predictions
    pred_bt = comparison.augmented.predictions
    rows_match = bool(
        pred_b.index.equals(pred_bt.index)
        and len(pred_bt) == len(primary_dates)
        and pred_bt.index.equals(primary_dates)
    )
    return {
        "method": method,
        "seed": int(seed),
        "rows": int(len(pred_bt)),
        "rows_match_primary": rows_match,
        "pr_auc_baseline": float(comparison.baseline.pooled_metrics["average_precision"]),
        "pr_auc_augmented": float(comparison.augmented.pooled_metrics["average_precision"]),
        "delta_pr_auc": float(comparison.delta_pr_auc),
        "roc_auc_baseline": float(comparison.baseline.pooled_metrics["roc_auc"]),
        "roc_auc_augmented": float(comparison.augmented.pooled_metrics["roc_auc"]),
        "delta_roc_auc": float(comparison.delta_roc_auc),
    }


def compute_fold_alarm_thresholds(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    splitter: WalkForwardSplit | None = None,
    expected_predictions: Mapping[str, pd.DataFrame] | None = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Fit train-only score and feature quantile alarm thresholds per frozen fold."""
    active_splitter = frozen_splitter() if splitter is None else splitter
    required = list(dict.fromkeys([*BASELINE_COLUMNS, *PRIMARY_AUGMENTED_COLUMNS]))
    records: list[dict[str, Any]] = []
    for fold in active_splitter.split(features.index):
        train_dates = features.index[fold.train_idx]
        test_dates = features.index[fold.test_idx]
        x_train_all = features.loc[train_dates, required]
        y_train = labels.reindex(train_dates).astype("float64")
        train_mask = (
            y_train.notna()
            & np.isfinite(y_train.to_numpy(dtype=float))
            & x_train_all.notna().all(axis=1)
            & np.isfinite(x_train_all.to_numpy(dtype=float)).all(axis=1)
        )
        train_positions = train_mask.to_numpy(dtype=bool)
        y_train_clean = y_train.loc[train_positions]
        x_train_base = features.loc[train_dates[train_positions], list(BASELINE_COLUMNS)]
        x_train_aug = features.loc[train_dates[train_positions], list(PRIMARY_AUGMENTED_COLUMNS)]
        model_b = build_model("logistic")
        model_b.fit(x_train_base, y_train_clean)
        model_bt = build_model("logistic")
        model_bt.fit(x_train_aug, y_train_clean)
        scores_b_train = _positive_probabilities(model_b, x_train_base)
        scores_bt_train = _positive_probabilities(model_bt, x_train_aug)
        b_q90, b_q95 = np.quantile(scores_b_train, [0.90, 0.95], method="linear")
        bt_q90, bt_q95 = np.quantile(scores_bt_train, [0.90, 0.95], method="linear")
        record: dict[str, Any] = {
            "fold": int(fold.fold),
            "logistic_B_top10": float(b_q90),
            "logistic_B_top5": float(b_q95),
            "logistic_BT_top10": float(bt_q90),
            "logistic_BT_top5": float(bt_q95),
        }
        for feature in PRIMARY_TDA_FEATURES:
            values = features.loc[train_dates[train_positions], feature].to_numpy(dtype=float)
            record[f"{feature}_p90"] = (
                float(np.quantile(values, 0.90, method="linear"))
                if values.size > 0
                else float("nan")
            )
        records.append(record)

        if expected_predictions is not None:
            x_test_all = features.loc[test_dates, required]
            y_test = labels.reindex(test_dates).astype("float64")
            test_mask = (
                y_test.notna()
                & np.isfinite(y_test.to_numpy(dtype=float))
                & x_test_all.notna().all(axis=1)
                & np.isfinite(x_test_all.to_numpy(dtype=float)).all(axis=1)
            )
            test_positions = test_mask.to_numpy(dtype=bool)
            test_rows = test_dates[test_positions]
            if len(test_rows) > 0:
                refit_b = _positive_probabilities(
                    model_b, features.loc[test_rows, list(BASELINE_COLUMNS)]
                )
                refit_bt = _positive_probabilities(
                    model_bt, features.loc[test_rows, list(PRIMARY_AUGMENTED_COLUMNS)]
                )
                for key, refit in (("B", refit_b), ("B_T", refit_bt)):
                    if key not in expected_predictions:
                        raise ValueError(f"expected_predictions missing {key!r}")
                    expected = expected_predictions[key]
                    aligned = expected.reindex(test_rows)
                    if aligned["score"].isna().any():
                        raise ValueError(
                            f"fold {int(fold.fold)} {key} parity check failed: "
                            "missing expected prediction rows"
                        )
                    expected_scores = aligned["score"].to_numpy(dtype=float)
                    if not np.allclose(
                        refit,
                        expected_scores,
                        rtol=1e-12,
                        atol=1e-9,
                        equal_nan=True,
                    ):
                        raise ValueError(
                            f"fold {int(fold.fold)} {key} parity check failed against "
                            "primary out-of-sample predictions"
                        )
    frame = pd.DataFrame(records)
    if frame.empty:
        return pd.DataFrame(columns=list(THRESHOLD_COLUMNS)).rename_axis("fold")
    return frame.set_index("fold")[list(THRESHOLD_COLUMNS)]


def run_episode_diagnostics(
    features: pd.DataFrame,
    episodes: pd.DataFrame,
    *,
    predictions_b: pd.DataFrame,
    predictions_bt: pd.DataFrame,
    thresholds: pd.DataFrame,
    search_sessions: int = EPISODE_SEARCH_SESSIONS,
) -> EpisodeDiagnosticsResult:
    """Compute per-episode events, pre-peak alarms, misses and feature timing."""
    if not isinstance(features, pd.DataFrame):
        raise ValueError("features must be a pandas DataFrame")
    if not isinstance(features.index, pd.DatetimeIndex):
        raise ValueError("features must have a DatetimeIndex")
    if features.index.has_duplicates or not features.index.is_monotonic_increasing:
        raise ValueError("features index must be unique and increasing")
    if not isinstance(episodes, pd.DataFrame):
        raise ValueError("episodes must be a pandas DataFrame")
    for name, frame in (("predictions_b", predictions_b), ("predictions_bt", predictions_bt)):
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{name} must be a pandas DataFrame")
        missing = {"fold", "y_true", "score"}.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
    sorted_b = predictions_b.sort_index(kind="mergesort")
    sorted_bt = predictions_bt.sort_index(kind="mergesort")
    if not sorted_b.index.equals(sorted_bt.index):
        raise ValueError("baseline and augmented predictions must share dates")
    if not np.array_equal(
        sorted_b["y_true"].to_numpy(dtype=float),
        sorted_bt["y_true"].to_numpy(dtype=float),
    ):
        raise ValueError("baseline and augmented predictions have mismatched y_true")
    if not np.array_equal(
        sorted_b["fold"].to_numpy(dtype=int),
        sorted_bt["fold"].to_numpy(dtype=int),
    ):
        raise ValueError("baseline and augmented predictions have mismatched fold ids")

    threshold_frame = thresholds.copy()
    if "fold" in threshold_frame.columns:
        threshold_frame = threshold_frame.set_index("fold")
    threshold_frame.index = threshold_frame.index.astype(int)
    for column in THRESHOLD_COLUMNS:
        if column not in threshold_frame.columns:
            raise ValueError(f"thresholds missing required column {column!r}")

    diagnostics_records: list[dict[str, Any]] = []
    timing_records: list[dict[str, Any]] = []
    missed_by_rule: dict[str, list[int]] = {rule: [] for rule in EPISODE_RULES}
    required_episode_columns = {"episode_id", "peak_date", "trough_date"}
    missing_episode = required_episode_columns.difference(episodes.columns)
    if missing_episode:
        raise ValueError(f"episodes missing columns: {sorted(missing_episode)}")

    for episode in episodes.itertuples(index=False):
        episode_record = episode._asdict()
        episode_id = int(episode_record["episode_id"])
        peak_ts = pd.Timestamp(episode_record["peak_date"])
        trough_ts = pd.Timestamp(episode_record["trough_date"])
        peak_locations = features.index.get_indexer([peak_ts])
        trough_locations = features.index.get_indexer([trough_ts])
        if int(peak_locations[0]) < 0 or int(trough_locations[0]) < 0:
            raise ValueError(f"episode {episode_id} peak/trough dates are not in features")
        peak_pos = int(peak_locations[0])
        trough_pos = int(trough_locations[0])
        if trough_pos < peak_pos:
            raise ValueError(f"episode {episode_id} trough precedes peak")
        start_pos = max(0, peak_pos - int(search_sessions))
        window_dates = features.index[start_pos : trough_pos + 1]
        scored = sorted_b.loc[sorted_b.index.isin(window_dates)]
        scored_bt = sorted_bt.loc[scored.index]
        scored_rows = int(len(scored))
        if scored_rows:
            events_in_search_window = int((scored["y_true"] == 1.0).sum())
            episode_scored = scored.loc[(scored.index >= peak_ts) & (scored.index <= trough_ts)]
            events_in_episode = int((episode_scored["y_true"] == 1.0).sum())
        else:
            events_in_search_window = 0
            events_in_episode = 0

        row: dict[str, Any] = {
            "episode_id": episode_id,
            "name": episode_record.get("name"),
            "shock_type": episode_record.get("shock_type"),
            "peak_date": str(peak_ts.date()),
            "trough_date": str(trough_ts.date()),
            "recovery_date": (
                None
                if "recovery_date" not in episode_record or pd.isna(episode_record["recovery_date"])
                else str(pd.Timestamp(episode_record["recovery_date"]).date())
            ),
            "recovery_status": episode_record.get("recovery_status"),
            "drawdown": episode_record.get("drawdown"),
            "window_start_date": str(features.index[start_pos].date()),
            "window_end_date": str(features.index[trough_pos].date()),
            "scored_rows": scored_rows,
            "events": events_in_episode,
            "events_in_search_window": events_in_search_window,
        }
        alarm_dates = scored.index[scored.index <= peak_ts]
        scored_by_date = scored
        scored_bt_by_date = scored_bt
        for rule, (source, threshold_column) in EPISODE_SCORE_RULES.items():
            source_frame = scored_by_date if source == "B" else scored_bt_by_date
            first_alarm = None
            for date in alarm_dates:
                fold_id = int(source_frame.loc[date, "fold"])
                if fold_id not in threshold_frame.index:
                    raise ValueError(f"thresholds missing fold {fold_id}")
                cutoff = float(threshold_frame.loc[fold_id, threshold_column])
                score = float(source_frame.loc[date, "score"])
                if np.isfinite(cutoff) and np.isfinite(score) and score >= cutoff:
                    first_alarm = date
                    break
            if first_alarm is None:
                row[f"detected_{rule}"] = False
                row[f"first_alarm_{rule}"] = None
                row[f"lead_to_peak_{rule}"] = float("nan")
                row[f"lead_to_trough_{rule}"] = float("nan")
                missed_by_rule[rule].append(episode_id)
            else:
                alarm_pos = int(features.index.get_loc(first_alarm))
                row[f"detected_{rule}"] = True
                row[f"first_alarm_{rule}"] = str(first_alarm.date())
                row[f"lead_to_peak_{rule}"] = float(peak_pos - alarm_pos)
                row[f"lead_to_trough_{rule}"] = float(trough_pos - alarm_pos)

        for rule, (feature, threshold_column) in EPISODE_FEATURE_RULES.items():
            first_alarm = None
            for date in alarm_dates:
                fold_id = int(scored_by_date.loc[date, "fold"])
                if fold_id not in threshold_frame.index:
                    raise ValueError(f"thresholds missing fold {fold_id}")
                cutoff = float(threshold_frame.loc[fold_id, threshold_column])
                value = float(features.loc[date, feature])
                if np.isfinite(cutoff) and np.isfinite(value) and value >= cutoff:
                    first_alarm = date
                    break
            if first_alarm is None:
                row[f"detected_{rule}"] = False
                row[f"first_alarm_{rule}"] = None
                row[f"lead_to_peak_{rule}"] = float("nan")
                row[f"lead_to_trough_{rule}"] = float("nan")
                missed_by_rule[rule].append(episode_id)
            else:
                alarm_pos = int(features.index.get_loc(first_alarm))
                row[f"detected_{rule}"] = True
                row[f"first_alarm_{rule}"] = str(first_alarm.date())
                row[f"lead_to_peak_{rule}"] = float(peak_pos - alarm_pos)
                row[f"lead_to_trough_{rule}"] = float(trough_pos - alarm_pos)
        diagnostics_records.append(row)

        for feature in PRIMARY_TDA_FEATURES:
            values = (
                features.reindex(scored.index)[feature].to_numpy(dtype=float)
                if scored_rows
                else np.array([], dtype=float)
            )
            finite_mask = np.isfinite(values)
            if not bool(finite_mask.any()):
                timing_records.append(
                    {
                        "episode_id": episode_id,
                        "feature": feature,
                        "argmax_date": None,
                        "argmax_value_z": float("nan"),
                        "lead_to_peak_sessions": float("nan"),
                        "lead_to_trough_sessions": float("nan"),
                    }
                )
                continue
            first_finite = int(np.flatnonzero(finite_mask)[0])
            finite_values = np.where(finite_mask, values, -np.inf)
            argmax_offset = int(np.argmax(finite_values))
            if not np.isfinite(values[argmax_offset]):
                argmax_offset = first_finite
            argmax_date = scored.index[argmax_offset]
            argmax_pos = int(features.index.get_loc(argmax_date))
            timing_records.append(
                {
                    "episode_id": episode_id,
                    "feature": feature,
                    "argmax_date": str(argmax_date.date()),
                    "argmax_value_z": float(values[argmax_offset]),
                    "lead_to_peak_sessions": float(peak_pos - argmax_pos),
                    "lead_to_trough_sessions": float(trough_pos - argmax_pos),
                }
            )

    diagnostics = pd.DataFrame(diagnostics_records)
    timing = pd.DataFrame(timing_records)
    return EpisodeDiagnosticsResult(
        diagnostics=diagnostics,
        feature_timing=timing,
        missed_by_rule=missed_by_rule,
    )
