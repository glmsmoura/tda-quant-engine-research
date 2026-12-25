"""Phase 1 evaluation metrics, bootstrap, controls and calibration lab."""

from __future__ import annotations

from tda_engine.evaluation.bootstrap import (
    DEFAULT_BLOCK_LENGTH,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_N_REPLICATES,
    BootstrapResult,
    bootstrap_metric_ci,
    bootstrap_metric_difference,
    iter_moving_block_indices,
)
from tda_engine.evaluation.controls import (
    FOLD_METRIC_COLUMNS,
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
    ConfusionMetrics,
    average_precision,
    brier_score,
    calibration_slope_intercept,
    confusion_metrics,
    lift_at_top_fraction,
    log_loss_score,
    recall_at_fpr,
    roc_auc,
)

__all__ = [
    "DEFAULT_BLOCK_LENGTH",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_N_REPLICATES",
    "BootstrapResult",
    "bootstrap_metric_ci",
    "bootstrap_metric_difference",
    "iter_moving_block_indices",
    "FOLD_METRIC_COLUMNS",
    "ComparisonResult",
    "WalkForwardResult",
    "build_model",
    "evaluate_feature_sets",
    "evaluate_walk_forward",
    "lead_times",
    "permute_labels_in_blocks",
    "shuffled_kfold_evaluate",
    "ConfusionMetrics",
    "average_precision",
    "brier_score",
    "calibration_slope_intercept",
    "confusion_metrics",
    "lift_at_top_fraction",
    "log_loss_score",
    "recall_at_fpr",
    "roc_auc",
]
