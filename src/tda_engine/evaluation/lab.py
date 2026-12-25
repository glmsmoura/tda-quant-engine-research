"""Deterministic synthetic calibration lab and negative controls (P1.7)."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from tda_engine.config import PROTOCOL_VERSION
from tda_engine.data.splits import Fold, WalkForwardSplit
from tda_engine.evaluation.bootstrap import (
    DEFAULT_BLOCK_LENGTH,
    DEFAULT_BOOTSTRAP_SEED,
    bootstrap_metric_difference,
)
from tda_engine.evaluation.controls import (
    ComparisonResult,
    evaluate_feature_sets,
    evaluate_walk_forward,
    lead_times,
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
)
from tda_engine.features.baseline import BASELINE_FEATURE_COLUMNS, BaselineFeatureBuilder
from tda_engine.features.topological import (
    TopologicalFeatureConfig,
    TopologicalFeatureExtractor,
)
from tda_engine.synthetic.market import (
    MarketSimulation,
    garch_t_market,
    iid_market,
    topology_planted_market,
    volatility_planted_market,
)
from tda_engine.synthetic.surrogates import (
    iaaft_surrogate,
    moving_block_bootstrap,
    phase_randomized_surrogate,
)

SCENARIO_NAMES: tuple[str, ...] = ("N0", "N1", "P1", "P2")
PRIMARY_TDA_COLUMNS: tuple[str, ...] = (
    "h1_landscape_l2_norm_z",
    "h1_wasserstein2_prev_z",
)
LAB_COLUMNS: tuple[str, ...] = (
    *BASELINE_FEATURE_COLUMNS,
    *PRIMARY_TDA_COLUMNS,
    "label",
)
MASTER_SEED = 20261224
MASTER_SEEDS: dict[str, int] = {
    "N0": MASTER_SEED,
    "N1": MASTER_SEED + 1000,
    "P1": MASTER_SEED + 2000,
    "P2": MASTER_SEED + 3000,
}
FULL_SEED_COUNTS: dict[str, int] = {"N0": 100, "N1": 100, "P1": 50, "P2": 50}
QUICK_SEED_COUNTS: dict[str, int] = {"N0": 2, "N1": 2, "P1": 1, "P2": 1}
FULL_N = 720
QUICK_N = 120
QUICK_BOOTSTRAP_REPLICATES = 100
FULL_BOOTSTRAP_REPLICATES = 5000
THRESHOLDS: dict[str, float] = {
    "nominal_alpha": 0.05,
    "max_false_positive_rate": 0.10,
    "min_power": 0.80,
    "min_delta_pr_auc": 0.01,
}
LAB_MODEL = "logistic"
LAB_TOPOLOGICAL_CONFIG = TopologicalFeatureConfig(
    window=22,
    stride=1,
    dim=2,
    delay=1,
    maxdim=1,
    normalization_window=252,
    normalization_min_periods=10,
    feature_tiers=("primary",),
)
_PANEL_TICKERS = 5
_PANEL_SEED_OFFSET = 7919
_DIAGNOSTIC_SCALAR_KEYS: tuple[str, ...] = (
    "brier_score",
    "log_loss",
    "calibration_intercept",
    "calibration_slope",
    "lift_top_decile",
    "lift_top_5pct",
    "recall_at_fpr_10pct",
)
_CONFUSION_FIELDS: tuple[str, ...] = (
    "tp",
    "fp",
    "tn",
    "fn",
    "precision",
    "recall",
    "fpr",
    "accuracy",
)


@dataclass(frozen=True)
class LabSplitterConfig:
    """Short-series synthetic lab exception to the frozen market splitter."""

    train_years: int = 1
    test_months: int = 3
    embargo_days: int = 5
    horizon_days: int = 20
    min_train_days: int = 100
    expanding: bool = True


LAB_SPLITTER_CONFIG = LabSplitterConfig()
LAB_SPLITTER_NOTE = (
    "Synthetic short-series lab exception: N=720 days cannot accommodate the "
    "frozen market protocol's 5-year training window. The frozen market "
    "protocol (train_years=5, test_months=6, embargo_days=20, horizon_days=20, "
    "min_train_days=252, expanding=true) remains the default in "
    "WalkForwardSplit and evaluate_walk_forward."
)


def _fast_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    return average_precision(y_true, scores)


def _lab_splitter() -> WalkForwardSplit:
    config = LAB_SPLITTER_CONFIG
    return WalkForwardSplit(
        train_years=config.train_years,
        test_months=config.test_months,
        embargo_days=config.embargo_days,
        horizon_days=config.horizon_days,
        min_train_days=config.min_train_days,
        expanding=config.expanding,
    )


def _lab_splitter_report() -> dict[str, object]:
    splitter = _lab_splitter()
    return {
        "train_years": splitter.train_years,
        "test_months": splitter.test_months,
        "embargo_days": splitter.embargo_days,
        "horizon_days": splitter.horizon_days,
        "min_train_days": splitter.min_train_days,
        "expanding": splitter.expanding,
        "purge_days": splitter.purge_days,
        "note": LAB_SPLITTER_NOTE,
    }


def _synthetic_panel(returns: pd.Series) -> pd.DataFrame:
    """Deterministic synthetic cross-sectional panel with prefix-stable rows.

    The panel is generated from a fixed local RNG in row-major order so every
    row depends only on its own position (and thus prefixes are identical).
    It intentionally carries no information from the index return series,
    preventing the baseline correlation features from soaking up planted
    topology while still exercising the pairwise-complete correlation path.
    """
    n = int(returns.size)
    initial = float(returns.iloc[0])
    initial_bits = int(np.asarray([initial], dtype=np.float64).view(np.uint64)[0])
    panel_seed = (MASTER_SEED + _PANEL_SEED_OFFSET + initial_bits) % (2**63)
    rng = np.random.default_rng(panel_seed)
    values = rng.standard_normal(n * _PANEL_TICKERS).reshape(n, _PANEL_TICKERS)
    values = values * 0.01
    index = pd.DatetimeIndex(returns.index)
    columns = [f"SYN{i:02d}" for i in range(_PANEL_TICKERS)]
    return pd.DataFrame(values, index=index, columns=columns)


def _synthetic_vix(returns: np.ndarray) -> np.ndarray:
    """Causal VIX-like series: 100 * sqrt(252 * trailing 20-day variance)."""
    values = np.asarray(returns, dtype=float)
    output = np.full(values.size, np.nan, dtype=float)
    window = 20
    if values.size < window:
        return output
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    complete = np.isfinite(windows).all(axis=1)
    variances = np.full(windows.shape[0], np.nan, dtype=float)
    if complete.any():
        valid = windows[complete]
        centered = valid - valid.mean(axis=1, keepdims=True)
        variances[complete] = np.sum(centered * centered, axis=1) / float(window - 1)
    variances = np.maximum(variances, 1e-10)
    levels = 100.0 * np.sqrt(252.0 * variances)
    output[window - 1 :] = levels
    return output


def build_scenario_simulation(
    scenario: str,
    *,
    seed: int,
    quick: bool = False,
) -> MarketSimulation:
    """Dispatch a named calibration scenario to the frozen synthetic generators."""
    if scenario not in SCENARIO_NAMES:
        raise ValueError(f"scenario must be one of {SCENARIO_NAMES}, received {scenario!r}")
    n = QUICK_N if quick else FULL_N
    if scenario == "N0":
        return iid_market(n=n, seed=seed)
    if scenario == "N1":
        return garch_t_market(n=n, seed=seed)
    if scenario == "P1":
        first_crash = 60 + ((int(seed) * 37) % 40)
        return topology_planted_market(
            n=n,
            seed=seed,
            first_crash=first_crash,
            spacing=150,
            lead_days=40,
            cycle_period=4.0,
            cycle_amplitude=0.0084,
            noise_sigma=0.006,
            crash_days=1,
            crash_size=0.075,
        )
    return volatility_planted_market(n=n, seed=seed)


def build_lab_features(simulation: MarketSimulation) -> pd.DataFrame:
    """Assemble causal baseline and primary TDA features plus the label column."""
    returns = simulation.returns.copy()
    labels = simulation.labels.copy()
    timestamps = pd.DatetimeIndex(returns.index)
    panel = _synthetic_panel(returns)
    vix_values = _synthetic_vix(returns.to_numpy(dtype=float))
    vix = pd.Series(vix_values, index=timestamps, name="vix")

    baseline = BaselineFeatureBuilder().build(
        returns,
        panel,
        vix,
        timestamps=timestamps,
    )
    topological = TopologicalFeatureExtractor(LAB_TOPOLOGICAL_CONFIG).extract(
        returns.to_numpy(dtype=float),
        timestamps=timestamps,
    )
    topological_frame = topological.to_frame().reindex(timestamps)

    frame = baseline.features.copy()
    for column in PRIMARY_TDA_COLUMNS:
        frame[column] = topological_frame[column].to_numpy(dtype=float)
    frame["label"] = labels
    return frame.loc[:, list(LAB_COLUMNS)]


def _bootstrap_paired(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_replicates: int,
) -> tuple[float, float, float, int]:
    result = bootstrap_metric_difference(
        y_true,
        scores_a,
        scores_b,
        metric=_fast_ap,
        block_length=DEFAULT_BLOCK_LENGTH,
        n_replicates=n_replicates,
        seed=DEFAULT_BOOTSTRAP_SEED,
        alpha=THRESHOLDS["nominal_alpha"],
    )
    return result.ci_low, result.ci_high, result.point_estimate, result.n_valid


def _seed_lead_time(simulation: MarketSimulation, comparison: ComparisonResult) -> float | None:
    predictions = comparison.augmented.predictions
    if predictions.shape[0] == 0 or simulation.crash_mask is None:
        return None
    signal = pd.Series(
        predictions["score"].to_numpy(dtype=float),
        index=predictions.index,
        name="score",
    )
    events = simulation.crash_mask.reindex(predictions.index).fillna(False).astype(bool)
    if not bool(events.any()):
        return None
    leads = lead_times(signal, events, threshold=0.5, max_lead=60)
    finite = leads.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return float(np.mean(finite))


def _confusion_record(y_true: np.ndarray, scores: np.ndarray) -> dict[str, object]:
    confusion = confusion_metrics(y_true, scores, threshold=0.5)
    return {
        "tp": int(confusion.tp),
        "fp": int(confusion.fp),
        "tn": int(confusion.tn),
        "fn": int(confusion.fn),
        "precision": float(confusion.precision),
        "recall": float(confusion.recall),
        "fpr": float(confusion.fpr),
        "accuracy": float(confusion.accuracy),
    }


def _prediction_diagnostics(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> dict[str, object]:
    intercept, slope = calibration_slope_intercept(y_true, scores)
    return {
        "brier_score": float(brier_score(y_true, scores)),
        "log_loss": float(log_loss_score(y_true, scores)),
        "calibration_intercept": float(intercept),
        "calibration_slope": float(slope),
        "lift_top_decile": float(lift_at_top_fraction(y_true, scores, fraction=0.1)),
        "lift_top_5pct": float(lift_at_top_fraction(y_true, scores, fraction=0.05)),
        "recall_at_fpr_10pct": float(recall_at_fpr(y_true, scores, max_fpr=0.10)),
        "confusion": _confusion_record(y_true, scores),
    }


def _evaluate_seed(
    scenario: str,
    seed: int,
    quick: bool,
    n_replicates: int,
) -> dict[str, object]:
    simulation = build_scenario_simulation(scenario, seed=seed, quick=quick)
    frame = build_lab_features(simulation)
    comparison = evaluate_feature_sets(
        frame,
        frame["label"],
        list(BASELINE_FEATURE_COLUMNS),
        [*BASELINE_FEATURE_COLUMNS, *PRIMARY_TDA_COLUMNS],
        model=LAB_MODEL,
        splitter=_lab_splitter(),
        threshold=0.5,
    )
    baseline_predictions = comparison.baseline.predictions
    augmented_predictions = comparison.augmented.predictions
    y_true = baseline_predictions["y_true"].to_numpy(dtype=float)
    baseline_scores = baseline_predictions["score"].to_numpy(dtype=float)
    augmented_y = augmented_predictions["y_true"].to_numpy(dtype=float)
    augmented_scores = augmented_predictions["score"].to_numpy(dtype=float)
    baseline_diagnostics = _prediction_diagnostics(y_true, baseline_scores)
    augmented_diagnostics = _prediction_diagnostics(augmented_y, augmented_scores)
    ci_low, ci_high, _, n_valid = _bootstrap_paired(
        y_true,
        augmented_scores,
        baseline_scores,
        n_replicates=n_replicates,
    )
    delta_pr = float(comparison.delta_pr_auc)
    delta_roc = float(comparison.delta_roc_auc)
    decision_positive = bool(
        np.isfinite(delta_pr)
        and np.isfinite(ci_low)
        and delta_pr > THRESHOLDS["min_delta_pr_auc"]
        and ci_low > 0.0
    )
    chance_ci_includes = bool(
        np.isfinite(ci_low) and np.isfinite(ci_high) and ci_low <= 0.0 <= ci_high
    )
    event_rate = float(np.mean(y_true)) if y_true.size else float("nan")
    lead = _seed_lead_time(simulation, comparison) if scenario == "P1" else None
    record: dict[str, object] = {
        "seed": int(seed),
        "delta_pr_auc": delta_pr,
        "delta_roc_auc": delta_roc,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_valid_replicates": int(n_valid),
        "decision_positive": decision_positive,
        "chance_ci_includes": chance_ci_includes,
        "baseline_pr_auc": float(comparison.baseline.pooled_metrics["average_precision"]),
        "baseline_roc_auc": float(comparison.baseline.pooled_metrics["roc_auc"]),
        "augmented_pr_auc": float(comparison.augmented.pooled_metrics["average_precision"]),
        "augmented_roc_auc": float(comparison.augmented.pooled_metrics["roc_auc"]),
        "event_rate": event_rate,
        "lead_time": lead,
        "n_test_rows": int(y_true.size),
        "n_single_class_folds": int(comparison.augmented.n_single_class_folds),
        "failure": None,
    }
    for prefix, diagnostics in (
        ("baseline", baseline_diagnostics),
        ("augmented", augmented_diagnostics),
    ):
        for key, value in diagnostics.items():
            record[f"{prefix}_{key}"] = value
    return record


def _failed_seed_record(seed: int, message: str) -> dict[str, object]:
    record: dict[str, object] = {
        "seed": int(seed),
        "delta_pr_auc": None,
        "delta_roc_auc": None,
        "ci_low": None,
        "ci_high": None,
        "n_valid_replicates": 0,
        "decision_positive": False,
        "chance_ci_includes": False,
        "baseline_pr_auc": None,
        "baseline_roc_auc": None,
        "augmented_pr_auc": None,
        "augmented_roc_auc": None,
        "event_rate": None,
        "lead_time": None,
        "n_test_rows": 0,
        "n_single_class_folds": 0,
        "failure": message,
    }
    for prefix in ("baseline", "augmented"):
        for key in _DIAGNOSTIC_SCALAR_KEYS:
            record[f"{prefix}_{key}"] = None
        record[f"{prefix}_confusion"] = {field: None for field in _CONFUSION_FIELDS}
    return record


def _evaluate_seed_safe(
    scenario: str,
    seed: int,
    quick: bool,
    n_replicates: int,
) -> dict[str, object]:
    try:
        return _evaluate_seed(scenario, seed, quick, n_replicates)
    except Exception as exc:  # pragma: no cover - reported as scenario failure
        return _failed_seed_record(seed, f"{type(exc).__name__}: {exc}")


def _finite_values(results: list[dict[str, object]], key: str) -> list[float]:
    values: list[float] = []
    for result in results:
        raw = result.get(key)
        if isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, bool):
            value = float(raw)
            if np.isfinite(value):
                values.append(value)
    return values


def _mean_or_none(results: list[dict[str, object]], key: str) -> float | None:
    values = _finite_values(results, key)
    if not values:
        return None
    return float(np.mean(values))


def _nested_mean_or_none(results: list[dict[str, object]], key: str, field: str) -> float | None:
    values: list[float] = []
    for result in results:
        nested = result.get(key)
        if not isinstance(nested, dict):
            continue
        raw = nested.get(field)
        if isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, bool):
            value = float(raw)
            if np.isfinite(value):
                values.append(value)
    if not values:
        return None
    return float(np.mean(values))


def _rate(results: list[dict[str, object]], key: str) -> float | None:
    if not results:
        return None
    count = sum(1 for result in results if result.get(key) is True)
    return float(count / len(results))


def _scenario_seeds(scenario: str, count: int) -> list[int]:
    start = MASTER_SEEDS[scenario]
    return [start + index for index in range(count)]


def _run_seed_tasks(
    tasks: list[tuple[str, int, bool, int]],
) -> list[dict[str, object]]:
    if len(tasks) <= 1:
        return [_evaluate_seed_safe(*task) for task in tasks]
    workers = max(1, min(8, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_evaluate_seed_safe_args, tasks, chunksize=1))


def _evaluate_seed_safe_args(args: tuple[str, int, bool, int]) -> dict[str, object]:
    return _evaluate_seed_safe(*args)


def _aggregate_scenario(
    scenario: str,
    seeds: list[int],
    results: list[dict[str, object]],
) -> dict[str, object]:
    failures: list[str] = []
    for result in results:
        if result.get("failure") is not None:
            failures.append(f"seed {result.get('seed')}: {result['failure']}")
    metrics: dict[str, object] = {
        "mean_delta_pr_auc": _mean_or_none(results, "delta_pr_auc"),
        "mean_delta_roc_auc": _mean_or_none(results, "delta_roc_auc"),
        "false_positive_rate": _rate(results, "decision_positive"),
        "power": _rate(results, "decision_positive"),
        "mean_bootstrap_ci_low": _mean_or_none(results, "ci_low"),
        "mean_bootstrap_ci_high": _mean_or_none(results, "ci_high"),
        "mean_bootstrap_valid_replicates": _mean_or_none(results, "n_valid_replicates"),
        "chance_ci_inclusion_rate": _rate(results, "chance_ci_includes"),
        "mean_baseline_pr_auc": _mean_or_none(results, "baseline_pr_auc"),
        "mean_baseline_roc_auc": _mean_or_none(results, "baseline_roc_auc"),
        "mean_augmented_pr_auc": _mean_or_none(results, "augmented_pr_auc"),
        "mean_augmented_roc_auc": _mean_or_none(results, "augmented_roc_auc"),
        "mean_event_rate": _mean_or_none(results, "event_rate"),
        "mean_test_rows": _mean_or_none(results, "n_test_rows"),
    }
    for prefix in ("baseline", "augmented"):
        for key in _DIAGNOSTIC_SCALAR_KEYS:
            metrics[f"mean_{prefix}_{key}"] = _mean_or_none(results, f"{prefix}_{key}")
        for field in _CONFUSION_FIELDS:
            metrics[f"mean_{prefix}_confusion_{field}"] = _nested_mean_or_none(
                results,
                f"{prefix}_confusion",
                field,
            )
    if scenario == "P1":
        metrics["mean_lead_time"] = _mean_or_none(results, "lead_time")
    elif scenario == "P2":
        baseline_pr = metrics["mean_baseline_pr_auc"]
        event_rate = metrics["mean_event_rate"]
        delta_pr = metrics["mean_delta_pr_auc"]
        if isinstance(baseline_pr, (int, float)) and isinstance(event_rate, (int, float)):
            baseline_skill = float(baseline_pr) - float(event_rate)
            metrics["baseline_skill_over_event_rate"] = baseline_skill
            if isinstance(delta_pr, (int, float)):
                metrics["attribution_sanity"] = bool(
                    baseline_skill > 0.0 and float(delta_pr) < baseline_skill
                )
            else:
                metrics["attribution_sanity"] = False
        else:
            metrics["baseline_skill_over_event_rate"] = None
            metrics["attribution_sanity"] = False

    max_fpr = THRESHOLDS["max_false_positive_rate"]
    min_delta = THRESHOLDS["min_delta_pr_auc"]
    if scenario in {"N0", "N1"}:
        fpr = metrics["false_positive_rate"]
        delta = metrics["mean_delta_pr_auc"]
        inclusion = metrics["chance_ci_inclusion_rate"]
        if not isinstance(fpr, (int, float)) or float(fpr) > max_fpr:
            failures.append(f"false_positive_rate {fpr!r} exceeds {max_fpr}")
        if not isinstance(delta, (int, float)) or abs(float(delta)) > min_delta:
            failures.append(f"mean_delta_pr_auc {delta!r} is not near zero")
        if not isinstance(inclusion, (int, float)) or float(inclusion) < 0.75:
            failures.append(f"chance_ci_inclusion_rate {inclusion!r} is below 0.75")
    if scenario == "N0":
        baseline_roc = metrics["mean_baseline_roc_auc"]
        augmented_roc = metrics["mean_augmented_roc_auc"]
        baseline_pr = metrics["mean_baseline_pr_auc"]
        event_rate = metrics["mean_event_rate"]
        if not isinstance(baseline_roc, (int, float)) or abs(float(baseline_roc) - 0.5) > 0.12:
            failures.append(f"baseline ROC-AUC {baseline_roc!r} is not near chance")
        if not isinstance(augmented_roc, (int, float)) or abs(float(augmented_roc) - 0.5) > 0.12:
            failures.append(f"augmented ROC-AUC {augmented_roc!r} is not near chance")
        if (
            not isinstance(baseline_pr, (int, float))
            or not isinstance(event_rate, (int, float))
            or abs(float(baseline_pr) - float(event_rate)) > 0.08
        ):
            failures.append("baseline PR-AUC is not close to the event rate")
    if scenario == "P1":
        power = metrics["power"]
        delta = metrics["mean_delta_pr_auc"]
        lead = metrics["mean_lead_time"]
        ci_low = metrics["mean_bootstrap_ci_low"]
        if not isinstance(power, (int, float)) or float(power) < THRESHOLDS["min_power"]:
            failures.append(f"power {power!r} is below {THRESHOLDS['min_power']}")
        if not isinstance(delta, (int, float)) or float(delta) <= 0.0:
            failures.append(f"mean_delta_pr_auc {delta!r} is not positive")
        if not isinstance(lead, (int, float)) or float(lead) <= 0.0:
            failures.append(f"mean_lead_time {lead!r} is not positive")
        if not isinstance(ci_low, (int, float)) or float(ci_low) <= 0.0:
            failures.append(f"mean bootstrap CI lower bound {ci_low!r} is not positive")
    if scenario == "P2":
        baseline_pr = metrics["mean_baseline_pr_auc"]
        event_rate = metrics["mean_event_rate"]
        if not isinstance(baseline_pr, (int, float)) or float(baseline_pr) <= 0.0:
            failures.append("baseline PR-AUC is not positive")
        if (
            not isinstance(baseline_pr, (int, float))
            or not isinstance(event_rate, (int, float))
            or float(baseline_pr) <= float(event_rate)
        ):
            failures.append("baseline PR-AUC does not exceed the event rate")
        if metrics.get("attribution_sanity") is not True:
            failures.append("attribution sanity check failed")

    passed = not failures
    return {
        "n_seeds": len(seeds),
        "seeds": [int(seed) for seed in seeds],
        "metrics": metrics,
        "pass": passed,
        "failures": failures,
        "per_seed": results,
    }


class _PurgedBlockSplitter:
    """Compact purged block splitter for the leakage-detection control."""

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


def _shuffled_control() -> dict[str, object]:
    start = time.perf_counter()
    features, labels = _leaky_block_dataset()
    shuffled = shuffled_kfold_evaluate(
        features,
        labels,
        model=LAB_MODEL,
        n_splits=5,
        seed=0,
        threshold=0.5,
    )
    purged = evaluate_walk_forward(
        features,
        labels,
        model=LAB_MODEL,
        splitter=_PurgedBlockSplitter(),
        threshold=0.5,
    )
    leaky_roc = float(shuffled.pooled_metrics["roc_auc"])
    purged_roc = float(purged.pooled_metrics["roc_auc"])
    separation = leaky_roc - purged_roc
    failures: list[str] = []
    if leaky_roc < 0.90:
        failures.append("shuffled k-fold did not inflate leaky ROC-AUC to >= 0.90")
    if purged_roc > 0.65:
        failures.append("purged walk-forward ROC-AUC exceeded 0.65")
    if separation < 0.25:
        failures.append("leaky/purged ROC-AUC separation was below 0.25")
    return {
        "passed": not failures,
        "leaky_roc_auc": leaky_roc,
        "purged_roc_auc": purged_roc,
        "separation": separation,
        "failures": failures,
        "runtime_seconds": max(time.perf_counter() - start, 1e-9),
    }


def _label_permutation_control(quick: bool) -> dict[str, object]:
    start = time.perf_counter()
    count = 1 if quick else 5
    seeds = _scenario_seeds("P1", count)
    pr_values: list[float] = []
    roc_values: list[float] = []
    failures: list[str] = []
    per_seed: list[dict[str, object]] = []
    for seed in seeds:
        try:
            simulation = build_scenario_simulation("P1", seed=seed, quick=quick)
            frame = build_lab_features(simulation)
            permuted = permute_labels_in_blocks(
                frame["label"],
                block_length=60,
                seed=seed,
            )
            comparison = evaluate_feature_sets(
                frame,
                permuted,
                list(BASELINE_FEATURE_COLUMNS),
                [*BASELINE_FEATURE_COLUMNS, *PRIMARY_TDA_COLUMNS],
                model=LAB_MODEL,
                splitter=_lab_splitter(),
                threshold=0.5,
            )
            pr_auc = float(comparison.augmented.pooled_metrics["average_precision"])
            roc_auc = float(comparison.augmented.pooled_metrics["roc_auc"])
            pr_values.append(pr_auc)
            roc_values.append(roc_auc)
            per_seed.append(
                {
                    "seed": int(seed),
                    "pr_auc": pr_auc,
                    "roc_auc": roc_auc,
                    "failure": None,
                }
            )
        except Exception as exc:  # pragma: no cover - reported failure
            message = f"{type(exc).__name__}: {exc}"
            failures.append(f"seed {seed}: {message}")
            per_seed.append(
                {
                    "seed": int(seed),
                    "pr_auc": None,
                    "roc_auc": None,
                    "failure": message,
                }
            )
    finite_pr = [value for value in pr_values if np.isfinite(value)]
    finite_roc = [value for value in roc_values if np.isfinite(value)]
    mean_pr = float(np.mean(finite_pr)) if finite_pr else None
    mean_roc = float(np.mean(finite_roc)) if finite_roc else None
    if mean_pr is None or not 0.0 <= mean_pr <= 1.0:
        failures.append("permuted-label mean PR-AUC is not in [0, 1]")
    if mean_roc is None or not 0.0 <= mean_roc <= 1.0:
        failures.append("permuted-label mean ROC-AUC is not in [0, 1]")
    if mean_roc is not None and mean_roc > 0.65:
        failures.append("permuted-label mean ROC-AUC exceeded 0.65")
    if mean_pr is not None and mean_pr > 0.5:
        failures.append("permuted-label mean PR-AUC exceeded 0.5")
    return {
        "passed": not failures,
        "mean_pr_auc": mean_pr,
        "mean_roc_auc": mean_roc,
        "n_seeds": count,
        "per_seed": per_seed,
        "runtime_seconds": max(time.perf_counter() - start, 1e-9),
        "failures": failures,
    }


def _surrogate_returns(method: str, values: np.ndarray, seed: int) -> np.ndarray:
    if method == "phase_randomized":
        return phase_randomized_surrogate(values, seed=seed)
    if method == "iaaft":
        return iaaft_surrogate(values, seed=seed, max_iter=100, tol=1e-6).values
    if method == "moving_block_bootstrap":
        return moving_block_bootstrap(values, block_length=20, seed=seed)
    raise ValueError(f"unknown surrogate method {method!r}")


def _topology_regime_correlation(frame: pd.DataFrame, regime: pd.Series) -> float:
    values = frame["h1_landscape_l2_norm_z"].to_numpy(dtype=float)
    labels = regime.to_numpy(dtype=float)
    mask = np.isfinite(values) & np.isfinite(labels)
    if int(mask.sum()) < 3:
        return float("nan")
    x = values[mask]
    y = labels[mask]
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _surrogate_controls(quick: bool) -> dict[str, object]:
    start = time.perf_counter()
    methods = ["iaaft", "moving_block_bootstrap", "phase_randomized"]
    count = 1 if quick else 5
    seeds = _scenario_seeds("P1", count)
    per_method: dict[str, dict[str, object]] = {}
    failures: list[str] = []
    all_methods_passed = True
    for method_index, method in enumerate(methods):
        method_start = time.perf_counter()
        deltas: list[float] = []
        baseline_prs: list[float] = []
        regime_correlations: list[float] = []
        per_seed: list[dict[str, object]] = []
        negative_seed_shift = 50000 + method_index * 1000
        for seed in seeds:
            try:
                simulation = build_scenario_simulation("P1", seed=seed, quick=quick)
                base_returns = simulation.returns.to_numpy(dtype=float)
                surrogate_values = _surrogate_returns(
                    method,
                    base_returns,
                    seed + negative_seed_shift,
                )
                surrogate = MarketSimulation(
                    prices=simulation.prices,
                    returns=pd.Series(
                        surrogate_values,
                        index=simulation.returns.index,
                        name="return",
                    ),
                    labels=simulation.labels,
                    regime=simulation.regime,
                    crash_mask=simulation.crash_mask,
                )
                frame = build_lab_features(surrogate)
                comparison = evaluate_feature_sets(
                    frame,
                    frame["label"],
                    list(BASELINE_FEATURE_COLUMNS),
                    [*BASELINE_FEATURE_COLUMNS, *PRIMARY_TDA_COLUMNS],
                    model=LAB_MODEL,
                    splitter=_lab_splitter(),
                    threshold=0.5,
                )
                delta_pr = float(comparison.delta_pr_auc)
                baseline_pr = float(comparison.baseline.pooled_metrics["average_precision"])
                deltas.append(delta_pr)
                baseline_prs.append(baseline_pr)
                correlation: float | None = None
                if simulation.regime is not None:
                    correlation = _topology_regime_correlation(frame, simulation.regime)
                    regime_correlations.append(correlation)
                per_seed.append(
                    {
                        "seed": int(seed),
                        "delta_pr_auc": delta_pr,
                        "baseline_pr_auc": baseline_pr,
                        "topology_regime_correlation": correlation,
                        "failure": None,
                    }
                )
            except Exception as exc:  # pragma: no cover - reported failure
                message = f"{type(exc).__name__}: {exc}"
                failures.append(f"{method} seed {seed}: {message}")
                per_seed.append(
                    {
                        "seed": int(seed),
                        "delta_pr_auc": None,
                        "baseline_pr_auc": None,
                        "topology_regime_correlation": None,
                        "failure": message,
                    }
                )
        finite_deltas = [value for value in deltas if np.isfinite(value)]
        finite_baseline = [value for value in baseline_prs if np.isfinite(value)]
        finite_corr = [value for value in regime_correlations if np.isfinite(value)]
        mean_delta = float(np.mean(finite_deltas)) if finite_deltas else None
        mean_baseline = float(np.mean(finite_baseline)) if finite_baseline else None
        mean_corr = float(np.mean(np.abs(finite_corr))) if finite_corr else None
        method_passed = bool(
            mean_delta is not None
            and mean_delta <= THRESHOLDS["min_delta_pr_auc"]
            and mean_baseline is not None
            and 0.0 <= mean_baseline <= 1.0
            and mean_corr is not None
            and mean_corr <= 0.20
        )
        if not method_passed:
            all_methods_passed = False
            failures.append(f"{method} did not destroy topology/incremental TDA power")
        per_method[method] = {
            "passed": method_passed,
            "mean_delta_pr_auc": mean_delta,
            "mean_baseline_pr_auc": mean_baseline,
            "mean_abs_topology_regime_correlation": mean_corr,
            "per_seed": per_seed,
            "runtime_seconds": max(time.perf_counter() - method_start, 1e-9),
        }
    return {
        "passed": all_methods_passed and not failures,
        "methods": methods,
        "per_method": per_method,
        "n_seeds": count,
        "runtime_seconds": max(time.perf_counter() - start, 1e-9),
        "failures": failures,
    }


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def run_lab(quick: bool = False, master_seed: int = MASTER_SEED) -> dict[str, Any]:
    """Run the synthetic calibration lab and return a strict-JSON-safe report."""
    start = time.perf_counter()
    if isinstance(quick, bool) is False:
        raise ValueError("quick must be a boolean")
    if not isinstance(master_seed, (int, np.integer)) or isinstance(master_seed, bool):
        raise ValueError("master_seed must be an integer")
    # The module-level seed layout is fixed; a different master seed shifts the
    # scenario offsets while preserving determinism.
    seed_counts = QUICK_SEED_COUNTS if quick else FULL_SEED_COUNTS
    n_replicates = QUICK_BOOTSTRAP_REPLICATES if quick else FULL_BOOTSTRAP_REPLICATES
    seed_offsets = {
        "N0": 0,
        "N1": 1000,
        "P1": 2000,
        "P2": 3000,
    }
    scenario_seeds: dict[str, list[int]] = {}
    tasks: list[tuple[str, int, bool, int]] = []
    for scenario in SCENARIO_NAMES:
        seeds = [
            int(master_seed) + seed_offsets[scenario] + index
            for index in range(seed_counts[scenario])
        ]
        scenario_seeds[scenario] = seeds
        for seed in seeds:
            tasks.append((scenario, seed, quick, n_replicates))

    if quick:
        all_results = [_evaluate_seed_safe(*task) for task in tasks]
    else:
        workers = max(1, min(8, os.cpu_count() or 1))
        with ProcessPoolExecutor(max_workers=workers) as executor:
            all_results = list(executor.map(_evaluate_seed_safe_args, tasks, chunksize=1))

    results_by_scenario: dict[str, list[dict[str, object]]] = {name: [] for name in SCENARIO_NAMES}
    cursor = 0
    for scenario in SCENARIO_NAMES:
        count = seed_counts[scenario]
        results_by_scenario[scenario] = all_results[cursor : cursor + count]
        cursor += count

    scenarios: dict[str, Any] = {}
    for scenario in SCENARIO_NAMES:
        scenarios[scenario] = _aggregate_scenario(
            scenario,
            scenario_seeds[scenario],
            results_by_scenario[scenario],
        )

    controls: dict[str, Any] = {
        "shuffled_kfold": _shuffled_control(),
        "label_permutation": _label_permutation_control(quick),
        "surrogates": _surrogate_controls(quick),
    }
    all_passed = all(bool(scenario["pass"]) for scenario in scenarios.values()) and all(
        bool(control["passed"]) for control in controls.values()
    )

    report = {
        "protocol_version": PROTOCOL_VERSION,
        "master_seed": int(master_seed),
        "config": {
            "quick": bool(quick),
            "scenario_n": QUICK_N if quick else FULL_N,
            "seeds": seed_counts,
            "bootstrap_block_length": DEFAULT_BLOCK_LENGTH,
            "bootstrap_n_replicates": n_replicates,
            "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
            "bootstrap_alpha": THRESHOLDS["nominal_alpha"],
            "splitter": _lab_splitter_report(),
            "model": LAB_MODEL,
            "topological_window": LAB_TOPOLOGICAL_CONFIG.window,
            "topological_dim": LAB_TOPOLOGICAL_CONFIG.dim,
            "topological_delay": LAB_TOPOLOGICAL_CONFIG.delay,
            "topological_normalization_min_periods": (
                LAB_TOPOLOGICAL_CONFIG.normalization_min_periods
            ),
            "garch_status": "deferred",
        },
        "thresholds": dict(THRESHOLDS),
        "scenarios": scenarios,
        "controls": controls,
        "all_passed": bool(all_passed),
        "runtime_seconds": max(time.perf_counter() - start, 1e-9),
    }
    return cast(dict[str, Any], _json_safe(report))
