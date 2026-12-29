#!/usr/bin/env python3
"""Run the frozen Phase 3 walk-forward evaluation, controls and sensitivities.

Implements the pre-registered protocol in ``docs/ANALYSIS_PLAN.md`` (v1.0.2)
on the frozen Phase 2 market features, labels, folds and episodes. The script
verifies frozen inputs first, writes processed artifacts under
``data/processed/phase3/`` and produces the run manifest and report.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tda_engine.data.labels import make_drawdown_labels
from tda_engine.data.splits import WalkForwardSplit
from tda_engine.evaluation.controls import evaluate_feature_sets
from tda_engine.evaluation.metrics import average_precision
from tda_engine.evaluation.phase3 import (
    B_VOL_COLUMNS,
    BASELINE_COLUMNS,
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_BLOCK_LENGTH,
    BOOTSTRAP_N_REPLICATES,
    BOOTSTRAP_SEED,
    EPISODE_RULES,
    EPISODE_SEARCH_SESSIONS,
    PERMUTATION_BLOCK_LENGTH,
    PERMUTATION_SEEDS,
    PRIMARY_AUGMENTED_COLUMNS,
    PRIMARY_TDA_FEATURES,
    RAW_TDA_FEATURES,
    SHUFFLED_KFOLD_SEED,
    SURROGATE_BLOCK_LENGTH,
    SURROGATE_METHODS,
    SURROGATE_SEEDS,
    build_fold_diagnostic_table,
    build_tda_block_from_returns,
    classify_decision,
    compute_decision_gates,
    compute_fold_alarm_thresholds,
    evaluate_permuted_walk_forward,
    evaluate_primary,
    evaluate_shuffled_control,
    evaluate_surrogate_run,
    fold_sign_summary,
    frozen_splitter,
    paired_bootstrap_difference,
    run_episode_diagnostics,
    summarize_permutation_control,
    summarize_surrogate_control,
    validate_design,
)
from tda_engine.features.market import PRIMARY_TDA_COLUMNS
from tda_engine.features.volatility import log_returns
from tda_engine.io.phase3 import (
    PHASE3_OUTPUT_FILENAMES,
    build_phase3_manifest,
    get_git_status,
    get_git_status_ignoring_untracked,
    load_phase3_inputs,
    render_phase3_report,
    resolve_phase3_run_paths,
    verify_frozen_phase3_inputs,
    write_phase3_outputs,
    write_strict_json,
)

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "python scripts/run_phase3_evaluation.py"
PHASE3_SOURCE_PATHS = (
    Path(__file__).relative_to(ROOT).as_posix(),
    *(
        path.relative_to(ROOT).as_posix()
        for path in sorted((ROOT / "src" / "tda_engine").rglob("*.py"))
    ),
)
SURROGATE_WORKERS = 4
CAUSALITY_TEST_FILES = [
    "tests/test_leakage.py",
    "tests/embedding/test_embedding_causality.py",
    "tests/features/test_market.py",
    "tests/features/test_normalization.py",
    "tests/features/test_baseline.py",
    "tests/features/test_topological.py",
]
CAUSALITY_KEYWORD = "causal or causality or poison or poisoning or truncation or leakage or future"


def _bootstrap_dict(result: Any) -> dict[str, Any]:
    return {
        "point_estimate": float(result.point_estimate),
        "ci_low": float(result.ci_low),
        "ci_high": float(result.ci_high),
        "n_valid": int(result.n_valid),
        "n_replicates": int(result.n_replicates),
    }


def _persistence_comparison(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    baseline_columns: tuple[str, ...],
    augmented_columns: tuple[str, ...],
    model: str,
    splitter: WalkForwardSplit,
) -> dict[str, Any]:
    comparison = evaluate_feature_sets(
        features,
        labels,
        baseline_columns,
        augmented_columns,
        model=model,
        splitter=splitter,
    )
    metrics_b = comparison.baseline.pooled_metrics
    metrics_bt = comparison.augmented.pooled_metrics
    pred_b = comparison.baseline.predictions
    pred_bt = comparison.augmented.predictions
    if not pred_b.index.equals(pred_bt.index):
        raise ValueError(f"{model} persistence predictions have different rows")
    y_true = pred_b["y_true"].to_numpy(dtype=float)
    score_b = pred_b["score"].to_numpy(dtype=float)
    score_bt = pred_bt["score"].to_numpy(dtype=float)
    bootstrap = paired_bootstrap_difference(
        y_true,
        score_bt,
        score_b,
        metric=average_precision,
    )
    baseline_pr = float(metrics_b["average_precision"])
    augmented_pr = float(metrics_bt["average_precision"])
    delta_pr = float(comparison.delta_pr_auc)
    relative = (
        delta_pr / baseline_pr if np.isfinite(baseline_pr) and baseline_pr > 0 else float("nan")
    )
    return {
        "columns": list(baseline_columns),
        "augmented_columns": list(augmented_columns),
        "rows": int(len(pred_bt)),
        "events": int(y_true.sum()),
        "pr_auc_baseline": baseline_pr,
        "pr_auc_augmented": augmented_pr,
        "delta_pr_auc": delta_pr,
        "relative_improvement": float(relative),
        "roc_auc_baseline": float(metrics_b["roc_auc"]),
        "roc_auc_augmented": float(metrics_bt["roc_auc"]),
        "delta_roc_auc": float(comparison.delta_roc_auc),
        "bootstrap_pr": _bootstrap_dict(bootstrap),
        "pass": bool(np.isfinite(delta_pr) and delta_pr > 0.0),
    }


def _run_causality_suite(project_root: Path) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        *CAUSALITY_TEST_FILES,
        "-k",
        CAUSALITY_KEYWORD,
    ]
    started = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    return {
        "command": " ".join(command),
        "test_files": list(CAUSALITY_TEST_FILES),
        "keyword": CAUSALITY_KEYWORD,
        "returncode": int(result.returncode),
        "passed": bool(result.returncode == 0),
        "seconds": float(elapsed),
        "tail": (result.stdout + result.stderr).strip().splitlines()[-5:],
    }


def _real_tda_parity(
    features: pd.DataFrame,
    returns: pd.Series,
    folds: list[Any],
    fold_params: pd.DataFrame,
) -> dict[str, Any]:
    block = build_tda_block_from_returns(
        returns,
        folds=folds,
        fold_params=fold_params,
    )
    expected = features[list(PRIMARY_TDA_COLUMNS)].reindex(block.index)
    actual_values = block.to_numpy(dtype=float)
    expected_values = expected.to_numpy(dtype=float)
    same_nan_mask = bool(np.array_equal(np.isnan(actual_values), np.isnan(expected_values)))
    if same_nan_mask:
        finite_mask = np.isfinite(actual_values)
        if bool(finite_mask.any()):
            differences = np.abs(actual_values[finite_mask] - expected_values[finite_mask])
            max_abs_diff = float(np.max(differences))
        else:
            max_abs_diff = 0.0
    else:
        max_abs_diff = float("inf")
    exact = bool(same_nan_mask and np.array_equal(actual_values, expected_values, equal_nan=True))
    return {
        "passed": exact,
        "max_abs_diff": max_abs_diff,
        "same_nan_mask": same_nan_mask,
        "rows": int(len(block)),
        "columns": list(PRIMARY_TDA_COLUMNS),
    }


def _surrogate_worker(task: tuple[dict[str, Any], str, int]) -> dict[str, Any]:
    context, method, seed = task
    return evaluate_surrogate_run(
        returns=context["returns"],
        folds=context["folds"],
        fold_params=context["fold_params"],
        features=context["features"],
        labels=context["labels"],
        method=method,
        seed=seed,
        primary_dates=context["primary_dates"],
        block_length=SURROGATE_BLOCK_LENGTH,
        splitter=context["splitter"],
    )


def _evaluate_surrogates(
    *,
    returns: pd.Series,
    folds: list[Any],
    fold_params: pd.DataFrame,
    features: pd.DataFrame,
    labels: pd.Series,
    primary_dates: pd.DatetimeIndex,
    splitter: WalkForwardSplit,
) -> list[dict[str, Any]]:
    context = {
        "returns": returns,
        "folds": folds,
        "fold_params": fold_params,
        "features": features,
        "labels": labels,
        "primary_dates": primary_dates,
        "splitter": splitter,
    }
    tasks = [
        (context, method, int(seed))
        for method in SURROGATE_METHODS
        for seed in SURROGATE_SEEDS[method]
    ]
    workers = min(SURROGATE_WORKERS, len(tasks))
    context_mp = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context_mp,
    ) as executor:
        results = list(executor.map(_surrogate_worker, tasks))
    return results


def _label_variant_sensitivity(
    features: pd.DataFrame,
    index_level: pd.Series,
    *,
    splitter: WalkForwardSplit,
    folds: list[Any],
    frozen_labels: pd.Series,
) -> list[dict[str, Any]]:
    recreated_primary = make_drawdown_labels(index_level, horizon=20, threshold=0.07)
    if not recreated_primary.index.equals(frozen_labels.index):
        raise ValueError("frozen label recreation index mismatch")
    if not np.array_equal(
        recreated_primary.to_numpy(dtype=float),
        frozen_labels.to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise ValueError("frozen primary labels (H=20, delta=0.07) do not reproduce exactly")
    variants: list[dict[str, Any]] = []
    grid = [(10, 0.05), (10, 0.07), (10, 0.10), (20, 0.05), (20, 0.10)]
    for horizon, threshold in grid:
        labels = make_drawdown_labels(index_level, horizon=horizon, threshold=threshold)
        comparison = evaluate_feature_sets(
            features,
            labels,
            BASELINE_COLUMNS,
            PRIMARY_AUGMENTED_COLUMNS,
            model="logistic",
            splitter=splitter,
        )
        pred_b = comparison.baseline.predictions
        pred_bt = comparison.augmented.predictions
        fold_table = build_fold_diagnostic_table(pred_b, pred_bt, folds)
        signs = fold_sign_summary(fold_table)
        baseline_pr = float(comparison.baseline.pooled_metrics["average_precision"])
        augmented_pr = float(comparison.augmented.pooled_metrics["average_precision"])
        delta_pr = float(comparison.delta_pr_auc)
        relative = (
            delta_pr / baseline_pr if np.isfinite(baseline_pr) and baseline_pr > 0 else float("nan")
        )
        variants.append(
            {
                "name": f"H{horizon}_delta{threshold:.2f}",
                "horizon": int(horizon),
                "threshold": float(threshold),
                "rows": int(len(pred_bt)),
                "events": int(pred_bt["y_true"].sum()),
                "pr_auc_baseline": baseline_pr,
                "pr_auc_augmented": augmented_pr,
                "delta_pr_auc": delta_pr,
                "relative_improvement": float(relative),
                "roc_auc_baseline": float(comparison.baseline.pooled_metrics["roc_auc"]),
                "roc_auc_augmented": float(comparison.augmented.pooled_metrics["roc_auc"]),
                "delta_roc_auc": float(comparison.delta_roc_auc),
                "eligible_folds": int(signs["eligible_folds"]),
                "positive_folds": int(signs["positive_folds"]),
                "required_positive_folds": int(signs["required_positive_folds"]),
            }
        )
    return variants


def _single_comparison_sensitivity(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    augmented_columns: tuple[str, ...],
    splitter: WalkForwardSplit,
    folds: list[Any],
) -> dict[str, Any]:
    comparison = evaluate_feature_sets(
        features,
        labels,
        BASELINE_COLUMNS,
        augmented_columns,
        model="logistic",
        splitter=splitter,
    )
    pred_b = comparison.baseline.predictions
    pred_bt = comparison.augmented.predictions
    fold_table = build_fold_diagnostic_table(pred_b, pred_bt, folds)
    signs = fold_sign_summary(fold_table)
    baseline_pr = float(comparison.baseline.pooled_metrics["average_precision"])
    augmented_pr = float(comparison.augmented.pooled_metrics["average_precision"])
    delta_pr = float(comparison.delta_pr_auc)
    relative = (
        delta_pr / baseline_pr if np.isfinite(baseline_pr) and baseline_pr > 0 else float("nan")
    )
    return {
        "rows": int(len(pred_bt)),
        "events": int(pred_bt["y_true"].sum()),
        "pr_auc_baseline": baseline_pr,
        "pr_auc_augmented": augmented_pr,
        "delta_pr_auc": delta_pr,
        "relative_improvement": float(relative),
        "roc_auc_baseline": float(comparison.baseline.pooled_metrics["roc_auc"]),
        "roc_auc_augmented": float(comparison.augmented.pooled_metrics["roc_auc"]),
        "delta_roc_auc": float(comparison.delta_roc_auc),
        "eligible_folds": int(signs["eligible_folds"]),
        "positive_folds": int(signs["positive_folds"]),
        "required_positive_folds": int(signs["required_positive_folds"]),
        "prediction_index": pred_bt.index,
    }


def _walk_forward_variant(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    name: str,
    expanding: bool,
    embargo_days: int,
) -> dict[str, Any]:
    splitter = WalkForwardSplit(
        train_years=5,
        test_months=6,
        embargo_days=embargo_days,
        horizon_days=20,
        expanding=expanding,
        min_train_days=252,
    )
    folds = list(splitter.split(features.index))
    result = _single_comparison_sensitivity(
        features,
        labels,
        augmented_columns=PRIMARY_AUGMENTED_COLUMNS,
        splitter=splitter,
        folds=folds,
    )
    result.pop("prediction_index", None)
    return {
        "name": name,
        "expanding": bool(expanding),
        "embargo_days": int(embargo_days),
        "folds": int(len(folds)),
        **result,
    }


def _omitted_sensitivities() -> list[dict[str, str]]:
    return [
        {
            "name": "window_50_150_stride_5_10_embedding_variants",
            "reason": (
                "requires recomputing frozen TDA features and frozen embedding selection; "
                "Phase 3 must reuse frozen Phase 2 artifacts without regenerating features"
            ),
        },
        {
            "name": "landscape_p_entropy_betti_descriptors_persistence_images",
            "reason": (
                "secondary/exploratory vectorizations are not present in the frozen primary "
                "feature table and persistence images were never promoted past Phase 1"
            ),
        },
        {
            "name": "gradient_boosting_random_forest_calibrated_linear_models",
            "reason": (
                "not frozen in the primary artifacts; only the pre-specified secondary tree "
                "model is evaluated and no hyperparameter search is allowed"
            ),
        },
        {
            "name": "correlation_network_tda_and_earnings_conditioned_splits",
            "reason": (
                "requires new cross-sectional/earnings feature construction outside the frozen "
                "Phase 2 primary inputs"
            ),
        },
        {
            "name": "data_snapshot_refresh",
            "reason": "the data snapshot is frozen for Phase 3; no refresh is permitted",
        },
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify frozen inputs and alignment, then exit without evaluating.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Optional directory relative to the project root for a segregated run; "
            "artifacts, report and manifest are routed under it."
        ),
    )
    args = parser.parse_args(argv)
    run_paths = resolve_phase3_run_paths(ROOT, args.output_dir)
    if args.output_dir is None:
        command = COMMAND
    else:
        run_dir = (
            run_paths.report_path.parent.parent.resolve()
            .relative_to(Path(ROOT).resolve())
            .as_posix()
        )
        command = f"{COMMAND} --output-dir {run_dir}"
    started_total = time.perf_counter()

    verification = verify_frozen_phase3_inputs(ROOT)
    if args.verify_only:
        print(json.dumps(verification, indent=2, sort_keys=True))
        return 0
    allowed_run_untracked = [
        run_paths.report_path,
        *(run_paths.artifact_dir / filename for filename in PHASE3_OUTPUT_FILENAMES.values()),
    ]
    if get_git_status(ROOT) and get_git_status_ignoring_untracked(ROOT, allowed_run_untracked):
        raise ValueError("Canonical Phase 3 execution requires a clean Git worktree")

    inputs = load_phase3_inputs(ROOT)
    features = inputs.features
    labels = inputs.labels
    design_summary = validate_design(
        features,
        labels,
        inputs.fold_params,
        strict=True,
    )
    splitter = frozen_splitter()
    folds = list(splitter.split(features.index))
    if not inputs.gspc_prices.index.equals(features.index):
        raise ValueError("^GSPC price index does not align with frozen feature dates")
    index_level = inputs.labels_frame["index_level"].astype(float)
    if not index_level.index.equals(features.index):
        raise ValueError("frozen index_level dates do not align with frozen feature dates")
    returns = log_returns(inputs.gspc_prices)

    timings: dict[str, float] = {}

    started = time.perf_counter()
    primary = evaluate_primary(features, labels, splitter=splitter)
    timings["primary_seconds"] = time.perf_counter() - started

    pred_b = primary.comparison.baseline.predictions
    pred_bt = primary.comparison.augmented.predictions
    predictions_output = pd.DataFrame(
        {
            "fold": pred_b["fold"].astype(int),
            "y_true": pred_b["y_true"].astype(float),
            "score_B": pred_b["score"].astype(float),
            "score_BT": pred_bt["score"].astype(float),
        },
        index=pred_b.index.copy(),
    )
    predictions_output.index.name = "date"
    fold_deltas = primary.fold_table[["fold", "eligible", "delta_pr_auc", "delta_roc_auc"]].copy()

    started = time.perf_counter()
    persistence_b_vol = _persistence_comparison(
        features,
        labels,
        baseline_columns=B_VOL_COLUMNS,
        augmented_columns=(*B_VOL_COLUMNS, *PRIMARY_TDA_FEATURES),
        model="logistic",
        splitter=splitter,
    )
    persistence_tree = _persistence_comparison(
        features,
        labels,
        baseline_columns=BASELINE_COLUMNS,
        augmented_columns=PRIMARY_AUGMENTED_COLUMNS,
        model="tree",
        splitter=splitter,
    )
    persistence = {"B_vol": persistence_b_vol, "tree": persistence_tree}
    timings["persistence_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    valid_locked = (
        features["is_locked_test_row"].to_numpy(dtype=bool)
        & labels.notna().to_numpy(dtype=bool)
        & np.isfinite(labels.to_numpy(dtype=float))
    )
    shuffled = evaluate_shuffled_control(
        features.loc[valid_locked],
        labels.loc[valid_locked],
        purged_baseline_metrics=primary.metrics_baseline,
        purged_augmented_metrics=primary.metrics_augmented,
    )
    perm_runs: list[dict[str, Any]] = []
    for seed in PERMUTATION_SEEDS:
        perm_runs.append(
            evaluate_permuted_walk_forward(
                features,
                labels,
                splitter=splitter,
                permutation_seed=int(seed),
                block_length=PERMUTATION_BLOCK_LENGTH,
            )
        )
    perm_summary = summarize_permutation_control(perm_runs)
    timings["permutation_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    surrogate_runs = _evaluate_surrogates(
        returns=returns,
        folds=folds,
        fold_params=inputs.fold_params,
        features=features,
        labels=labels,
        primary_dates=pred_bt.index,
        splitter=splitter,
    )
    surrogate_summary = summarize_surrogate_control(surrogate_runs)
    timings["surrogates_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    causality_suite = _run_causality_suite(ROOT)
    real_tda_parity = _real_tda_parity(
        features,
        returns,
        folds,
        inputs.fold_params,
    )
    timings["leakage_checks_seconds"] = time.perf_counter() - started

    controls = {
        "shuffled_kfold": shuffled,
        "label_permutation": {
            "seeds": [int(seed) for seed in PERMUTATION_SEEDS],
            "block_length": int(PERMUTATION_BLOCK_LENGTH),
            "train_only": True,
            "per_fold_seed": "seed + fold_id",
            "runs": perm_runs,
            "summary": perm_summary,
        },
        "surrogates": {
            "methods": list(SURROGATE_METHODS),
            "block_length": int(SURROGATE_BLOCK_LENGTH),
            "scope": "TDA-on-surrogate-returns; real baseline and labels",
            "runs": surrogate_runs,
            "summary": surrogate_summary,
        },
        "causality_suite": {
            "passed": bool(causality_suite["passed"]),
            "returncode": int(causality_suite["returncode"]),
            "command": causality_suite["command"],
            "seconds": float(causality_suite["seconds"]),
            "tail": causality_suite["tail"],
        },
        "real_tda_parity": real_tda_parity,
    }

    leakage_checks = {
        "verification_passed": True,
        "shuffled_control_passed": bool(shuffled["pass"]),
        "permutation_control_passed": bool(perm_summary["pass"]),
        "surrogate_control_passed": bool(surrogate_summary["pass"]),
        "causality_suite_passed": bool(causality_suite["passed"]),
        "real_tda_parity_passed": bool(real_tda_parity["passed"]),
    }
    leakage_checks["all_passed"] = bool(all(leakage_checks.values()))

    summary = primary.summary
    gates = compute_decision_gates(
        delta_pr_auc=float(summary["delta_pr_auc"]),
        baseline_pr_auc=float(summary["pr_auc_baseline"]),
        bootstrap_pr_ci_low=float(summary["bootstrap_pr_ci_low"]),
        bootstrap_pr_n_valid=int(summary["bootstrap_pr_n_valid"]),
        bootstrap_pr_n_replicates=int(summary["bootstrap_pr_n_replicates"]),
        positive_folds=int(primary.fold_signs["positive_folds"]),
        eligible_folds=int(primary.fold_signs["eligible_folds"]),
        persistence_b_vol_delta=float(persistence_b_vol["delta_pr_auc"]),
        persistence_tree_delta=float(persistence_tree["delta_pr_auc"]),
        leakage_checks_pass=bool(leakage_checks["all_passed"]),
    )
    primary_metrics_valid = bool(
        np.isfinite(summary["pr_auc_baseline"])
        and np.isfinite(summary["pr_auc_augmented"])
        and np.isfinite(summary["delta_pr_auc"])
        and bool(summary["prediction_dates_locked_valid"])
        and int(summary["rows"]) == int(design_summary["valid_label_rows"])
    )
    decision = classify_decision(
        gates,
        delta_pr_auc=float(summary["delta_pr_auc"]),
        ci_low=float(summary["bootstrap_pr_ci_low"]),
        primary_metrics_valid=primary_metrics_valid,
    )

    primary_metrics = {
        "analysis_plan_version": verification["analysis_plan_version"],
        "design": {
            "primary_model": "logistic",
            "secondary_model": "tree",
            "baseline_columns": list(BASELINE_COLUMNS),
            "primary_tda_features": list(PRIMARY_TDA_FEATURES),
            "augmented_columns": list(PRIMARY_AUGMENTED_COLUMNS),
            "b_vol_columns": list(B_VOL_COLUMNS),
            "walk_forward": {
                "train_years": int(splitter.train_years),
                "test_months": int(splitter.test_months),
                "embargo_days": int(splitter.embargo_days),
                "horizon_days": int(splitter.horizon_days),
                "expanding": bool(splitter.expanding),
                "min_train_days": int(splitter.min_train_days),
            },
            "bootstrap": {
                "block_length": int(BOOTSTRAP_BLOCK_LENGTH),
                "n_replicates": int(BOOTSTRAP_N_REPLICATES),
                "seed": int(BOOTSTRAP_SEED),
                "alpha": float(BOOTSTRAP_ALPHA),
            },
            "threshold": 0.5,
        },
        "counts": {
            "dates": int(design_summary["dates"]),
            "fold_count": int(design_summary["fold_count"]),
            "locked_rows": int(design_summary["locked_rows"]),
            "pre_test_rows": int(design_summary["pre_test_rows"]),
            "valid_label_rows": int(design_summary["valid_label_rows"]),
            "missing_label_rows": int(design_summary["missing_label_rows"]),
            "events": int(design_summary["events"]),
            "event_rate": float(design_summary["event_rate"]),
            "zero_event_folds": list(design_summary["zero_event_folds"]),
            "eligible_folds": list(design_summary["eligible_folds"]),
            "events_by_fold": list(design_summary["events_by_fold"]),
        },
        "metrics_baseline": primary.metrics_baseline,
        "metrics_augmented": primary.metrics_augmented,
        "summary": summary,
        "bootstrap_pr": _bootstrap_dict(primary.bootstrap_pr),
        "bootstrap_roc": _bootstrap_dict(primary.bootstrap_roc),
        "fold_signs": primary.fold_signs,
        "persistence": persistence,
        "leakage_checks": leakage_checks,
        "decision_gates": gates,
        "decision": decision,
    }

    started = time.perf_counter()
    thresholds = compute_fold_alarm_thresholds(
        features,
        labels,
        splitter=splitter,
        expected_predictions={"B": pred_b, "B_T": pred_bt},
    )
    episode_result = run_episode_diagnostics(
        features,
        inputs.episodes,
        predictions_b=pred_b,
        predictions_bt=pred_bt,
        thresholds=thresholds,
        search_sessions=EPISODE_SEARCH_SESSIONS,
    )
    diagnostics = episode_result.diagnostics
    detected_counts = {
        rule: int((diagnostics[f"detected_{rule}"].astype(bool)).sum()) for rule in EPISODE_RULES
    }
    episode_summary = {
        "episode_count": int(len(diagnostics)),
        "detected_counts": detected_counts,
        "missed_episodes": episode_result.missed_by_rule,
    }
    timings["episodes_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    label_variants = _label_variant_sensitivity(
        features,
        index_level,
        splitter=splitter,
        folds=folds,
        frozen_labels=labels,
    )
    raw_sensitivity = _single_comparison_sensitivity(
        features,
        labels,
        augmented_columns=(*BASELINE_COLUMNS, *RAW_TDA_FEATURES),
        splitter=splitter,
        folds=folds,
    )
    raw_primary_index = raw_sensitivity.pop("prediction_index")
    raw_sensitivity["same_rows_as_primary"] = bool(raw_primary_index.equals(pred_bt.index))
    walk_forward_variants = [
        _walk_forward_variant(
            features,
            labels,
            name="rolling_embargo20",
            expanding=False,
            embargo_days=20,
        ),
        _walk_forward_variant(
            features,
            labels,
            name="expanding_embargo40",
            expanding=True,
            embargo_days=40,
        ),
        _walk_forward_variant(
            features,
            labels,
            name="rolling_embargo40",
            expanding=False,
            embargo_days=40,
        ),
    ]
    sensitivities = {
        "scope": "exploratory_only_not_used_for_primary_decision",
        "label_variants": label_variants,
        "raw_tda": raw_sensitivity,
        "walk_forward_variants": walk_forward_variants,
        "omitted": _omitted_sensitivities(),
    }
    timings["sensitivities_seconds"] = time.perf_counter() - started

    output_paths = write_phase3_outputs(
        ROOT,
        output_subdir=run_paths.output_subdir,
        primary_predictions=predictions_output.reset_index(),
        fold_metrics=primary.fold_table,
        fold_deltas=fold_deltas,
        primary_metrics=primary_metrics,
        controls=controls,
        episode_diagnostics=diagnostics,
        episode_feature_timing=episode_result.feature_timing,
        episode_alarm_thresholds=thresholds.reset_index(),
        sensitivities=sensitivities,
    )

    timings["total_seconds"] = time.perf_counter() - started_total
    runtime = {
        "total_seconds": float(timings["total_seconds"]),
        "stages_seconds": {
            key: float(value) for key, value in timings.items() if key != "total_seconds"
        },
        "surrogate_workers": int(SURROGATE_WORKERS),
        "platform": platform.platform(),
    }
    seeds = {
        "bootstrap": int(BOOTSTRAP_SEED),
        "shuffled_kfold": int(SHUFFLED_KFOLD_SEED),
        "permutation": [int(seed) for seed in PERMUTATION_SEEDS],
        "permutation_block_length": int(PERMUTATION_BLOCK_LENGTH),
        "surrogate_block_length": int(SURROGATE_BLOCK_LENGTH),
        "surrogates": {
            method: [int(seed) for seed in seeds_list]
            for method, seeds_list in SURROGATE_SEEDS.items()
        },
    }
    generated_at = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    provisional_manifest = build_phase3_manifest(
        ROOT,
        output_paths=output_paths,
        report_path=None,
        verification=verification,
        runtime=runtime,
        seeds=seeds,
        command=command,
        generated_at=generated_at,
        source_paths=PHASE3_SOURCE_PATHS,
    )
    report_text = render_phase3_report(
        provisional_manifest,
        primary_metrics=primary_metrics,
        controls=controls,
        sensitivities=sensitivities,
        episode_diagnostics=diagnostics,
        episode_summary=episode_summary,
    )
    report_path = run_paths.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    manifest = build_phase3_manifest(
        ROOT,
        output_paths=output_paths,
        report_path=report_path,
        verification=verification,
        runtime=runtime,
        seeds=seeds,
        command=command,
        generated_at=generated_at,
        source_paths=PHASE3_SOURCE_PATHS,
    )
    write_strict_json(run_paths.manifest_path, manifest)
    print(
        json.dumps(
            {
                "decision": decision["decision"],
                "delta_pr_auc": float(summary["delta_pr_auc"]),
                "bootstrap_pr_ci": [
                    float(summary["bootstrap_pr_ci_low"]),
                    float(summary["bootstrap_pr_ci_high"]),
                ],
                "gates": gates,
                "report": (report_path.resolve().relative_to(Path(ROOT).resolve()).as_posix()),
                "total_seconds": float(timings["total_seconds"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
