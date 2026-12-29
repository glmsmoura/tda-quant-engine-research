"""Feature: Phase 3 artifact writers, strict JSON, manifest and report contract.

Covers strict JSON sanitization, Phase 2 output hash drift detection, the
Phase 3 output file set and manifest entry contract, report section coverage
and the committed Phase 3 artifact/report integration contract.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tda_engine.io.manifest import sha256
from tda_engine.io.phase3 import (
    PHASE3_OUTPUT_FILENAMES,
    build_phase3_manifest,
    get_git_head,
    get_git_status,
    get_git_status_ignoring_untracked,
    sanitize_json,
    strict_json_dumps,
    verify_frozen_phase3_inputs,
    verify_phase2_manifest_outputs,
    write_phase3_outputs,
    write_strict_json,
)

ROOT = Path(__file__).resolve().parents[1]


def test_sanitize_json_and_strict_json_dumps_handle_non_finite_and_numpy() -> None:
    """Given nested payloads containing NaN, infinities and numpy scalars.
    When sanitize_json and strict_json_dumps are called.
    Then non-finite floats become null, numpy values become native and the
    output parses as strict JSON without NaN/Infinity tokens.
    """
    payload = {
        "nan": float("nan"),
        "pos_inf": np.float64(np.inf),
        "neg_inf": float("-inf"),
        "int": np.int64(7),
        "float": np.float64(1.25),
        "bool": np.bool_(True),
        "nested": [np.float32(np.nan), {"date": pd.Timestamp("2026-12-28")}],
    }
    sanitized = sanitize_json(payload)

    assert sanitized["nan"] is None
    assert sanitized["pos_inf"] is None
    assert sanitized["neg_inf"] is None
    assert sanitized["int"] == 7 and type(sanitized["int"]) is int
    assert sanitized["float"] == 1.25 and type(sanitized["float"]) is float
    assert sanitized["bool"] is True
    assert sanitized["nested"][0] is None
    assert sanitized["nested"][1]["date"] == "2026-12-28T00:00:00"

    text = strict_json_dumps(payload)
    assert "NaN" not in text and "Infinity" not in text
    parsed = json.loads(text)
    assert parsed["nan"] is None
    assert parsed["int"] == 7


def test_write_strict_json_creates_file_with_trailing_newline(tmp_path: Path) -> None:
    """Given a payload with a non-finite value and a nested output directory.
    When write_strict_json writes it.
    Then the file exists, ends with newline and parses as strict JSON.
    """
    target = tmp_path / "nested" / "payload.json"
    write_strict_json(target, {"value": float("nan"), "ok": True})
    text = target.read_text(encoding="utf-8")

    assert target.is_file()
    assert text.endswith("\n")
    assert "NaN" not in text
    assert json.loads(text) == {"value": None, "ok": True}


def test_verify_phase2_manifest_outputs_detects_hash_and_size_drift(
    tmp_path: Path,
) -> None:
    """Given a temporary Phase 2 manifest referencing a local CSV artifact.
    When the file hash or recorded size is tampered.
    Then verification accepts the intact file and raises ValueError on drift.
    """
    target = tmp_path / "data" / "processed" / "artifact.csv"
    target.parent.mkdir(parents=True)
    target.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    entry = {
        "path": "data/processed/artifact.csv",
        "rows": 2,
        "columns": 2,
        "size_bytes": target.stat().st_size,
        "sha256": sha256(target),
    }
    manifest = {"outputs": {"artifact": entry}}

    assert verify_phase2_manifest_outputs(tmp_path, manifest) == {"artifact": entry}

    hash_drift = {"outputs": {"artifact": {**entry, "sha256": "0" * 64}}}
    with pytest.raises(ValueError, match="hash"):
        verify_phase2_manifest_outputs(tmp_path, hash_drift)

    size_drift = {"outputs": {"artifact": {**entry, "size_bytes": entry["size_bytes"] + 1}}}
    with pytest.raises(ValueError, match="size"):
        verify_phase2_manifest_outputs(tmp_path, size_drift)


def _fixture_primary_metrics() -> dict[str, object]:
    return {
        "analysis_plan_version": "1.0.2",
        "design": {
            "primary_model": "logistic",
            "secondary_model": "tree",
            "baseline_columns": ["rv20"],
            "primary_tda_features": ["h1_landscape_l2_norm_z", "h1_wasserstein2_prev_z"],
            "augmented_columns": ["rv20", "h1_landscape_l2_norm_z"],
            "b_vol_columns": ["rv20"],
            "walk_forward": {"train_years": 5, "test_months": 6},
            "bootstrap": {
                "block_length": 60,
                "n_replicates": 5000,
                "seed": 20261219,
                "alpha": 0.05,
            },
            "threshold": 0.5,
        },
        "counts": {
            "fold_count": 38,
            "locked_rows": 4772,
            "pre_test_rows": 1258,
            "valid_label_rows": 4752,
            "missing_label_rows": 20,
            "events": 486,
            "event_rate": 486 / 4752,
            "zero_event_folds": [3, 6],
            "eligible_folds": [0, 1],
        },
        "metrics_baseline": {
            "average_precision": 0.2,
            "roc_auc": 0.7,
            "brier_score": 0.08,
            "log_loss": 0.3,
            "lift_top_decile": 1.5,
            "lift_top_5pct": 1.8,
            "recall_at_fpr_10pct": 0.3,
            "precision_at_0_5": 0.4,
            "recall_at_0_5": 0.2,
            "fpr_at_0_5": 0.1,
            "accuracy_at_0_5": 0.85,
            "calibration_intercept": 0.0,
            "calibration_slope": 1.0,
            "tp": 10,
            "fp": 5,
            "tn": 90,
            "fn": 15,
        },
        "metrics_augmented": {
            "average_precision": 0.21,
            "roc_auc": 0.71,
            "brier_score": 0.08,
            "log_loss": 0.3,
            "lift_top_decile": 1.55,
            "lift_top_5pct": 1.85,
            "recall_at_fpr_10pct": 0.31,
            "precision_at_0_5": 0.41,
            "recall_at_0_5": 0.21,
            "fpr_at_0_5": 0.1,
            "accuracy_at_0_5": 0.85,
            "calibration_intercept": 0.0,
            "calibration_slope": 1.0,
            "tp": 11,
            "fp": 5,
            "tn": 90,
            "fn": 14,
        },
        "summary": {
            "pr_auc_baseline": 0.2,
            "pr_auc_augmented": 0.21,
            "delta_pr_auc": 0.01,
            "relative_improvement": 0.05,
            "bootstrap_pr_ci_low": -0.001,
            "bootstrap_pr_ci_high": 0.02,
            "bootstrap_pr_n_valid": 5000,
            "bootstrap_pr_n_replicates": 5000,
            "delta_roc_auc": 0.01,
            "bootstrap_roc_ci_low": -0.002,
            "bootstrap_roc_ci_high": 0.02,
            "prediction_dates_locked_valid": True,
        },
        "bootstrap_pr": {
            "point_estimate": 0.01,
            "ci_low": -0.001,
            "ci_high": 0.02,
            "n_valid": 5000,
            "n_replicates": 5000,
        },
        "bootstrap_roc": {
            "point_estimate": 0.01,
            "ci_low": -0.002,
            "ci_high": 0.02,
            "n_valid": 5000,
            "n_replicates": 5000,
        },
        "fold_signs": {
            "eligible_folds": 23,
            "positive_folds": 10,
            "negative_folds": 13,
            "tied_or_missing_folds": 0,
            "required_positive_folds": 16,
            "eligible_fold_ids": [0, 1],
            "positive_fold_ids": [0],
        },
        "persistence": {
            "B_vol": {
                "columns": ["rv20"],
                "rows": 4752,
                "pr_auc_baseline": 0.18,
                "pr_auc_augmented": 0.19,
                "delta_pr_auc": 0.01,
                "relative_improvement": 0.055,
                "roc_auc_baseline": 0.68,
                "roc_auc_augmented": 0.69,
                "delta_roc_auc": 0.01,
                "bootstrap_pr": {"point_estimate": 0.01, "ci_low": -0.001},
                "pass": True,
            },
            "tree": {
                "columns": ["rv20"],
                "rows": 4752,
                "pr_auc_baseline": 0.15,
                "pr_auc_augmented": 0.16,
                "delta_pr_auc": 0.01,
                "relative_improvement": 0.066,
                "roc_auc_baseline": 0.6,
                "roc_auc_augmented": 0.61,
                "delta_roc_auc": 0.01,
                "bootstrap_pr": {"point_estimate": 0.01, "ci_low": -0.001},
                "pass": True,
            },
        },
        "decision_gates": {
            "g1": False,
            "g2": False,
            "g3": False,
            "g4": True,
            "g5": False,
            "g5_status": "NOT_ESTABLISHED",
            "g5_operational_thresholds": None,
            "all_passed": False,
            "relative_improvement": 0.05,
            "required_positive_folds": 16,
            "bootstrap_n_valid": 5000,
        },
        "decision": {"decision": "REJECTED", "reasons": ["95% bootstrap CI lower bound <= 0"]},
        "leakage_checks": {
            "verification_passed": True,
            "shuffled_control_passed": True,
            "permutation_control_passed": True,
            "surrogate_control_passed": True,
            "causality_suite_passed": True,
            "real_tda_parity_passed": True,
            "all_passed": True,
        },
    }


def _fixture_controls() -> dict[str, object]:
    return {
        "shuffled_kfold": {
            "n_splits": 5,
            "seed": 0,
            "rows_baseline": 100,
            "rows_augmented": 100,
            "same_rows": True,
            "shuffled_baseline": {"average_precision": 0.3, "roc_auc": 0.75},
            "shuffled_augmented": {"average_precision": 0.35, "roc_auc": 0.8},
            "purged_baseline": {"average_precision": 0.2, "roc_auc": 0.7},
            "purged_augmented": {"average_precision": 0.21, "roc_auc": 0.71},
            "delta_pr_auc": 0.05,
            "delta_roc_auc": 0.05,
            "inflated_pr_auc": True,
            "inflated_roc_auc": True,
            "pass": True,
        },
        "label_permutation": {
            "seeds": [20262219, 20262220],
            "block_length": 60,
            "train_only": True,
            "per_fold_seed": "seed + fold_id",
            "runs": [],
            "summary": {
                "n_runs": 2,
                "mean_delta_pr_auc": 0.0001,
                "mean_abs_delta_pr_auc": 0.001,
                "mean_pr_auc_baseline": 0.1,
                "mean_pr_auc_augmented": 0.1001,
                "mean_roc_auc_baseline": 0.51,
                "mean_roc_auc_augmented": 0.511,
                "max_abs_delta_pr_auc": 0.001,
                "pass": True,
            },
        },
        "surrogates": {
            "methods": ["phase_randomized", "iaaft", "moving_block_bootstrap", "garch_t"],
            "block_length": 60,
            "scope": "TDA-on-surrogate-returns; real baseline and labels",
            "runs": [],
            "summary": {
                "n_runs": 12,
                "per_method": {},
                "global_mean_delta_pr_auc": 0.0002,
                "max_method_mean_delta_pr_auc": 0.0005,
                "pass": True,
            },
        },
        "causality_suite": {"passed": True, "returncode": 0},
        "real_tda_parity": {"passed": True, "max_abs_diff": 0.0},
    }


def _fixture_sensitivities() -> dict[str, object]:
    return {
        "scope": "exploratory_only_not_used_for_primary_decision",
        "label_variants": [
            {
                "name": "H10_delta0.05",
                "horizon": 10,
                "threshold": 0.05,
                "rows": 4762,
                "events": 700,
                "pr_auc_baseline": 0.2,
                "pr_auc_augmented": 0.201,
                "delta_pr_auc": 0.001,
                "relative_improvement": 0.005,
                "roc_auc_baseline": 0.7,
                "roc_auc_augmented": 0.701,
                "delta_roc_auc": 0.001,
                "eligible_folds": 30,
                "positive_folds": 15,
                "required_positive_folds": 20,
            }
        ],
        "raw_tda": {
            "rows": 4752,
            "events": 486,
            "same_rows_as_primary": True,
            "pr_auc_baseline": 0.2,
            "pr_auc_augmented": 0.202,
            "delta_pr_auc": 0.002,
            "relative_improvement": 0.01,
            "roc_auc_baseline": 0.7,
            "roc_auc_augmented": 0.702,
            "delta_roc_auc": 0.002,
            "eligible_folds": 23,
            "positive_folds": 12,
            "required_positive_folds": 16,
        },
        "walk_forward_variants": [
            {
                "name": "rolling_embargo20",
                "expanding": False,
                "embargo_days": 20,
                "folds": 38,
                "rows": 4752,
                "events": 486,
                "pr_auc_baseline": 0.2,
                "pr_auc_augmented": 0.201,
                "delta_pr_auc": 0.001,
                "relative_improvement": 0.005,
                "roc_auc_baseline": 0.7,
                "roc_auc_augmented": 0.701,
                "delta_roc_auc": 0.001,
                "eligible_folds": 23,
                "positive_folds": 11,
                "required_positive_folds": 16,
            }
        ],
        "omitted": [
            {"name": "window_50_150", "reason": "requires recomputing TDA features"},
            {"name": "H2_descriptors", "reason": "H2 deferred secondary_only"},
        ],
    }


def _fixture_verification() -> dict[str, object]:
    return {
        "manifest_check_ok": True,
        "snapshot_verified": True,
        "analysis_plan_version": "1.0.2",
        "input_hashes": {"market_features": "a" * 64},
        "alignment": {"dates": 6030, "masks_identical": True},
    }


def _fixture_episodes() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "episode_id": 1,
                "name": "Synthetic episode",
                "peak_date": "2020-03-01",
                "trough_date": "2020-03-20",
                "events": 3,
                "detected_B_T_top10": True,
                "first_alarm_B_T_top10": "2020-02-20",
                "lead_to_peak_B_T_top10": 6.0,
            }
        ]
    )


def test_write_phase3_outputs_and_manifest_report_contract(tmp_path: Path) -> None:
    """Given synthetic Phase 3 result payloads.
    When outputs, report and manifest are written under a temporary root.
    Then every fixed output file exists, manifest entries match actual hashes
    and counts, strict JSON contains no NaN, and the report covers decision,
    gates, controls, episodes, sensitivities, limitations and reproduction.
    """
    primary_predictions = pd.DataFrame(
        {
            "date": ["2020-01-02", "2020-01-03"],
            "fold": [0, 0],
            "y_true": [0.0, 1.0],
            "score_B": [0.1, 0.4],
            "score_BT": [0.2, 0.5],
        }
    )
    fold_metrics = pd.DataFrame(
        [{"fold": 0, "eligible": True, "n_test_valid": 2, "n_events": 1, "delta_pr_auc": 0.01}]
    )
    fold_deltas = fold_metrics[["fold", "eligible", "delta_pr_auc"]].copy()
    primary_metrics = _fixture_primary_metrics()
    controls = _fixture_controls()
    sensitivities = _fixture_sensitivities()
    diagnostics = _fixture_episodes()
    feature_timing = pd.DataFrame(
        [
            {
                "episode_id": 1,
                "feature": "h1_landscape_l2_norm_z",
                "argmax_date": "2020-02-15",
                "lead_to_peak_sessions": 10.0,
            }
        ]
    )
    thresholds = pd.DataFrame(
        [
            {
                "fold": 0,
                "logistic_B_top10": 0.8,
                "logistic_BT_top10": 0.8,
                "h1_landscape_l2_norm_z_p90": 1.5,
            }
        ]
    )
    output_paths = write_phase3_outputs(
        tmp_path,
        output_subdir="data/processed/phase3",
        primary_predictions=primary_predictions,
        fold_metrics=fold_metrics,
        fold_deltas=fold_deltas,
        primary_metrics=primary_metrics,
        controls=controls,
        episode_diagnostics=diagnostics,
        episode_feature_timing=feature_timing,
        episode_alarm_thresholds=thresholds,
        sensitivities=sensitivities,
    )
    assert set(output_paths) == set(PHASE3_OUTPUT_FILENAMES)
    for key, filename in PHASE3_OUTPUT_FILENAMES.items():
        assert output_paths[key].name == filename
        assert output_paths[key].is_file()

    verification = _fixture_verification()
    manifest = build_phase3_manifest(
        tmp_path,
        output_paths=output_paths,
        report_path=None,
        verification=verification,
        runtime={"total_seconds": 1.5},
        seeds={"bootstrap": 20261219},
        command="python scripts/run_phase3_evaluation.py",
        generated_at="2026-12-28T00:00:00+00:00",
        git_commit="abc123",
    )
    assert manifest["phase"] == 3
    assert manifest["git_commit"] == "unknown"
    assert manifest["command"] == "python scripts/run_phase3_evaluation.py"
    assert manifest["seeds"]["bootstrap"] == 20261219
    assert manifest["runtime"]["total_seconds"] == 1.5
    assert manifest["environment"]["python"]

    expected_rows = {
        "primary_predictions": len(primary_predictions),
        "fold_metrics": len(fold_metrics),
        "fold_deltas": len(fold_deltas),
        "episode_diagnostics": len(diagnostics),
        "episode_feature_timing": len(feature_timing),
        "episode_alarm_thresholds": len(thresholds),
    }
    for key, filename in PHASE3_OUTPUT_FILENAMES.items():
        entry = manifest["outputs"][key]
        assert entry["path"] == f"data/processed/phase3/{filename}"
        assert not Path(entry["path"]).is_absolute()
        path = tmp_path / entry["path"]
        assert path.name == filename
        assert path.is_file()
        assert entry["sha256"] == sha256(path)
        assert entry["size_bytes"] == path.stat().st_size
        if key in expected_rows:
            assert entry["rows"] == expected_rows[key], key
        else:
            assert entry["rows"] >= 1, key

    from tda_engine.io.phase3 import render_phase3_report

    report = render_phase3_report(
        manifest,
        primary_metrics=primary_metrics,
        controls=controls,
        sensitivities=sensitivities,
        episode_diagnostics=diagnostics,
        episode_summary={
            "episode_count": 1,
            "detected_counts": {"B_T_top10": 1},
            "missed_episodes": {},
        },
    )
    for token in (
        "H1",
        "REJECTED",
        "G1",
        "G2",
        "G3",
        "G4",
        "G5",
        "NOT_ESTABLISHED",
        "Shuffled",
        "permutation",
        "Surrogate",
        "Episode",
        "Sensitivit",
        "Limitations",
        "survivorship",
        "exogenous shocks",
        "normalization",
        "Reproduction",
        "python scripts/run_phase3_evaluation.py",
    ):
        assert token.lower() in report.lower(), token

    report_path = tmp_path / "reports" / "phase3_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    manifest_with_report = build_phase3_manifest(
        tmp_path,
        output_paths=output_paths,
        report_path=report_path,
        verification=verification,
        runtime={"total_seconds": 1.5},
        seeds={"bootstrap": 20261219},
        command="python scripts/run_phase3_evaluation.py",
        generated_at="2026-12-28T00:00:00+00:00",
        git_commit="abc123",
    )
    assert manifest_with_report["report"]["path"] == "reports/phase3_report.md"
    assert not Path(manifest_with_report["report"]["path"]).is_absolute()
    manifest_path = write_strict_json(
        tmp_path / "reports" / "phase3_run_manifest.json", manifest_with_report
    )
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest_with_report
    assert "NaN" not in manifest_path.read_text(encoding="utf-8")
    assert "Infinity" not in manifest_path.read_text(encoding="utf-8")


@pytest.mark.integration
def test_committed_phase3_artifacts_manifest_and_report_contract() -> None:
    """Given the local Phase 3 run manifest and outputs.
    When the artifact contract is verified.
    Then frozen inputs pass verification, hashes/sizes match the manifest,
    controls/sensitivities/episodes contain the pre-registered counts and the
    report states an explicit H1 decision with required sections; skips cleanly
    when the local frozen inputs or Phase 3 outputs are absent.
    """
    manifest_path = ROOT / "reports" / "phase3_run_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Phase 3 run manifest is not present locally")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["phase"] == 3
    assert manifest["verification"]["manifest_check_ok"] is True
    assert manifest["verification"]["snapshot_verified"] is True

    data_manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    local_inputs = [ROOT / entry["path"] for entry in data_manifest["files"].values()]
    local_inputs.extend(
        [
            ROOT / "data" / "processed" / "phase2" / "market_features.parquet",
            ROOT / "data" / "processed" / "phase2" / "earnings_features.parquet",
        ]
    )
    local_outputs = [ROOT / entry["path"] for entry in manifest["outputs"].values()]
    if not all(path.is_file() for path in (*local_inputs, *local_outputs)):
        pytest.skip("local frozen Phase 3 inputs or outputs are not present")

    for entry in manifest["outputs"].values():
        path = ROOT / entry["path"]
        assert path.is_file()
        assert sha256(path) == entry["sha256"]
        assert path.stat().st_size == entry["size_bytes"]

    report_path = ROOT / manifest["report"]["path"]
    assert report_path.is_file()
    assert sha256(report_path) == manifest["report"]["sha256"]
    assert report_path.stat().st_size == manifest["report"]["size_bytes"]
    verification = verify_frozen_phase3_inputs(ROOT)
    assert verification == manifest["verification"]

    metrics = json.loads(
        (ROOT / manifest["outputs"]["primary_metrics"]["path"]).read_text(encoding="utf-8")
    )
    counts = metrics["counts"]
    assert counts["fold_count"] == 38
    assert counts["locked_rows"] == 4772
    assert counts["valid_label_rows"] == 4752
    assert counts["events"] == 486
    gates = metrics["decision_gates"]
    assert set(gates) >= {"g1", "g2", "g3", "g4", "g5", "all_passed"}
    assert all(
        isinstance(gates[name], bool) for name in ("g1", "g2", "g3", "g4", "g5", "all_passed")
    )
    assessment = manifest["decision_status"]
    assert assessment["h1"] == "REJECTED"
    assert assessment["g5"] is False
    assert assessment["g5_status"] == "NOT_ESTABLISHED"
    assert assessment["all_passed"] is False
    assert metrics["decision"]["decision"] in {
        "INVALID_RUN",
        "REJECTED",
        "NOT_SUPPORTED_BELOW_PRACTICAL_SIGNIFICANCE",
        "SUPPORTED",
    }

    predictions = pd.read_csv(ROOT / manifest["outputs"]["primary_predictions"]["path"])
    assert len(predictions) == counts["valid_label_rows"]
    controls = json.loads(
        (ROOT / manifest["outputs"]["controls"]["path"]).read_text(encoding="utf-8")
    )
    assert len(controls["label_permutation"]["runs"]) == 20
    assert len(controls["surrogates"]["runs"]) == 12
    assert controls["shuffled_kfold"]["same_rows"] is True
    diagnostics = pd.read_csv(ROOT / manifest["outputs"]["episode_diagnostics"]["path"])
    assert len(diagnostics) == 12
    sensitivities = json.loads(
        (ROOT / manifest["outputs"]["sensitivities"]["path"]).read_text(encoding="utf-8")
    )
    assert len(sensitivities["label_variants"]) == 5
    assert len(sensitivities["walk_forward_variants"]) == 3
    assert sensitivities["raw_tda"]["rows"] == 4752
    assert len(sensitivities["omitted"]) >= 5

    report = report_path.read_text(encoding="utf-8").lower()
    for token in (
        "h1",
        "limitations",
        "survivorship",
        "exogenous",
        "normalization",
        "reproduction",
        "shuffled",
        "surrogate",
        "episode",
    ):
        assert token in report


def test_legacy_g5_true_is_not_established_by_report_or_manifest(tmp_path: Path) -> None:
    """Given a legacy metrics artifact with g5=true but no pre-registration.
    When a report and run manifest are built.
    Then the current G5 classification is false/NOT_ESTABLISHED, not PASS.
    """
    from tda_engine.io.phase3 import render_phase3_report

    metrics = {
        "decision": {"decision": "REJECTED", "reasons": []},
        "decision_gates": {"g5": True, "all_passed": False},
    }
    metrics_path = tmp_path / "primary_metrics.json"
    write_strict_json(metrics_path, metrics)
    manifest = build_phase3_manifest(
        tmp_path,
        output_paths={"primary_metrics": metrics_path},
        report_path=None,
        verification={"analysis_plan_version": "1.0.2"},
        runtime={},
        seeds={},
        command="test",
        generated_at="2026-12-28T00:00:00+00:00",
    )
    report = render_phase3_report(
        manifest,
        primary_metrics=metrics,
        controls={},
        sensitivities={},
        episode_diagnostics=pd.DataFrame(),
        episode_summary={},
    )

    assert manifest["decision_status"] == {
        "h1": "REJECTED",
        "g5": False,
        "g5_status": "NOT_ESTABLISHED",
        "all_passed": False,
    }
    assert "| G5 |" in report
    assert "NOT_ESTABLISHED (g5=false" in report
    assert (
        "| G5 | No leakage evidence under pre-registered operational criteria | PASS" not in report
    )
    assert "NOT_ESTABLISHED` and `g5=false`" in report


def test_phase3_manifest_records_execution_commit_and_source_hashes(tmp_path: Path) -> None:
    """Given a committed source file and generated outputs/report inside a
    temporary Git repository.
    When build_phase3_manifest is called with source provenance.
    Then execution provenance includes the HEAD and hashes of the Phase 3
    implementation sources, artifact paths stay relative and a dirty source
    modification is rejected.
    """
    git_dir = tmp_path / "repo"
    git_dir.mkdir()
    subprocess.run(["git", "init", "-q", str(git_dir)], check=True)
    subprocess.run(
        ["git", "-C", str(git_dir), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(["git", "-C", str(git_dir), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(git_dir), "config", "commit.gpgsign", "false"], check=True)
    (git_dir / ".gitignore").write_text("data/\nreports/\n", encoding="utf-8")
    source = git_dir / "phase3.py"
    source.write_text("print('phase3')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(git_dir), "add", ".gitignore", "phase3.py"], check=True)
    subprocess.run(["git", "-C", str(git_dir), "commit", "-q", "-m", "phase3 test"], check=True)
    assert get_git_status(git_dir) is False
    assert get_git_head(git_dir)

    output = git_dir / "data" / "processed" / "phase3" / "primary_metrics.json"
    output.parent.mkdir(parents=True)
    output.write_text('{"ok": true}\n', encoding="utf-8")
    report = git_dir / "reports" / "phase3_report.md"
    report.parent.mkdir(parents=True)
    report.write_text("# Phase 3 report\n", encoding="utf-8")

    manifest = build_phase3_manifest(
        git_dir,
        output_paths={"primary_metrics": output},
        report_path=report,
        verification={"analysis_plan_version": "1.0.2"},
        runtime={"total_seconds": 1.0},
        seeds={"bootstrap": 20261219},
        command="python scripts/run_phase3_evaluation.py",
        source_paths=["phase3.py"],
    )
    head = subprocess.run(
        ["git", "-C", str(git_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert manifest["git_commit"] == head
    assert manifest["git_dirty"] is False
    assert manifest["source_hashes"] == {"phase3.py": sha256(source)}
    assert manifest["outputs"]["primary_metrics"]["path"] == (
        "data/processed/phase3/primary_metrics.json"
    )
    assert not Path(manifest["outputs"]["primary_metrics"]["path"]).is_absolute()
    assert manifest["report"]["path"] == "reports/phase3_report.md"
    assert not Path(manifest["report"]["path"]).is_absolute()
    assert manifest["outputs"]["primary_metrics"]["sha256"] == sha256(output)
    assert manifest["report"]["sha256"] == sha256(report)

    source.write_text("print('dirty')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dirty"):
        build_phase3_manifest(
            git_dir,
            output_paths={"primary_metrics": output},
            report_path=None,
            verification={"analysis_plan_version": "1.0.2"},
            runtime={"total_seconds": 1.0},
            seeds={"bootstrap": 20261219},
            command="python scripts/run_phase3_evaluation.py",
            source_paths=("phase3.py",),
        )

    dirty_manifest = build_phase3_manifest(
        git_dir,
        output_paths={"primary_metrics": output},
        report_path=report,
        verification={"analysis_plan_version": "1.0.2"},
        runtime={"total_seconds": 1.0},
        seeds={"bootstrap": 20261219},
        command="python scripts/run_phase3_evaluation.py",
        source_paths=[],
    )
    assert get_git_status(git_dir) is True
    assert dirty_manifest["git_dirty"] is True
    assert dirty_manifest["source_hashes"] == {}


def test_phase3_run_outputs_and_report_do_not_invalidate_clean_source_provenance(
    tmp_path: Path,
) -> None:
    """Given a committed source file and untracked run output/report files written
    inside the repository after the commit.
    When build_phase3_manifest is called with the source paths.
    Then the clean tracked source at HEAD remains valid provenance, its commit
    and hashes are recorded, and a later source modification is still rejected.
    """
    git_dir = tmp_path / "repo"
    git_dir.mkdir()
    subprocess.run(["git", "init", "-q", str(git_dir)], check=True)
    subprocess.run(
        ["git", "-C", str(git_dir), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(["git", "-C", str(git_dir), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(git_dir), "config", "commit.gpgsign", "false"], check=True)
    source = git_dir / "phase3.py"
    source.write_text("print('phase3')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(git_dir), "add", "phase3.py"], check=True)
    subprocess.run(["git", "-C", str(git_dir), "commit", "-q", "-m", "phase3 test"], check=True)
    head = subprocess.run(
        ["git", "-C", str(git_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    output = git_dir / "data" / "processed" / "phase3" / "primary_metrics.json"
    output.parent.mkdir(parents=True)
    output.write_text(
        '{"decision": {"decision": "REJECTED"}, '
        '"decision_gates": {"g5": false, "all_passed": false}}\n',
        encoding="utf-8",
    )
    report = git_dir / "reports" / "phase3_report.md"
    report.parent.mkdir(parents=True)
    report.write_text("# Phase 3 report\n", encoding="utf-8")

    manifest = build_phase3_manifest(
        git_dir,
        output_paths={"primary_metrics": output},
        report_path=report,
        verification={"analysis_plan_version": "1.0.2"},
        runtime={"total_seconds": 1.0},
        seeds={"bootstrap": 20261219},
        command="python scripts/run_phase3_evaluation.py",
        source_paths=["phase3.py"],
    )
    assert manifest["git_commit"] == head
    assert manifest["source_hashes"] == {"phase3.py": sha256(source)}
    assert manifest["outputs"]["primary_metrics"]["path"] == (
        "data/processed/phase3/primary_metrics.json"
    )
    assert manifest["report"]["path"] == "reports/phase3_report.md"

    source.write_text("print('dirty')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dirty"):
        build_phase3_manifest(
            git_dir,
            output_paths={"primary_metrics": output},
            report_path=report,
            verification={"analysis_plan_version": "1.0.2"},
            runtime={"total_seconds": 1.0},
            seeds={"bootstrap": 20261219},
            command="python scripts/run_phase3_evaluation.py",
            source_paths=("phase3.py",),
        )


def test_phase3_manifest_and_writer_reject_external_artifact_destinations(
    tmp_path: Path,
) -> None:
    """Given output, report and writer destinations outside a project root.
    When build_phase3_manifest and write_phase3_outputs are called.
    Then external artifact destinations are rejected and no outside files are written.
    """
    project = tmp_path / "project"
    project.mkdir()

    outside_output = tmp_path / "outside_metrics.json"
    outside_output.write_text('{"ok": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="inside project root"):
        build_phase3_manifest(
            project,
            output_paths={"primary_metrics": outside_output},
            report_path=None,
            verification={"analysis_plan_version": "1.0.2"},
            runtime={},
            seeds={},
            command="test",
        )

    inside_output = project / "data" / "processed" / "phase3" / "primary_metrics.json"
    inside_output.parent.mkdir(parents=True)
    inside_output.write_text('{"ok": true}\n', encoding="utf-8")
    outside_report = tmp_path / "outside_report.md"
    outside_report.write_text("# outside\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inside project root"):
        build_phase3_manifest(
            project,
            output_paths={"primary_metrics": inside_output},
            report_path=outside_report,
            verification={"analysis_plan_version": "1.0.2"},
            runtime={},
            seeds={},
            command="test",
        )

    for destination in ("../outside", str(tmp_path / "outside")):
        with pytest.raises(ValueError, match="inside project root"):
            write_phase3_outputs(
                project,
                output_subdir=destination,
                primary_predictions=pd.DataFrame({"date": ["2020-01-02"]}),
                fold_metrics=pd.DataFrame({"fold": [0]}),
                fold_deltas=pd.DataFrame({"fold": [0]}),
                primary_metrics={},
                controls={},
                episode_diagnostics=pd.DataFrame(),
                episode_feature_timing=pd.DataFrame(),
                episode_alarm_thresholds=pd.DataFrame(),
                sensitivities={},
            )
    assert not (tmp_path / "outside").exists()


def test_get_git_status_ignoring_untracked_accepts_typed_and_textual_allowed_paths(
    tmp_path: Path,
) -> None:
    """Given a clean temporary Git repository with a committed source file and
    untracked Phase 3 run output/report files.
    When get_git_status_ignoring_untracked is called with the allowed outputs as
    a list[Path] and as textual paths.
    Then only those untracked outputs are ignored while another untracked file
    or a modified tracked source still reports the repository as dirty.
    """
    git_dir = tmp_path / "repo"
    git_dir.mkdir()
    subprocess.run(["git", "init", "-q", str(git_dir)], check=True)
    subprocess.run(
        ["git", "-C", str(git_dir), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(["git", "-C", str(git_dir), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(git_dir), "config", "commit.gpgsign", "false"], check=True)
    source = git_dir / "phase3.py"
    source.write_text("print('phase3')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(git_dir), "add", "phase3.py"], check=True)
    subprocess.run(["git", "-C", str(git_dir), "commit", "-q", "-m", "phase3 test"], check=True)

    run_dir = git_dir / "runs" / "confirmatory_run"
    output = run_dir / "data" / "processed" / "phase3" / "primary_metrics.json"
    output.parent.mkdir(parents=True)
    output.write_text('{"ok": true}\n', encoding="utf-8")
    report = run_dir / "reports" / "phase3_report.md"
    report.parent.mkdir(parents=True)
    report.write_text("# Phase 3 report\n", encoding="utf-8")

    allowed_paths: list[Path] = [output, report]
    assert get_git_status_ignoring_untracked(git_dir, allowed_paths) is False

    textual_paths: list[str] = [
        output.relative_to(git_dir).as_posix(),
        str(report.resolve()),
    ]
    assert get_git_status_ignoring_untracked(git_dir, textual_paths) is False

    other_untracked = git_dir / "scratch" / "notes.txt"
    other_untracked.parent.mkdir(parents=True)
    other_untracked.write_text("unrelated\n", encoding="utf-8")
    assert get_git_status_ignoring_untracked(git_dir, allowed_paths) is True
    assert get_git_status_ignoring_untracked(git_dir, textual_paths) is True

    other_untracked.unlink()
    other_untracked.parent.rmdir()
    assert get_git_status_ignoring_untracked(git_dir, allowed_paths) is False

    source.write_text("print('dirty')\n", encoding="utf-8")
    assert get_git_status_ignoring_untracked(git_dir, allowed_paths) is True
    assert get_git_status_ignoring_untracked(git_dir, textual_paths) is True
    assert get_git_status_ignoring_untracked(git_dir, [*allowed_paths, source]) is True
