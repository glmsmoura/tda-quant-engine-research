"""Feature: Phase 3 canonical reproduction output segregation and provenance paths.

Covers the default historical output destinations, an explicit run directory
that segregates artifacts/report/manifest from the first run, canonical command
recording in the manifest, and rejection of destinations outside the project
root without executing the evaluation.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_SUBDIR = "data/processed/phase3"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_runner_module() -> types.ModuleType:
    path = ROOT / "scripts" / "run_phase3_evaluation.py"
    spec = importlib.util.spec_from_file_location("phase3_runner_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _minimal_write_payloads() -> dict[str, object]:
    fold_metrics = pd.DataFrame(
        [
            {
                "fold": 0,
                "eligible": True,
                "n_test_valid": 2,
                "n_events": 1,
                "delta_pr_auc": -0.01,
                "delta_roc_auc": -0.01,
            }
        ]
    )
    return {
        "primary_predictions": pd.DataFrame(
            {
                "date": ["2020-01-02", "2020-01-03"],
                "fold": [0, 0],
                "y_true": [0.0, 1.0],
                "score_B": [0.1, 0.4],
                "score_BT": [0.2, 0.5],
            }
        ),
        "fold_metrics": fold_metrics,
        "fold_deltas": fold_metrics[["fold", "eligible", "delta_pr_auc", "delta_roc_auc"]],
        "primary_metrics": {
            "decision": {"decision": "REJECTED", "reasons": ["synthetic"]},
            "decision_gates": {"g5": False, "all_passed": False},
        },
        "controls": {"synthetic": True},
        "episode_diagnostics": pd.DataFrame([{"episode_id": 1}]),
        "episode_feature_timing": pd.DataFrame(
            [{"episode_id": 1, "feature": "h1_landscape_l2_norm_z"}]
        ),
        "episode_alarm_thresholds": pd.DataFrame([{"fold": 0}]),
        "sensitivities": {"scope": "synthetic"},
    }


def _patch_runner_main_for_paths(
    monkeypatch: pytest.MonkeyPatch,
    runner: types.ModuleType,
    project_root: Path,
) -> None:
    """Replace every evaluation stage with deterministic fakes.

    The patch keeps all file-writing/manifest wiring real while avoiding any
    evaluation, data access or network operation.
    """
    index = pd.DatetimeIndex(["2020-01-02", "2020-01-03"], name="date")
    pred_b = pd.DataFrame(
        {"fold": [0, 0], "y_true": [0.0, 1.0], "score": [0.1, 0.4]},
        index=index,
    )
    pred_bt = pd.DataFrame(
        {"fold": [0, 0], "y_true": [0.0, 1.0], "score": [0.2, 0.5]},
        index=index,
    )
    fold_table = pd.DataFrame(
        [
            {
                "fold": 0,
                "eligible": True,
                "n_test_valid": 2,
                "n_events": 1,
                "delta_pr_auc": -0.01,
                "delta_roc_auc": -0.01,
            }
        ]
    )
    bootstrap = types.SimpleNamespace(
        point_estimate=-0.01,
        ci_low=-0.02,
        ci_high=-0.001,
        n_valid=5000,
        n_replicates=5000,
    )
    summary = {
        "pr_auc_baseline": 0.2,
        "pr_auc_augmented": 0.19,
        "delta_pr_auc": -0.01,
        "relative_improvement": -0.05,
        "bootstrap_pr_ci_low": -0.02,
        "bootstrap_pr_ci_high": -0.001,
        "bootstrap_pr_n_valid": 5000,
        "bootstrap_pr_n_replicates": 5000,
        "delta_roc_auc": -0.01,
        "bootstrap_roc_ci_low": -0.02,
        "bootstrap_roc_ci_high": -0.001,
        "prediction_dates_locked_valid": True,
        "rows": 2,
    }
    primary = types.SimpleNamespace(
        comparison=types.SimpleNamespace(
            baseline=types.SimpleNamespace(predictions=pred_b),
            augmented=types.SimpleNamespace(predictions=pred_bt),
        ),
        fold_table=fold_table,
        metrics_baseline={"average_precision": 0.2, "roc_auc": 0.5},
        metrics_augmented={"average_precision": 0.19, "roc_auc": 0.49},
        summary=summary,
        fold_signs={
            "eligible_folds": 1,
            "positive_folds": 0,
            "negative_folds": 1,
            "tied_or_missing_folds": 0,
            "required_positive_folds": 1,
        },
        bootstrap_pr=bootstrap,
        bootstrap_roc=bootstrap,
    )
    features = pd.DataFrame({"is_locked_test_row": [True, True]}, index=index)
    labels = pd.Series([0.0, 1.0], index=index)
    labels_frame = pd.DataFrame({"index_level": [100.0, 101.0]}, index=index)
    inputs = types.SimpleNamespace(
        features=features,
        labels=labels,
        fold_params=pd.DataFrame([{"fold": 0}]),
        episodes=pd.DataFrame([{"episode_id": 1}]),
        gspc_prices=pd.Series([100.0, 101.0], index=index),
        labels_frame=labels_frame,
    )
    verification = {
        "manifest_check_ok": True,
        "snapshot_verified": True,
        "analysis_plan_version": "1.0.2",
        "input_hashes": {"market_features": "a" * 64},
        "alignment": {"dates": 2, "masks_identical": True},
    }
    design = {
        "dates": 2,
        "fold_count": 1,
        "locked_rows": 2,
        "pre_test_rows": 0,
        "valid_label_rows": 2,
        "missing_label_rows": 0,
        "events": 1,
        "event_rate": 0.5,
        "zero_event_folds": [],
        "eligible_folds": [0],
        "events_by_fold": [1],
    }
    diagnostics = pd.DataFrame(
        [
            {
                "episode_id": 1,
                **{f"detected_{rule}": True for rule in runner.EPISODE_RULES},
            }
        ]
    )
    episode_result = types.SimpleNamespace(
        diagnostics=diagnostics,
        feature_timing=pd.DataFrame([{"episode_id": 1, "feature": "h1_landscape_l2_norm_z"}]),
        missed_by_rule={},
    )
    splitter = types.SimpleNamespace(
        train_years=5,
        test_months=6,
        embargo_days=20,
        horizon_days=20,
        expanding=True,
        min_train_days=252,
        split=lambda dates: [],
    )

    monkeypatch.setattr(runner, "ROOT", project_root)
    monkeypatch.setattr(runner, "PHASE3_SOURCE_PATHS", ())
    monkeypatch.setattr(runner, "verify_frozen_phase3_inputs", lambda root: verification)
    monkeypatch.setattr(runner, "get_git_status", lambda root: False)
    monkeypatch.setattr(runner, "load_phase3_inputs", lambda root: inputs)
    monkeypatch.setattr(runner, "validate_design", lambda *args, **kwargs: design)
    monkeypatch.setattr(runner, "frozen_splitter", lambda: splitter)
    monkeypatch.setattr(runner, "log_returns", lambda prices: pd.Series(0.0, index=index))
    monkeypatch.setattr(runner, "evaluate_primary", lambda *args, **kwargs: primary)
    monkeypatch.setattr(
        runner,
        "_persistence_comparison",
        lambda *args, **kwargs: {"delta_pr_auc": -0.01},
    )
    monkeypatch.setattr(
        runner,
        "evaluate_shuffled_control",
        lambda *args, **kwargs: {"pass": True, "same_rows": True},
    )
    monkeypatch.setattr(
        runner,
        "evaluate_permuted_walk_forward",
        lambda *args, **kwargs: {"pass": True},
    )
    monkeypatch.setattr(
        runner,
        "summarize_permutation_control",
        lambda runs: {
            "n_runs": len(runs),
            "mean_delta_pr_auc": 0.0,
            "mean_abs_delta_pr_auc": 0.0,
            "mean_pr_auc_baseline": 0.1,
            "mean_pr_auc_augmented": 0.1,
            "mean_roc_auc_baseline": 0.5,
            "mean_roc_auc_augmented": 0.5,
            "max_abs_delta_pr_auc": 0.0,
            "pass": True,
        },
    )
    monkeypatch.setattr(runner, "_evaluate_surrogates", lambda **kwargs: [])
    monkeypatch.setattr(
        runner,
        "summarize_surrogate_control",
        lambda runs: {
            "n_runs": len(runs),
            "per_method": {},
            "global_mean_delta_pr_auc": 0.0,
            "max_method_mean_delta_pr_auc": 0.0,
            "pass": True,
        },
    )
    monkeypatch.setattr(
        runner,
        "_run_causality_suite",
        lambda root: {
            "passed": True,
            "returncode": 0,
            "command": "pytest causal",
            "seconds": 0.0,
            "tail": [],
        },
    )
    monkeypatch.setattr(
        runner,
        "_real_tda_parity",
        lambda *args, **kwargs: {"passed": True, "max_abs_diff": 0.0},
    )
    monkeypatch.setattr(
        runner,
        "compute_decision_gates",
        lambda **kwargs: {
            "g1": False,
            "g2": False,
            "g3": False,
            "g4": False,
            "g5": False,
            "g5_status": "NOT_ESTABLISHED",
            "g5_operational_thresholds": None,
            "all_passed": False,
            "relative_improvement": -0.05,
            "required_positive_folds": 1,
            "bootstrap_n_valid": 5000,
        },
    )
    monkeypatch.setattr(
        runner,
        "classify_decision",
        lambda *args, **kwargs: {
            "decision": "REJECTED",
            "reasons": ["95% bootstrap CI lower bound <= 0"],
        },
    )
    monkeypatch.setattr(
        runner,
        "compute_fold_alarm_thresholds",
        lambda *args, **kwargs: pd.DataFrame([{"fold": 0, "logistic_B_top10": 0.8}]),
    )
    monkeypatch.setattr(
        runner,
        "run_episode_diagnostics",
        lambda *args, **kwargs: episode_result,
    )
    monkeypatch.setattr(runner, "_label_variant_sensitivity", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        runner,
        "_single_comparison_sensitivity",
        lambda *args, **kwargs: {
            "rows": 2,
            "events": 1,
            "same_rows_as_primary": True,
            "pr_auc_baseline": 0.2,
            "pr_auc_augmented": 0.19,
            "delta_pr_auc": -0.01,
            "relative_improvement": -0.05,
            "roc_auc_baseline": 0.5,
            "roc_auc_augmented": 0.49,
            "delta_roc_auc": -0.01,
            "eligible_folds": 1,
            "positive_folds": 0,
            "required_positive_folds": 1,
            "prediction_index": pred_bt.index,
        },
    )
    monkeypatch.setattr(
        runner,
        "_walk_forward_variant",
        lambda *args, **kwargs: {
            "name": kwargs["name"],
            "expanding": kwargs["expanding"],
            "embargo_days": kwargs["embargo_days"],
            "folds": 1,
            "rows": 2,
            "events": 1,
            "pr_auc_baseline": 0.2,
            "pr_auc_augmented": 0.19,
            "delta_pr_auc": -0.01,
            "relative_improvement": -0.05,
            "roc_auc_baseline": 0.5,
            "roc_auc_augmented": 0.49,
            "delta_roc_auc": -0.01,
            "eligible_folds": 1,
            "positive_folds": 0,
            "required_positive_folds": 1,
        },
    )
    monkeypatch.setattr(
        runner,
        "render_phase3_report",
        lambda *args, **kwargs: "# Synthetic Phase 3 report\n\nH1 REJECTED; G5 NOT_ESTABLISHED.\n",
    )


def _historical_files(root: Path) -> dict[Path, bytes]:
    paths = [root / "reports" / "phase3_report.md", root / "reports" / "phase3_run_manifest.json"]
    paths.extend(sorted((root / DEFAULT_OUTPUT_SUBDIR).glob("*")))
    return {path: path.read_bytes() for path in paths if path.is_file()}


def test_resolve_phase3_run_paths_preserves_defaults_and_segregates_explicit_run(
    tmp_path: Path,
) -> None:
    """Given a project root with default and explicit run-directory layouts.
    When resolve_phase3_run_paths resolves both modes.
    Then the default keeps the historical artifact/report/manifest destinations,
    while the explicit directory routes every output under its own run root with
    no path overlap against the first run.
    """
    from tda_engine.io.phase3 import Phase3RunPaths, resolve_phase3_run_paths

    default = resolve_phase3_run_paths(tmp_path)
    assert isinstance(default, Phase3RunPaths)
    assert default.output_subdir == "data/processed/phase3"
    assert default.artifact_dir.resolve() == (tmp_path / "data/processed/phase3").resolve()
    assert default.report_path.resolve() == (tmp_path / "reports/phase3_report.md").resolve()
    assert (
        default.manifest_path.resolve() == (tmp_path / "reports/phase3_run_manifest.json").resolve()
    )

    explicit = resolve_phase3_run_paths(tmp_path, "runs/confirmatory_run")
    assert explicit.output_subdir == "runs/confirmatory_run/data/processed/phase3"
    assert (
        explicit.artifact_dir.resolve()
        == (tmp_path / "runs/confirmatory_run/data/processed/phase3").resolve()
    )
    assert (
        explicit.report_path.resolve()
        == (tmp_path / "runs/confirmatory_run/reports/phase3_report.md").resolve()
    )
    assert (
        explicit.manifest_path.resolve()
        == (tmp_path / "runs/confirmatory_run/reports/phase3_run_manifest.json").resolve()
    )

    default_paths = {
        default.artifact_dir.resolve(),
        default.report_path.resolve(),
        default.manifest_path.resolve(),
    }
    explicit_paths = {
        explicit.artifact_dir.resolve(),
        explicit.report_path.resolve(),
        explicit.manifest_path.resolve(),
    }
    assert default_paths.isdisjoint(explicit_paths)
    for path in explicit_paths:
        assert path.is_relative_to(tmp_path.resolve())


def test_resolve_phase3_run_paths_rejects_escape_and_historical_root_collision(
    tmp_path: Path,
) -> None:
    """Given explicit run directories that are outside the root or collapse to it.
    When resolve_phase3_run_paths resolves them.
    Then it raises ValueError instead of allowing writes outside the project or
    an explicit-mode collision with the historical first-run destinations.
    """
    from tda_engine.io.phase3 import resolve_phase3_run_paths

    project_root = tmp_path / "project"
    project_root.mkdir()
    for bad in (
        "../escape",
        "runs/../../escape",
        str(tmp_path / "outside"),
        ".",
        "",
    ):
        with pytest.raises(ValueError):
            resolve_phase3_run_paths(project_root, bad)


def test_write_phase3_outputs_rejects_destination_outside_root(tmp_path: Path) -> None:
    """Given a Phase 3 writer rooted at a project directory and minimal payloads.
    When output_subdir escapes the project root.
    Then writing is rejected before creating any file outside the root, while a
    segregated subdirectory inside the root writes only to that subdirectory.
    """
    from tda_engine.io.phase3 import PHASE3_OUTPUT_FILENAMES, write_phase3_outputs

    project_root = tmp_path / "project"
    project_root.mkdir()
    outside = tmp_path / "outside"
    payloads = _minimal_write_payloads()

    with pytest.raises(ValueError):
        write_phase3_outputs(
            project_root,
            output_subdir="../outside",
            **payloads,  # type: ignore[arg-type]
        )
    assert not outside.exists()

    historical_dir = project_root / "data" / "processed" / "phase3"
    historical_dir.mkdir(parents=True)
    historical_sentinel = historical_dir / "primary_predictions.csv"
    historical_sentinel.write_text("historical first_run sentinel\n", encoding="utf-8")

    paths = write_phase3_outputs(
        project_root,
        output_subdir="runs/confirmatory_run/data/processed/phase3",
        **payloads,  # type: ignore[arg-type]
    )
    assert set(paths) == set(PHASE3_OUTPUT_FILENAMES)
    for path in paths.values():
        assert path.is_relative_to(project_root.resolve())
        assert (
            path.parent == (project_root / "runs/confirmatory_run/data/processed/phase3").resolve()
        )
        assert path.is_file()
    assert historical_sentinel.read_text(encoding="utf-8") == "historical first_run sentinel\n"
    assert [path.name for path in historical_dir.iterdir()] == ["primary_predictions.csv"]


def test_build_phase3_manifest_rejects_outputs_or_report_outside_root(tmp_path: Path) -> None:
    """Given Phase 3 output and report files located outside the project root.
    When build_phase3_manifest is asked to record them.
    Then it rejects the external destinations instead of recording absolute paths.
    """
    from tda_engine.io.phase3 import build_phase3_manifest

    project_root = tmp_path / "project"
    project_root.mkdir()
    inside = project_root / "primary_metrics.json"
    inside.write_text(
        json.dumps(
            {
                "decision": {"decision": "REJECTED", "reasons": []},
                "decision_gates": {"g5": False, "all_passed": False},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    outside = tmp_path / "outside_metrics.json"
    outside.write_text(inside.read_text(encoding="utf-8"), encoding="utf-8")
    outside_report = tmp_path / "outside_report.md"
    outside_report.write_text("# external\n", encoding="utf-8")

    common = {
        "verification": {"analysis_plan_version": "1.0.2"},
        "runtime": {"total_seconds": 1.0},
        "seeds": {"bootstrap": 20261219},
        "command": "python scripts/run_phase3_evaluation.py --output-dir runs/confirmatory_run",
        "generated_at": "2026-12-28T00:00:00+00:00",
    }
    with pytest.raises(ValueError):
        build_phase3_manifest(
            project_root,
            output_paths={"primary_metrics": outside},
            report_path=None,
            **common,
        )
    with pytest.raises(ValueError):
        build_phase3_manifest(
            project_root,
            output_paths={"primary_metrics": inside},
            report_path=outside_report,
            **common,
        )


def test_phase3_main_default_mode_preserves_historical_destinations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given a patched Phase 3 runner with no directory option.
    When main runs in default mode.
    Then artifacts, report and manifest are written to the historical paths,
    the manifest command has no segregated option, and H1/G5 historical
    classification remains REJECTED/false/NOT_ESTABLISHED.
    """
    from tda_engine.io.phase3 import PHASE3_OUTPUT_FILENAMES

    runner = _load_runner_module()
    _patch_runner_main_for_paths(monkeypatch, runner, tmp_path)

    assert runner.main([]) == 0

    for filename in PHASE3_OUTPUT_FILENAMES.values():
        assert (tmp_path / "data/processed/phase3" / filename).is_file()
    assert (tmp_path / "reports/phase3_report.md").is_file()
    manifest_path = tmp_path / "reports/phase3_run_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["command"] == "python scripts/run_phase3_evaluation.py"
    assert manifest["decision_status"] == {
        "h1": "REJECTED",
        "g5": False,
        "g5_status": "NOT_ESTABLISHED",
        "all_passed": False,
    }
    assert manifest["report"]["path"] == "reports/phase3_report.md"
    for entry in manifest["outputs"].values():
        assert entry["path"].startswith("data/processed/phase3/")


def test_phase3_main_explicit_run_dir_segregates_outputs_and_records_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given a first-run output tree already written and a fresh explicit run directory.
    When main runs with --output-dir runs/confirmatory_run.
    Then artifacts, report and manifest move to the segregated directory, all
    historical first_run bytes remain unchanged, and the manifest command
    identifies the canonical option and destination.
    """
    from tda_engine.io.phase3 import PHASE3_OUTPUT_FILENAMES

    runner = _load_runner_module()
    _patch_runner_main_for_paths(monkeypatch, runner, tmp_path)

    assert runner.main([]) == 0
    historical_before = _historical_files(tmp_path)
    assert historical_before

    assert runner.main(["--output-dir", "runs/confirmatory_run"]) == 0

    run_root = tmp_path / "runs" / "confirmatory_run"
    for filename in PHASE3_OUTPUT_FILENAMES.values():
        assert (run_root / "data/processed/phase3" / filename).is_file()
    report_path = run_root / "reports" / "phase3_report.md"
    manifest_path = run_root / "reports" / "phase3_run_manifest.json"
    assert report_path.is_file()
    assert manifest_path.is_file()

    assert _historical_files(tmp_path) == historical_before

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["command"] == (
        "python scripts/run_phase3_evaluation.py --output-dir runs/confirmatory_run"
    )
    assert manifest["report"] == {
        "path": "runs/confirmatory_run/reports/phase3_report.md",
        "rows": 3,
        "columns": None,
        "size_bytes": report_path.stat().st_size,
        "sha256": _sha256(report_path),
    }
    assert manifest["decision_status"] == {
        "h1": "REJECTED",
        "g5": False,
        "g5_status": "NOT_ESTABLISHED",
        "all_passed": False,
    }
    for key, filename in PHASE3_OUTPUT_FILENAMES.items():
        entry = manifest["outputs"][key]
        artifact_path = run_root / "data/processed/phase3" / filename
        assert entry["path"] == f"runs/confirmatory_run/data/processed/phase3/{filename}"
        assert entry["sha256"] == _sha256(artifact_path)
        assert entry["size_bytes"] == artifact_path.stat().st_size


def test_phase3_main_rejects_run_dir_outside_root_before_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given a Phase 3 runner and run directories outside the project root or
    equal to the historical root.
    When main parses and validates the option before loading evaluation inputs.
    Then it raises ValueError and never starts loading inputs or writes outside
    the project root.
    """
    runner = _load_runner_module()
    project_root = tmp_path / "project"
    project_root.mkdir()

    monkeypatch.setattr(runner, "ROOT", project_root)
    monkeypatch.setattr(
        runner,
        "verify_frozen_phase3_inputs",
        lambda root: {"analysis_plan_version": "1.0.2"},
    )
    monkeypatch.setattr(runner, "get_git_status", lambda root: False)

    def fail_load(root: object) -> object:
        raise AssertionError("evaluation inputs must not load for an invalid destination")

    monkeypatch.setattr(runner, "load_phase3_inputs", fail_load)

    outside = tmp_path / "outside"
    for bad in ("../escape", str(outside), "."):
        with pytest.raises(ValueError):
            runner.main(["--output-dir", bad])
    assert not outside.exists()
