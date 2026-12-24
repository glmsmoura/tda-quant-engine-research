"""Feature: Phase 1.7 calibration lab scenarios, runner and artifact contract.

Covers deterministic scenario simulation dispatch to the existing synthetic
generators, causal baseline plus primary TDA feature assembly, reduced quick
smoke execution, strict JSON report schema, runner exit-code behavior with an
injectable lab function, and the committed reports/phase1_lab.json thresholds
and seed counts.
"""

from __future__ import annotations

# ruff: noqa: I001 - keep tda_engine import grouping stable across the red/implementation commits.

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from tda_engine.config import PROTOCOL_VERSION
from tda_engine.evaluation import lab as lab_module
from tda_engine.evaluation.lab import (
    SCENARIO_NAMES,
    build_lab_features,
    build_scenario_simulation,
    run_lab,
)
from tda_engine.features.baseline import BASELINE_FEATURE_COLUMNS
from tda_engine.synthetic.market import MarketSimulation, volatility_planted_market

ROOT = Path(__file__).resolve().parents[2]
MASTER_SEED = 20261224
PRIMARY_TDA_COLUMNS = (
    "h1_landscape_l2_norm_z",
    "h1_wasserstein2_prev_z",
)
LAB_COLUMNS = (*BASELINE_FEATURE_COLUMNS, *PRIMARY_TDA_COLUMNS, "label")
FEATURE_COLUMNS = (*BASELINE_FEATURE_COLUMNS, *PRIMARY_TDA_COLUMNS)
FULL_SERIES_LENGTH = 180
TRUNCATION_AT = 170
TRUNCATION_ATOL = 1e-12

THRESHOLDS = {
    "nominal_alpha": 0.05,
    "max_false_positive_rate": 0.10,
    "min_power": 0.80,
    "min_delta_pr_auc": 0.01,
}
SCENARIO_METRIC_KEYS = {
    "N0": ("mean_delta_pr_auc", "mean_delta_roc_auc", "false_positive_rate"),
    "N1": ("mean_delta_pr_auc", "mean_delta_roc_auc", "false_positive_rate"),
    "P1": (
        "mean_delta_pr_auc",
        "mean_delta_roc_auc",
        "false_positive_rate",
        "power",
        "mean_lead_time",
    ),
    "P2": (
        "mean_delta_pr_auc",
        "mean_delta_roc_auc",
        "false_positive_rate",
        "mean_baseline_pr_auc",
    ),
}
SURROGATE_METHODS = {"phase_randomized", "iaaft", "moving_block_bootstrap"}
FULL_SEED_MINIMUMS = {"N0": 100, "N1": 100, "P1": 50, "P2": 50}
SHUFFLED_LEAKY_MIN_ROC_AUC = 0.90
PURGED_MAX_ROC_AUC = 0.65
SHUFFLED_SEPARATION_MARGIN = 0.25


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def _strict_json_loads(text: str) -> object:
    return json.loads(text, parse_constant=_reject_constant)


def _assert_report_schema(report: dict[str, object], *, full: bool) -> None:
    assert report["protocol_version"] == PROTOCOL_VERSION
    assert report["master_seed"] == MASTER_SEED
    assert isinstance(report["config"], dict)
    thresholds = report["thresholds"]
    assert isinstance(thresholds, dict)
    for key, expected in THRESHOLDS.items():
        assert float(thresholds[key]) == pytest.approx(expected, abs=0.0)

    scenarios = report["scenarios"]
    assert isinstance(scenarios, dict)
    assert set(scenarios) == set(SCENARIO_NAMES)
    for name in SCENARIO_NAMES:
        scenario = scenarios[name]
        assert isinstance(scenario, dict)
        assert isinstance(scenario["n_seeds"], int)
        assert scenario["n_seeds"] >= 1
        metrics = scenario["metrics"]
        assert isinstance(metrics, dict)
        for metric_name in SCENARIO_METRIC_KEYS[name]:
            assert metric_name in metrics
            value = metrics[metric_name]
            assert value is None or isinstance(value, (int, float))
        assert isinstance(scenario["pass"], bool)
        assert isinstance(scenario["failures"], list)

    controls = report["controls"]
    assert isinstance(controls, dict)
    for control_name in ("shuffled_kfold", "label_permutation", "surrogates"):
        assert control_name in controls
        assert isinstance(controls[control_name], dict)
        assert isinstance(controls[control_name]["passed"], bool)
    assert set(controls["surrogates"]["methods"]).issuperset(SURROGATE_METHODS)
    assert isinstance(report["all_passed"], bool)
    assert float(report["runtime_seconds"]) > 0.0
    json.dumps(report, allow_nan=False)

    if not full:
        return

    assert set(scenarios["N0"]) >= {"n_seeds", "metrics", "pass", "failures"}
    for name, minimum in FULL_SEED_MINIMUMS.items():
        assert scenarios[name]["n_seeds"] >= minimum
        assert scenarios[name]["pass"] is True
        assert scenarios[name]["failures"] == []
        for metric_name in SCENARIO_METRIC_KEYS[name]:
            value = scenarios[name]["metrics"][metric_name]
            assert isinstance(value, (int, float)) and np.isfinite(value)

    assert (
        scenarios["N0"]["metrics"]["false_positive_rate"] <= THRESHOLDS["max_false_positive_rate"]
    )
    assert (
        scenarios["N1"]["metrics"]["false_positive_rate"] <= THRESHOLDS["max_false_positive_rate"]
    )
    assert scenarios["P1"]["metrics"]["power"] >= THRESHOLDS["min_power"]
    assert scenarios["P1"]["metrics"]["mean_lead_time"] > 0.0
    assert scenarios["P2"]["metrics"]["mean_baseline_pr_auc"] > 0.0

    shuffled = controls["shuffled_kfold"]
    assert shuffled["passed"] is True
    assert float(shuffled["leaky_roc_auc"]) >= SHUFFLED_LEAKY_MIN_ROC_AUC
    assert float(shuffled["purged_roc_auc"]) <= PURGED_MAX_ROC_AUC
    assert (
        float(shuffled["leaky_roc_auc"]) - float(shuffled["purged_roc_auc"])
        >= SHUFFLED_SEPARATION_MARGIN
    )
    permutation = controls["label_permutation"]
    assert permutation["passed"] is True
    assert 0.0 <= float(permutation["mean_pr_auc"]) <= 1.0
    assert 0.0 <= float(permutation["mean_roc_auc"]) <= 1.0
    assert controls["surrogates"]["passed"] is True
    assert report["all_passed"] is True


def _load_runner_module() -> ModuleType:
    path = ROOT / "scripts" / "run_phase1_lab.py"
    spec = importlib.util.spec_from_file_location("phase1_lab_runner_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _invoke_main(runner: ModuleType, argv: list[str]) -> int:
    try:
        result = runner.main(argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 1
    if result is None:
        return 0
    return int(result)


def _fake_report(all_passed: bool) -> dict[str, object]:
    scenarios: dict[str, object] = {}
    for name in SCENARIO_NAMES:
        scenarios[name] = {
            "n_seeds": 1,
            "metrics": {key: 0.0 for key in SCENARIO_METRIC_KEYS[name]},
            "pass": all_passed,
            "failures": [] if all_passed else ["synthetic failure"],
        }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "master_seed": MASTER_SEED,
        "config": {"quick": True},
        "thresholds": dict(THRESHOLDS),
        "scenarios": scenarios,
        "controls": {
            "shuffled_kfold": {
                "passed": all_passed,
                "leaky_roc_auc": 1.0,
                "purged_roc_auc": 0.5,
            },
            "label_permutation": {
                "passed": all_passed,
                "mean_pr_auc": 0.0,
                "mean_roc_auc": 0.5,
            },
            "surrogates": {
                "passed": all_passed,
                "methods": sorted(SURROGATE_METHODS),
            },
        },
        "all_passed": all_passed,
        "runtime_seconds": 0.1,
    }


@pytest.mark.parametrize("scenario", SCENARIO_NAMES)
def test_build_scenario_simulation_is_deterministic_and_matches_generator_semantics(
    scenario: str,
) -> None:
    """Given each named lab scenario and a fixed seed.
    When build_scenario_simulation is called twice in quick mode and once in full
    mode.
    Then quick runs are identical and shorter than full runs, and the simulation
    exposes the regime and crash-mask structure of the mapped synthetic generator.
    """
    quick_one = build_scenario_simulation(scenario, seed=7, quick=True)
    quick_two = build_scenario_simulation(scenario, seed=7, quick=True)
    full = build_scenario_simulation(scenario, seed=7, quick=False)

    assert isinstance(quick_one, MarketSimulation)
    pd.testing.assert_series_equal(quick_one.returns, quick_two.returns)
    pd.testing.assert_series_equal(quick_one.labels, quick_two.labels)
    assert len(quick_one.returns) < len(full.returns)

    if scenario in {"N0", "N1"}:
        assert quick_one.regime is None
        assert quick_one.crash_mask is None
        assert full.regime is None
        assert full.crash_mask is None
    elif scenario == "P1":
        assert quick_one.regime is not None
        assert quick_one.crash_mask is not None
        assert bool(full.crash_mask.any())
        assert bool((full.regime == 1).any())
    else:
        assert scenario == "P2"
        assert quick_one.crash_mask is None
        assert quick_one.regime is not None
        assert full.regime is not None
        assert bool((full.regime == 1).any())


def test_build_scenario_simulation_rejects_unknown_scenario() -> None:
    """Given an unsupported scenario name.
    When build_scenario_simulation is called.
    Then ValueError is raised with a clear scenario message.
    """
    with pytest.raises(ValueError, match="scenario"):
        build_scenario_simulation("N9", seed=0, quick=True)


def test_build_lab_features_is_causal_aligned_deterministic_and_non_mutating() -> None:
    """Given a deterministic synthetic MarketSimulation and its truncated prefix.
    When build_lab_features assembles baseline and primary TDA z score columns
    plus the forward-drawdown label.
    Then the exact frozen column order and index are preserved, inputs are not
    mutated, warm-up rows are NaN with finite validated rows later, and prefix
    feature rows are identical to the corresponding full-series rows.
    """
    simulation = volatility_planted_market(n=FULL_SERIES_LENGTH, seed=20261224)
    returns_before = simulation.returns.copy()
    labels_before = simulation.labels.copy()

    frame = build_lab_features(simulation)
    assert list(frame.columns) == list(LAB_COLUMNS)
    assert frame.index.equals(simulation.returns.index)
    pd.testing.assert_series_equal(frame["label"], simulation.labels)
    assert bool(frame.iloc[0][list(FEATURE_COLUMNS)].isna().any())
    assert bool(frame.iloc[-1][list(FEATURE_COLUMNS)].notna().all())
    assert simulation.returns.equals(returns_before)
    assert simulation.labels.equals(labels_before)

    cutoff = TRUNCATION_AT
    prefix = MarketSimulation(
        prices=simulation.prices.iloc[:cutoff],
        returns=simulation.returns.iloc[:cutoff],
        labels=simulation.labels.iloc[:cutoff],
        regime=None if simulation.regime is None else simulation.regime.iloc[:cutoff],
        crash_mask=(None if simulation.crash_mask is None else simulation.crash_mask.iloc[:cutoff]),
    )
    prefix_frame = build_lab_features(prefix)
    overlap = frame.iloc[:cutoff][list(FEATURE_COLUMNS)]
    assert bool(overlap.notna().all(axis=1).any())
    pd.testing.assert_frame_equal(
        overlap,
        prefix_frame[list(FEATURE_COLUMNS)],
        check_exact=False,
        rtol=0.0,
        atol=TRUNCATION_ATOL,
    )


def test_run_lab_quick_returns_strict_json_serializable_report_schema() -> None:
    """Given the reduced quick calibration mode.
    When run_lab executes with the default master seed.
    Then it returns a strict JSON-serializable report with the frozen protocol,
    master seed, threshold, scenario, control, pass/failure and runtime keys,
    using at least one seed per scenario without running the full seed budget.
    """
    report = run_lab(quick=True)
    _assert_report_schema(report, full=False)
    for name in SCENARIO_NAMES:
        assert report["scenarios"][name]["n_seeds"] >= 1
    assert report["scenarios"]["N0"]["n_seeds"] < FULL_SEED_MINIMUMS["N0"]


@pytest.mark.parametrize("all_passed", [True, False])
def test_runner_writes_report_and_exit_code_tracks_all_passed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    all_passed: bool,
) -> None:
    """Given the Phase 1.7 runner script and a monkeypatched lab.run_lab returning
    a report with all_passed true or false.
    When script main is invoked with --quick and an output path.
    Then it passes quick mode to run_lab, writes the exact report as strict JSON
    to the requested path, and returns zero only when all_passed is true.
    """
    report = _fake_report(all_passed)
    seen: dict[str, object] = {}

    def fake_run_lab(*args: object, **kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return report

    monkeypatch.setattr(lab_module, "run_lab", fake_run_lab)
    runner = _load_runner_module()
    output = tmp_path / "lab_report.json"
    code = _invoke_main(runner, ["--quick", "--output", str(output)])

    assert seen.get("quick") is True
    assert output.exists()
    payload = _strict_json_loads(output.read_text(encoding="utf-8"))
    assert payload == report
    if all_passed:
        assert code == 0
    else:
        assert code != 0


def test_committed_phase1_lab_artifact_passes_schema_thresholds_and_seed_counts() -> None:
    """Given the tracked reports/phase1_lab.json artifact.
    When it is parsed as strict JSON and checked against the frozen P1.7 report
    contract.
    Then protocol version, master seed, thresholds, N0/N1 >= 100 seeds,
    P1/P2 >= 50 seeds, all scenario passes, negative controls and all_passed are
    present and internally consistent.
    """
    path = ROOT / "reports" / "phase1_lab.json"
    assert path.exists(), "reports/phase1_lab.json has not been generated"
    report = _strict_json_loads(path.read_text(encoding="utf-8"))
    assert isinstance(report, dict)
    _assert_report_schema(report, full=True)
