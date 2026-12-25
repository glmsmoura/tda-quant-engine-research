"""Feature: Additional P1.7 audit follow-up contract tests.

These tests encode the audit follow-up contracts without modifying the
original auditor contract files: frozen public API defaults, the documented
short-series synthetic lab splitter exception, separated direct/derived
benchmark timings with warmed isolated-subprocess VmHWM/RSS memory plus Python
tracemalloc memory, and calibration plus per-seed diagnostics in the committed
lab report.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tda_engine.data.splits import WalkForwardSplit
from tda_engine.evaluation import controls as controls_module
from tda_engine.evaluation import lab as lab_module
from tda_engine.evaluation.controls import (
    evaluate_walk_forward,
    lead_times,
    permute_labels_in_blocks,
)

ROOT = Path(__file__).resolve().parents[2]
LAB_REPORT_PATH = ROOT / "reports" / "phase1_lab.json"
BENCHMARK_PATH = ROOT / "reports" / "phase1_benchmark.json"

SCENARIO_NAMES = ("N0", "N1", "P1", "P2")
FROZEN_THRESHOLDS = {
    "nominal_alpha": 0.05,
    "max_false_positive_rate": 0.10,
    "min_power": 0.80,
    "min_delta_pr_auc": 0.01,
}
PER_SEED_EXISTING_KEYS = (
    "seed",
    "delta_pr_auc",
    "delta_roc_auc",
    "ci_low",
    "ci_high",
    "n_valid_replicates",
    "decision_positive",
    "chance_ci_includes",
    "baseline_pr_auc",
    "baseline_roc_auc",
    "augmented_pr_auc",
    "augmented_roc_auc",
    "event_rate",
    "lead_time",
    "n_test_rows",
    "n_single_class_folds",
    "failure",
)
DIAGNOSTIC_SCALAR_KEYS = (
    "brier_score",
    "log_loss",
    "calibration_intercept",
    "calibration_slope",
    "lift_top_decile",
    "lift_top_5pct",
    "recall_at_fpr_10pct",
)
CONFUSION_FIELDS = (
    "tp",
    "fp",
    "tn",
    "fn",
    "precision",
    "recall",
    "fpr",
    "accuracy",
)
CONFUSION_COUNT_FIELDS = ("tp", "fp", "tn", "fn")
CONFUSION_RATE_FIELDS = ("precision", "recall", "fpr", "accuracy")
MEMORY_KEYS = (
    "python_tracemalloc_peak_mb",
    "initial_rss_before_mb",
    "warmup_rss_after_mb",
    "initial_vmhwm_before_mb",
    "warmup_vmhwm_after_mb",
    "warmup_delta_mb",
    "warmup_elapsed_seconds",
    "rss_before_mb",
    "rss_after_mb",
    "rss_delta_mb",
    "vmhwm_before_mb",
    "vmhwm_after_mb",
    "baseline_rss_mb",
    "after_rss_mb",
    "cold_total_delta_mb",
    "native_peak_delta_mb",
    "ru_maxrss_before_mb",
    "ru_maxrss_after_mb",
    "native_peak_rss_mb",
    "legacy_memory_mb",
)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def _strict_json_loads(text: str) -> object:
    return json.loads(text, parse_constant=_reject_constant)


def _finite_mean(values: list[object]) -> float | None:
    finite: list[float] = []
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if np.isfinite(number):
                finite.append(number)
    if not finite:
        return None
    return float(np.mean(finite))


def test_frozen_lead_time_and_block_permutation_defaults() -> None:
    """Given the frozen P1.7 evaluation helper signatures.
    When the signatures and default arguments are inspected and exercised.
    Then threshold is required for lead_times, max_lead defaults to 252,
    block_length/seed default to 20/0 and behavior follows those defaults.
    """
    lead_signature = inspect.signature(lead_times)
    threshold = lead_signature.parameters["threshold"]
    max_lead = lead_signature.parameters["max_lead"]
    assert threshold.kind is inspect.Parameter.KEYWORD_ONLY
    assert threshold.default is inspect.Parameter.empty
    assert max_lead.kind is inspect.Parameter.KEYWORD_ONLY
    assert max_lead.default == 252

    permutation_signature = inspect.signature(permute_labels_in_blocks)
    block_length = permutation_signature.parameters["block_length"]
    seed = permutation_signature.parameters["seed"]
    assert block_length.default == 20
    assert seed.default == 0

    dates = pd.bdate_range("2020-01-02", periods=270)
    signal = pd.Series(np.zeros(len(dates), dtype=float), index=dates)
    signal.iloc[0] = 1.0
    signal.iloc[6] = 1.0
    events = pd.Series(False, index=dates)
    events.iloc[252] = True
    events.iloc[259] = True
    leads = lead_times(signal, events, threshold=0.5)
    assert float(leads.loc[dates[252]]) == pytest.approx(252.0, abs=0.0)
    assert np.isnan(float(leads.loc[dates[259]]))
    with pytest.raises(TypeError):
        lead_times(signal, events)  # type: ignore[call-arg]

    rng = np.random.default_rng(7)
    labels = pd.Series(
        rng.integers(0, 2, len(dates)).astype(float),
        index=dates,
        name="label",
    )
    original = labels.copy()
    default_permuted = permute_labels_in_blocks(labels)
    explicit_permuted = permute_labels_in_blocks(labels, block_length=20, seed=0)
    pd.testing.assert_series_equal(default_permuted, explicit_permuted)
    assert labels.equals(original)


def test_lab_splitter_is_named_reported_and_frozen_market_default_remains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given the short-series synthetic lab splitter and the frozen splitter.
    When a quick lab report is generated and evaluate_walk_forward is called
    without an explicit splitter.
    Then config.splitter records every effective parameter plus a clear
    short-series exception note matching _lab_splitter(), and the default
    WalkForwardSplit remains the frozen 5y/6m/20/252 market protocol.
    """
    splitter = lab_module._lab_splitter()
    assert isinstance(splitter, WalkForwardSplit)
    assert (
        splitter.train_years,
        splitter.test_months,
        splitter.embargo_days,
        splitter.horizon_days,
        splitter.expanding,
        splitter.min_train_days,
        splitter.purge_days,
    ) == (1, 3, 5, 20, True, 100, 25)

    report = lab_module.run_lab(quick=True)
    config = report["config"]
    assert isinstance(config, dict)
    splitter_config = config["splitter"]
    assert isinstance(splitter_config, dict)
    expected_keys = {
        "train_years",
        "test_months",
        "embargo_days",
        "horizon_days",
        "min_train_days",
        "expanding",
        "purge_days",
        "note",
    }
    assert set(splitter_config) == expected_keys
    assert splitter_config["train_years"] == splitter.train_years
    assert splitter_config["test_months"] == splitter.test_months
    assert splitter_config["embargo_days"] == splitter.embargo_days
    assert splitter_config["horizon_days"] == splitter.horizon_days
    assert splitter_config["min_train_days"] == splitter.min_train_days
    assert splitter_config["expanding"] is splitter.expanding
    assert splitter_config["purge_days"] == splitter.purge_days
    note = splitter_config["note"]
    assert isinstance(note, str)
    lowered = note.lower()
    assert "synthetic" in lowered
    assert "720" in note
    assert "market" in lowered
    assert "frozen" in lowered

    real_splitter = controls_module.WalkForwardSplit
    frozen = real_splitter()
    assert (
        frozen.train_years,
        frozen.test_months,
        frozen.embargo_days,
        frozen.horizon_days,
        frozen.expanding,
        frozen.min_train_days,
        frozen.purge_days,
    ) == (5, 6, 20, 20, True, 252, 40)

    captured: dict[str, object] = {}

    class SpySplitter:
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

        def split(self, dates: pd.DatetimeIndex) -> list[object]:
            assert len(dates) == 2
            return []

    monkeypatch.setattr(controls_module, "WalkForwardSplit", SpySplitter)
    dates = pd.bdate_range("2020-01-02", periods=2)
    features = pd.DataFrame({"x": [0.0, 1.0]}, index=dates)
    labels = pd.Series([0.0, 1.0], index=dates)
    result = evaluate_walk_forward(features, labels)
    assert captured == {"args": (), "kwargs": {}}
    assert result.n_single_class_folds == 0


def test_benchmark_separates_direct_derived_timings_and_python_native_memory() -> None:
    """Given the regenerated reports/phase1_benchmark.json artifact.
    When its window timings, memory diagnostics and section wall times are read.
    Then direct H0 and direct H0+H1 times are separated from the explicitly
    derived incremental H1 time, Python tracemalloc memory is recorded separately
    from warmed isolated-subprocess VmHWM/RSS memory for both maxdim calls,
    ru_maxrss is retained as non-isolated informational data outside every
    formula, and wall times cover every benchmark section plus total without
    non-finite values.
    """
    payload = _strict_json_loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)

    sections = payload["section_wall_seconds"]
    assert isinstance(sections, dict)
    required_sections = {
        "h2_cases",
        "window_benchmarks",
        "feature_battery",
        "persistence_image",
        "total",
    }
    assert required_sections.issubset(sections)
    for key in required_sections:
        value = float(sections[key])
        assert np.isfinite(value) and value > 0.0
    subtotal = sum(float(sections[key]) for key in required_sections if key != "total")
    assert float(sections["total"]) >= subtotal - 1e-6

    window_benchmarks = payload["window_benchmarks"]
    assert isinstance(window_benchmarks, dict)
    assert set(window_benchmarks) == {"d3", "d5"}
    for dimension in ("d3", "d5"):
        entry = window_benchmarks[dimension]
        assert isinstance(entry, dict)
        timings = entry["timings"]
        assert isinstance(timings, dict)
        assert set(timings) >= {
            "direct_maxdim_0",
            "direct_maxdim_1",
            "derived_incremental_h1",
        }
        direct_h0 = timings["direct_maxdim_0"]
        direct_h01 = timings["direct_maxdim_1"]
        derived_h1 = timings["derived_incremental_h1"]
        assert direct_h0["derived"] is False
        assert direct_h01["derived"] is False
        assert derived_h1["derived"] is True
        assert "direct" in direct_h0["timing_basis"]
        assert "direct" in direct_h01["timing_basis"]
        assert "derived" in derived_h1["timing_basis"]
        for stats in (direct_h0, direct_h01, derived_h1):
            median = float(stats["median_seconds"])
            p95 = float(stats["p95_seconds"])
            assert np.isfinite(median) and median > 0.0
            assert np.isfinite(p95) and p95 >= median

        homology = entry["homology"]
        assert set(homology) == {"0", "1"}
        h0 = homology["0"]
        h1 = homology["1"]
        assert h0["derived"] is False
        assert h1["derived"] is True
        assert float(h0["median_seconds"]) == pytest.approx(
            float(direct_h0["median_seconds"]), abs=0.0, rel=0.0
        )
        assert float(h0["p95_seconds"]) == pytest.approx(
            float(direct_h0["p95_seconds"]), abs=0.0, rel=0.0
        )
        assert float(h1["median_seconds"]) == pytest.approx(
            float(derived_h1["median_seconds"]), abs=0.0, rel=0.0
        )
        assert float(h1["p95_seconds"]) == pytest.approx(
            float(derived_h1["p95_seconds"]), abs=0.0, rel=0.0
        )
        h1_direct = h1["direct_maxdim_1"]
        assert h1_direct["derived"] is False
        assert float(h1_direct["median_seconds"]) == pytest.approx(
            float(direct_h01["median_seconds"]), abs=0.0, rel=0.0
        )
        assert float(h1_direct["p95_seconds"]) == pytest.approx(
            float(direct_h01["p95_seconds"]), abs=0.0, rel=0.0
        )

        memory = entry["memory"]
        assert isinstance(memory, dict)
        assert set(memory) == {"maxdim_0", "maxdim_1"}
        assert memory["maxdim_0"] == h0["memory"]
        assert memory["maxdim_1"] == h1["memory"]
        for scope in ("maxdim_0", "maxdim_1"):
            measurement = memory[scope]
            assert isinstance(measurement, dict)
            assert set(measurement) >= set(MEMORY_KEYS)
            for key in MEMORY_KEYS:
                assert np.isfinite(float(measurement[key]))
            assert float(measurement["python_tracemalloc_peak_mb"]) > 0.0
            assert float(measurement["rss_before_mb"]) > 0.0
            assert float(measurement["rss_after_mb"]) > 0.0
            assert float(measurement["vmhwm_before_mb"]) > 0.0
            assert float(measurement["vmhwm_after_mb"]) > 0.0
            assert float(measurement["ru_maxrss_before_mb"]) > 0.0
            assert float(measurement["ru_maxrss_after_mb"]) > 0.0
            assert float(measurement["native_peak_rss_mb"]) > 0.0
            assert (
                float(measurement["native_peak_rss_mb"])
                >= max(
                    float(measurement["rss_before_mb"]),
                    float(measurement["rss_after_mb"]),
                )
                - 1e-6
            )
            assert float(measurement["rss_delta_mb"]) == pytest.approx(
                float(measurement["rss_after_mb"]) - float(measurement["rss_before_mb"]),
                abs=1e-5,
            )
            assert measurement["warmup_performed"] is True
            assert measurement["ru_maxrss_isolated"] is False
            assert isinstance(measurement["ru_maxrss_note"], str)
            assert measurement["ru_maxrss_note"].strip()
            assert float(measurement["initial_rss_before_mb"]) > 0.0
            assert float(measurement["warmup_rss_after_mb"]) > 0.0
            assert float(measurement["warmup_rss_after_mb"]) == pytest.approx(
                float(measurement["baseline_rss_mb"]), abs=1e-6
            )
            assert float(measurement["warmup_rss_after_mb"]) == pytest.approx(
                float(measurement["rss_before_mb"]), abs=1e-6
            )
            assert float(measurement["initial_vmhwm_before_mb"]) > 0.0
            assert float(measurement["warmup_vmhwm_after_mb"]) > 0.0
            assert float(measurement["warmup_vmhwm_after_mb"]) == pytest.approx(
                float(measurement["vmhwm_before_mb"]), abs=1e-6
            )
            assert float(measurement["warmup_delta_mb"]) == pytest.approx(
                max(
                    0.0,
                    float(measurement["warmup_vmhwm_after_mb"])
                    - float(measurement["initial_vmhwm_before_mb"]),
                ),
                abs=1e-5,
            )
            assert float(measurement["native_peak_delta_mb"]) == pytest.approx(
                max(
                    0.0,
                    float(measurement["vmhwm_after_mb"]) - float(measurement["vmhwm_before_mb"]),
                ),
                abs=1e-5,
            )
            assert float(measurement["cold_total_delta_mb"]) == pytest.approx(
                max(
                    0.0,
                    float(measurement["vmhwm_after_mb"])
                    - float(measurement["initial_vmhwm_before_mb"]),
                ),
                abs=1e-5,
            )
            expected_memory = max(
                float(measurement["python_tracemalloc_peak_mb"]),
                float(measurement["native_peak_delta_mb"]),
                1e-6,
            )
            assert float(measurement["legacy_memory_mb"]) == pytest.approx(
                expected_memory, abs=1e-5
            )
        for stats in (h0, h1):
            assert float(stats["memory_mb"]) > 0.0
            assert np.isfinite(float(stats["memory_mb"]))


def _parent_vmhwm_mb() -> float:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM:"):
            return float(line.split()[1]) / 1024.0
    raise AssertionError("VmHWM is unavailable")


def test_benchmark_memory_uses_isolated_subprocess_vmhwm() -> None:
    """Given the regenerated benchmark artifact and the parent test process memory.
    When each per-call memory block is inspected.
    Then every measurement declares the warmed isolated-subprocess VmHWM method,
    separates the one-time warmup delta from the recurring native delta in a
    warmed process, uses a fresh post-warmup child baseline rather than the
    parent global high-water mark, marks ru_maxrss as non-isolated informational
    data outside every memory formula, and memory_mb follows
    max(python_tracemalloc_peak_mb, native_peak_delta_mb).
    """
    payload = _strict_json_loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    parent_hwm = _parent_vmhwm_mb()
    window_benchmarks = payload["window_benchmarks"]
    assert isinstance(window_benchmarks, dict)
    for dimension in ("d3", "d5"):
        entry = window_benchmarks[dimension]
        for scope, homology_key in (("maxdim_0", "0"), ("maxdim_1", "1")):
            measurement = entry["memory"][scope]
            assert isinstance(measurement, dict)
            assert measurement["measurement_method"] == "isolated_subprocess_vmhwm"
            assert measurement["warmup_performed"] is True
            assert measurement["ru_maxrss_isolated"] is False
            assert isinstance(measurement["ru_maxrss_note"], str)
            lowered_note = measurement["ru_maxrss_note"].lower()
            assert "parent" in lowered_note
            assert "fork" in lowered_note or "exec" in lowered_note
            assert "informational" in lowered_note or "not isolated" in lowered_note
            required = {
                "warmup_delta_mb",
                "cold_total_delta_mb",
                "native_peak_delta_mb",
                "initial_vmhwm_before_mb",
                "warmup_vmhwm_after_mb",
                "vmhwm_before_mb",
                "vmhwm_after_mb",
                "baseline_rss_mb",
                "after_rss_mb",
                "initial_rss_before_mb",
                "warmup_rss_after_mb",
                "python_tracemalloc_peak_mb",
                "native_peak_rss_mb",
                "legacy_memory_mb",
                "ru_maxrss_before_mb",
                "ru_maxrss_after_mb",
            }
            assert required.issubset(measurement)
            assert float(measurement["baseline_rss_mb"]) == pytest.approx(
                float(measurement["rss_before_mb"]), abs=1e-6
            )
            assert float(measurement["after_rss_mb"]) == pytest.approx(
                float(measurement["rss_after_mb"]), abs=1e-6
            )
            assert float(measurement["vmhwm_before_mb"]) == pytest.approx(
                float(measurement["warmup_vmhwm_after_mb"]), abs=1e-6
            )
            warmup_delta = max(
                0.0,
                float(measurement["warmup_vmhwm_after_mb"])
                - float(measurement["initial_vmhwm_before_mb"]),
            )
            assert float(measurement["warmup_delta_mb"]) == pytest.approx(warmup_delta, abs=1e-5)
            expected_delta = max(
                0.0,
                float(measurement["vmhwm_after_mb"]) - float(measurement["vmhwm_before_mb"]),
            )
            assert float(measurement["native_peak_delta_mb"]) == pytest.approx(
                expected_delta, abs=1e-5
            )
            expected_cold = max(
                0.0,
                float(measurement["vmhwm_after_mb"])
                - float(measurement["initial_vmhwm_before_mb"]),
            )
            assert float(measurement["cold_total_delta_mb"]) == pytest.approx(
                expected_cold, abs=1e-5
            )
            assert float(measurement["native_peak_rss_mb"]) == pytest.approx(
                max(
                    float(measurement["vmhwm_after_mb"]),
                    float(measurement["rss_before_mb"]),
                    float(measurement["rss_after_mb"]),
                    1e-6,
                ),
                abs=1e-6,
            )
            assert float(measurement["baseline_rss_mb"]) < parent_hwm
            assert float(measurement["vmhwm_before_mb"]) < parent_hwm
            assert float(measurement["initial_vmhwm_before_mb"]) < parent_hwm
            assert float(measurement["warmup_vmhwm_after_mb"]) < parent_hwm
            stats = entry["homology"][homology_key]
            expected_memory_mb = max(
                float(measurement["python_tracemalloc_peak_mb"]),
                float(measurement["native_peak_delta_mb"]),
                1e-6,
            )
            assert float(stats["memory_mb"]) == pytest.approx(expected_memory_mb, abs=1e-5)
            assert float(measurement["legacy_memory_mb"]) == pytest.approx(
                expected_memory_mb, abs=1e-5
            )
            # Informational ru_maxrss values never enter the memory formulas.
            ru_before = float(measurement["ru_maxrss_before_mb"])
            ru_after = float(measurement["ru_maxrss_after_mb"])
            assert np.isfinite(ru_before) and np.isfinite(ru_after)
            assert expected_memory_mb >= float(measurement["native_peak_delta_mb"]) - 1e-9


def test_committed_lab_artifact_records_calibration_and_per_seed_diagnostics() -> None:
    """Given the regenerated committed reports/phase1_lab.json artifact.
    When scenario diagnostics and control per-seed records are inspected.
    Then every scenario has aligned per_seed records with baseline/augmented
    calibration and confusion diagnostics, aggregate means match those records,
    controls retain per-seed records, frozen thresholds/all_passed remain valid
    and the JSON contains no non-standard constants.
    """
    report = _strict_json_loads(LAB_REPORT_PATH.read_text(encoding="utf-8"))
    assert isinstance(report, dict)
    assert report["thresholds"] == FROZEN_THRESHOLDS
    assert report["all_passed"] is True

    scenarios = report["scenarios"]
    assert isinstance(scenarios, dict)
    assert set(scenarios) == set(SCENARIO_NAMES)
    for scenario_name in SCENARIO_NAMES:
        scenario = scenarios[scenario_name]
        assert isinstance(scenario, dict)
        seeds = scenario["seeds"]
        per_seed = scenario["per_seed"]
        assert isinstance(seeds, list)
        assert isinstance(per_seed, list)
        assert len(seeds) == len(per_seed) == scenario["n_seeds"]
        assert [int(entry["seed"]) for entry in per_seed] == [int(seed) for seed in seeds]
        assert scenario["pass"] is True
        assert scenario["failures"] == []

        for entry in per_seed:
            assert isinstance(entry, dict)
            for key in PER_SEED_EXISTING_KEYS:
                assert key in entry
            assert entry["failure"] is None
            n_test_rows = int(entry["n_test_rows"])
            assert n_test_rows > 0
            for prefix in ("baseline", "augmented"):
                for key in DIAGNOSTIC_SCALAR_KEYS:
                    field = f"{prefix}_{key}"
                    assert field in entry
                    value = entry[field]
                    if value is not None:
                        assert isinstance(value, (int, float))
                        assert np.isfinite(float(value))
                confusion = entry[f"{prefix}_confusion"]
                assert isinstance(confusion, dict)
                assert set(confusion) == set(CONFUSION_FIELDS)
                for field in CONFUSION_COUNT_FIELDS:
                    assert isinstance(confusion[field], int)
                    assert confusion[field] >= 0
                assert sum(int(confusion[field]) for field in CONFUSION_COUNT_FIELDS) == (
                    n_test_rows
                )
                for field in CONFUSION_RATE_FIELDS:
                    value = confusion[field]
                    if value is not None:
                        assert isinstance(value, (int, float))
                        assert np.isfinite(float(value))

        metrics = scenario["metrics"]
        assert isinstance(metrics, dict)
        for prefix in ("baseline", "augmented"):
            for key in DIAGNOSTIC_SCALAR_KEYS:
                aggregate_key = f"mean_{prefix}_{key}"
                assert aggregate_key in metrics
                expected = _finite_mean([entry[f"{prefix}_{key}"] for entry in per_seed])
                actual = metrics[aggregate_key]
                if expected is None:
                    assert actual is None
                else:
                    assert actual is not None
                    assert float(actual) == pytest.approx(expected, rel=1e-12, abs=1e-12)
            for field in CONFUSION_FIELDS:
                aggregate_key = f"mean_{prefix}_confusion_{field}"
                assert aggregate_key in metrics
                expected = _finite_mean([entry[f"{prefix}_confusion"][field] for entry in per_seed])
                actual = metrics[aggregate_key]
                if expected is None:
                    assert actual is None
                else:
                    assert actual is not None
                    assert float(actual) == pytest.approx(expected, rel=1e-12, abs=1e-12)

    controls = report["controls"]
    assert isinstance(controls, dict)
    p1_seeds = [int(seed) for seed in scenarios["P1"]["seeds"]]

    permutation = controls["label_permutation"]
    assert isinstance(permutation, dict)
    assert permutation["passed"] is True
    permuted = permutation["per_seed"]
    assert isinstance(permuted, list)
    assert len(permuted) == permutation["n_seeds"] == len(p1_seeds[: permutation["n_seeds"]])
    assert [entry["seed"] for entry in permuted] == p1_seeds[: permutation["n_seeds"]]
    for entry in permuted:
        assert set(entry) >= {"seed", "pr_auc", "roc_auc", "failure"}
        assert entry["failure"] is None
    expected_pr = _finite_mean([entry["pr_auc"] for entry in permuted])
    expected_roc = _finite_mean([entry["roc_auc"] for entry in permuted])
    assert expected_pr is not None and expected_roc is not None
    assert float(permutation["mean_pr_auc"]) == pytest.approx(expected_pr, rel=1e-12)
    assert float(permutation["mean_roc_auc"]) == pytest.approx(expected_roc, rel=1e-12)

    surrogates = controls["surrogates"]
    assert isinstance(surrogates, dict)
    assert surrogates["passed"] is True
    assert set(surrogates["methods"]).issuperset(
        {"phase_randomized", "iaaft", "moving_block_bootstrap"}
    )
    for method in surrogates["methods"]:
        method_report = surrogates["per_method"][method]
        assert method_report["passed"] is True
        per_seed = method_report["per_seed"]
        assert isinstance(per_seed, list)
        assert len(per_seed) == surrogates["n_seeds"]
        assert [entry["seed"] for entry in per_seed] == p1_seeds[: surrogates["n_seeds"]]
        for entry in per_seed:
            assert set(entry) >= {
                "seed",
                "delta_pr_auc",
                "baseline_pr_auc",
                "topology_regime_correlation",
                "failure",
            }
            assert entry["failure"] is None
        expected_delta = _finite_mean([entry["delta_pr_auc"] for entry in per_seed])
        expected_baseline = _finite_mean([entry["baseline_pr_auc"] for entry in per_seed])
        correlations = [
            abs(float(entry["topology_regime_correlation"]))
            for entry in per_seed
            if entry["topology_regime_correlation"] is not None
        ]
        expected_corr = float(np.mean(correlations)) if correlations else None
        assert expected_delta is not None and expected_baseline is not None
        assert method_report["mean_delta_pr_auc"] == pytest.approx(expected_delta, rel=1e-12)
        assert method_report["mean_baseline_pr_auc"] == pytest.approx(expected_baseline, rel=1e-12)
        if expected_corr is not None:
            assert method_report["mean_abs_topology_regime_correlation"] == pytest.approx(
                expected_corr, rel=1e-12
            )
