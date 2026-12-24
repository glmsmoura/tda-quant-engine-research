"""Feature: Phase 1.7 benchmark artifact contract.

Validates that reports/phase1_benchmark.json preserves the existing H2
oracle/timing fields while adding per-window W=100 d in {3,5} H0/H1 timings
with median/p95 and memory, full-market and stride extrapolations, the primary
runtime budget, deferred GARCH status, and machine/package provenance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = ROOT / "reports" / "phase1_benchmark.json"
LEGACY_CASE_KEYS = (
    "sphere_n64_maxdim1",
    "sphere_n64_maxdim2",
    "torus_12x12_maxdim1",
    "torus_12x12_maxdim2",
)
REQUIRED_PACKAGE_KEYS = (
    "python",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "ripser",
    "persim",
)
PRIMARY_BUDGET_SECONDS = 900.0


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def _load_benchmark() -> dict[str, object]:
    text = BENCHMARK_PATH.read_text(encoding="utf-8")
    payload = json.loads(text, parse_constant=_reject_constant)
    assert isinstance(payload, dict)
    return payload


def test_benchmark_artifact_preserves_legacy_fields_and_h2_decision() -> None:
    """Given reports/phase1_benchmark.json.
    When it is parsed as strict JSON.
    Then the legacy H2 decision, oracle flag, budget, timing keys and environment
    fields are preserved with finite positive numeric measurements and a
    consistent H2 decision.
    """
    payload = _load_benchmark()
    assert payload["h2_decision"] in {"secondary_only", "off"}
    assert payload["h2_oracles_passed"] is True
    assert float(payload["budget_seconds_per_case"]) > 0.0
    timings = payload["benchmarks_seconds"]
    assert isinstance(timings, dict)
    for key in LEGACY_CASE_KEYS:
        assert key in timings
        assert np.isfinite(float(timings[key]))
        assert float(timings[key]) > 0.0
    environment = payload["environment"]
    assert isinstance(environment, dict)
    for key in ("python", "ripser", "persim"):
        assert isinstance(environment[key], str)
        assert environment[key]

    assert payload["h2_decision"] == ("secondary_only" if payload["h2_oracles_passed"] else "off")


def test_benchmark_records_window_d3_d5_statistics_and_extrapolation_budget() -> None:
    """Given the extended reports/phase1_benchmark.json.
    When window benchmarks and extrapolation fields are inspected.
    Then d=3 and d=5 entries report W=100 per-homology H0/H1 timings with
    positive median/p95, p95 >= median and positive memory, extrapolations cover at least
    6000 daily windows at strides 1/5/10, and within_budget is consistent with
    the 900-second primary extraction budget.
    """
    payload = _load_benchmark()
    window_benchmarks = payload["window_benchmarks"]
    assert isinstance(window_benchmarks, dict)
    assert set(window_benchmarks) == {"d3", "d5"}
    for entry in window_benchmarks.values():
        assert isinstance(entry, dict)
        assert int(entry["n_windows"]) == 100
        assert isinstance(entry["tau"], int) and int(entry["tau"]) >= 1
        homology = entry["homology"]
        assert isinstance(homology, dict)
        assert set(homology) == {"0", "1"}
        for stats in homology.values():
            assert isinstance(stats, dict)
            median_seconds = float(stats["median_seconds"])
            p95_seconds = float(stats["p95_seconds"])
            memory_mb = float(stats["memory_mb"])
            assert np.isfinite(median_seconds) and median_seconds > 0.0
            assert np.isfinite(p95_seconds) and p95_seconds >= median_seconds
            assert np.isfinite(memory_mb) and memory_mb > 0.0

    extrapolation = payload["extrapolation"]
    assert isinstance(extrapolation, dict)
    assert int(extrapolation["daily_windows"]) >= 6000
    for key in ("stride_1_seconds", "stride_5_seconds", "stride_10_seconds"):
        value = float(extrapolation[key])
        assert np.isfinite(value) and value > 0.0

    budget = float(payload["primary_extraction_budget_seconds"])
    assert budget == pytest.approx(PRIMARY_BUDGET_SECONDS, abs=0.0)
    assert isinstance(payload["within_budget"], bool)
    assert payload["within_budget"] is True
    if payload["within_budget"]:
        assert float(extrapolation["stride_1_seconds"]) <= budget

    assert float(payload["feature_battery_seconds"]) > 0.0
    assert float(payload["persistence_image_seconds"]) > 0.0


def test_benchmark_records_deferred_garch_and_machine_package_metadata() -> None:
    """Given the extended reports/phase1_benchmark.json.
    When GARCH status and environment metadata are inspected.
    Then GARCH is recorded as deferred without fit timings and machine plus
    package version dictionaries contain the required non-empty fields.
    """
    payload = _load_benchmark()
    assert payload["garch_status"] == "deferred"
    assert "garch_fit_seconds" not in payload

    machine = payload["machine"]
    assert isinstance(machine, dict)
    assert isinstance(machine["platform"], str) and machine["platform"]
    assert isinstance(machine["processor"], str) and machine["processor"]
    assert isinstance(machine["cpu_count"], int) and machine["cpu_count"] >= 1

    package_versions = payload["package_versions"]
    assert isinstance(package_versions, dict)
    for key in REQUIRED_PACKAGE_KEYS:
        assert key in package_versions
        assert isinstance(package_versions[key], str)
        assert package_versions[key]
