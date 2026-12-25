#!/usr/bin/env python3
"""Run the Phase 1 topology benchmark and record the H2 decision."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
import tracemalloc
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

import numpy as np

from tda_engine.embedding.takens import takens_embedding
from tda_engine.features.topological import (
    TopologicalFeatureConfig,
    TopologicalFeatureExtractor,
)
from tda_engine.synthetic.manifolds import sphere, torus
from tda_engine.topology.backend import compute_persistence
from tda_engine.topology.persistence_images import persistence_image

WINDOW = 100
TAU = 1
WINDOW_REPLICATES = 100
DAILY_WINDOWS = 6000
PRIMARY_BUDGET_SECONDS = 900.0
_MB = 1024.0 * 1024.0


def _timed(points: np.ndarray, maxdim: int) -> float:
    start = time.perf_counter()
    compute_persistence(points, maxdim=maxdim)
    return round(time.perf_counter() - start, 6)


def _positive_seconds(value: float) -> float:
    return max(round(float(value), 6), 1e-6)


def _summary_seconds(samples: list[float]) -> dict[str, float]:
    array = np.asarray(samples, dtype=float)
    median = _positive_seconds(float(np.median(array)))
    p95 = max(_positive_seconds(float(np.percentile(array, 95.0))), median)
    return {"median_seconds": median, "p95_seconds": p95}


def _proc_status_mb(field: str) -> float | None:
    """Read a memory field (for example ``VmRSS`` or ``VmHWM``) in MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(f"{field}:"):
                    tokens = line.split()
                    if len(tokens) >= 2:
                        return float(tokens[1]) / 1024.0
    except OSError:
        return None
    return None


def _ru_maxrss_mb() -> float:
    """Return the process high-water RSS in MiB using platform units."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / _MB
    return raw / 1024.0


def _current_rss_mb() -> float:
    status = _proc_status_mb("VmRSS")
    if status is not None:
        return status
    return _ru_maxrss_mb()


def _measure_call(action: Callable[[], object]) -> tuple[float, dict[str, float]]:
    """Measure one call with Python tracemalloc and native RSS instrumentation.

    ``tracemalloc`` observes Python allocations only, while the ``ripser``
    backend performs native allocations outside Python's allocator. Both
    measurements are always recorded (there is no fallback that discards RSS
    when the Python-traced peak is positive).
    """
    rss_before = max(_current_rss_mb(), 1e-6)
    vmhwm_before = max(_proc_status_mb("VmHWM") or 1e-6, 1e-6)
    ru_before = max(_ru_maxrss_mb(), 1e-6)

    tracemalloc.start()
    try:
        start = time.perf_counter()
        action()
        elapsed = time.perf_counter() - start
        _, traced_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    rss_after = max(_current_rss_mb(), 1e-6)
    vmhwm_after = max(_proc_status_mb("VmHWM") or 1e-6, 1e-6)
    ru_after = max(_ru_maxrss_mb(), 1e-6)
    python_peak_mb = max(float(traced_peak) / _MB, 1e-6)
    native_peak_mb = max(
        vmhwm_before,
        vmhwm_after,
        ru_before,
        ru_after,
        rss_before,
        rss_after,
    )
    rss_delta = rss_after - rss_before
    legacy_memory_mb = max(python_peak_mb, max(rss_delta, 0.0), 1e-6)
    memory = {
        "python_tracemalloc_peak_mb": round(python_peak_mb, 6),
        "rss_before_mb": round(rss_before, 6),
        "rss_after_mb": round(rss_after, 6),
        "rss_delta_mb": round(rss_delta, 6),
        "vmhwm_before_mb": round(vmhwm_before, 6),
        "vmhwm_after_mb": round(vmhwm_after, 6),
        "ru_maxrss_before_mb": round(ru_before, 6),
        "ru_maxrss_after_mb": round(ru_after, 6),
        "native_peak_rss_mb": round(max(native_peak_mb, 1e-6), 6),
        "legacy_memory_mb": round(legacy_memory_mb, 6),
    }
    return _positive_seconds(elapsed), memory


def _window_points(values: np.ndarray, offset: int, dim: int) -> np.ndarray:
    window = values[offset : offset + WINDOW]
    return takens_embedding(window, dim, TAU).points


def _benchmark_windows() -> tuple[dict[str, object], object]:
    rng = np.random.default_rng(20261224)
    series = rng.standard_normal(WINDOW + WINDOW_REPLICATES - 1) * 0.01
    benchmarks: dict[str, object] = {}
    representative_diagram = None
    for dim in (3, 5):
        h0_times: list[float] = []
        full_times: list[float] = []
        h1_incremental_times: list[float] = []
        for offset in range(WINDOW_REPLICATES):
            points = _window_points(series, offset, dim)
            start = time.perf_counter()
            diagrams_h0 = compute_persistence(points, maxdim=0)
            h0_elapsed = time.perf_counter() - start

            start = time.perf_counter()
            diagrams_full = compute_persistence(points, maxdim=1)
            full_elapsed = time.perf_counter() - start
            h1_elapsed = max(full_elapsed - h0_elapsed, 0.0)

            h0_times.append(h0_elapsed)
            full_times.append(full_elapsed)
            h1_incremental_times.append(h1_elapsed)
            if dim == 3 and offset == 0:
                representative_diagram = diagrams_full[1]
                # Ensure the H0 result is exercised even when only H1 is kept.
                assert diagrams_h0[0].n_features >= 1

        _, h0_memory = _measure_call(
            lambda dim=dim: compute_persistence(_window_points(series, 0, dim), maxdim=0)
        )
        _, full_memory = _measure_call(
            lambda dim=dim: compute_persistence(_window_points(series, 0, dim), maxdim=1)
        )
        h0_direct = {
            **_summary_seconds(h0_times),
            "timing_basis": "direct_maxdim_0",
            "derived": False,
        }
        full_direct = {
            **_summary_seconds(full_times),
            "timing_basis": "direct_maxdim_1",
            "derived": False,
        }
        h1_derived = {
            **_summary_seconds(h1_incremental_times),
            "timing_basis": "derived_incremental_h1_from_maxdim1_minus_maxdim0",
            "derived": True,
        }
        h0_entry = {
            **h0_direct,
            "memory_mb": h0_memory["legacy_memory_mb"],
            "memory": dict(h0_memory),
        }
        h1_entry = {
            **h1_derived,
            "memory_mb": full_memory["legacy_memory_mb"],
            "memory": dict(full_memory),
            "derived_incremental": dict(h1_derived),
            "direct_maxdim_1": dict(full_direct),
        }
        benchmarks[f"d{dim}"] = {
            "n_windows": WINDOW_REPLICATES,
            "tau": TAU,
            "homology": {"0": h0_entry, "1": h1_entry},
            "timings": {
                "direct_maxdim_0": dict(h0_direct),
                "direct_maxdim_1": dict(full_direct),
                "derived_incremental_h1": dict(h1_derived),
            },
            "memory": {
                "maxdim_0": dict(h0_memory),
                "maxdim_1": dict(full_memory),
            },
        }
    return benchmarks, representative_diagram


def _benchmark_feature_battery() -> tuple[float, int]:
    rng = np.random.default_rng(20261225)
    returns = rng.standard_normal(140) * 0.01
    extractor = TopologicalFeatureExtractor(
        TopologicalFeatureConfig(window=WINDOW, stride=1, dim=3, delay=TAU, maxdim=1)
    )
    start = time.perf_counter()
    result = extractor.extract(returns)
    elapsed = time.perf_counter() - start
    if result.to_frame().empty:
        raise RuntimeError("feature battery benchmark produced no feature rows")
    extracted_windows = max(len(returns) - WINDOW + 1, 1)
    return _positive_seconds(elapsed), extracted_windows


def _benchmark_persistence_image(diagram: object) -> float:
    iterations = 50
    start = time.perf_counter()
    for _ in range(iterations):
        image = persistence_image(diagram, resolution=16, sigma=0.1)  # type: ignore[arg-type]
        assert image.shape == (16, 16)
    return _positive_seconds((time.perf_counter() - start) / iterations)


def _package_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": metadata.version("numpy"),
        "pandas": metadata.version("pandas"),
        "scipy": metadata.version("scipy"),
        "scikit-learn": metadata.version("scikit-learn"),
        "ripser": metadata.version("ripser"),
        "persim": metadata.version("persim"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="reports/phase1_benchmark.json",
        help="Output JSON path relative to the project root.",
    )
    args = parser.parse_args()

    total_start = time.perf_counter()

    h2_cases_start = time.perf_counter()
    sphere_points = sphere(n=64)
    torus_points = torus(n_major=12, n_minor=12)
    cases = {
        "sphere_n64_maxdim1": _timed(sphere_points, 1),
        "sphere_n64_maxdim2": _timed(sphere_points, 2),
        "torus_12x12_maxdim1": _timed(torus_points, 1),
        "torus_12x12_maxdim2": _timed(torus_points, 2),
    }
    h2_cases_wall = time.perf_counter() - h2_cases_start

    h2_oracles_start = time.perf_counter()
    sphere_diagrams = compute_persistence(sphere_points, maxdim=2)
    torus_diagrams = compute_persistence(torus_points, maxdim=2)
    h2_oracles_passed = (
        sphere_diagrams[1].positive_bars(min_lifetime=0.2).n_features == 0
        and sphere_diagrams[2].positive_bars().n_features == 1
        and torus_diagrams[1].positive_bars(min_lifetime=0.2).n_features >= 2
        and torus_diagrams[2].positive_bars(min_lifetime=0.05).n_features >= 1
    )
    h2_oracles_wall = time.perf_counter() - h2_oracles_start
    supported = h2_oracles_passed and max(cases.values()) <= 5.0

    window_start = time.perf_counter()
    window_benchmarks, representative_diagram = _benchmark_windows()
    window_wall = time.perf_counter() - window_start

    feature_start = time.perf_counter()
    feature_battery_seconds, extracted_windows = _benchmark_feature_battery()
    feature_wall = time.perf_counter() - feature_start

    image_start = time.perf_counter()
    if representative_diagram is None:  # pragma: no cover - defensive
        representative_diagram = torus_diagrams[1]
    persistence_image_seconds = _benchmark_persistence_image(representative_diagram)
    image_wall = time.perf_counter() - image_start

    package_versions = _package_versions()
    total_wall = time.perf_counter() - total_start

    window_d3 = window_benchmarks["d3"]["homology"]  # type: ignore[index]
    h0_d3 = float(window_d3["0"]["median_seconds"])  # type: ignore[index]
    h1_d3 = float(window_d3["1"]["median_seconds"])  # type: ignore[index]
    feature_seconds_per_window = feature_battery_seconds / float(extracted_windows)
    primary_seconds_per_window = max(h0_d3 + h1_d3, feature_seconds_per_window)
    stride_1_seconds = _positive_seconds(primary_seconds_per_window * DAILY_WINDOWS)
    extrapolation = {
        "daily_windows": DAILY_WINDOWS,
        "stride_1_seconds": stride_1_seconds,
        "stride_5_seconds": _positive_seconds(stride_1_seconds / 5.0),
        "stride_10_seconds": _positive_seconds(stride_1_seconds / 10.0),
    }
    within_budget = bool(stride_1_seconds <= PRIMARY_BUDGET_SECONDS)

    payload = {
        "h2_decision": "secondary_only" if supported else "off",
        "h2_oracles_passed": h2_oracles_passed,
        "budget_seconds_per_case": 5.0,
        "benchmarks_seconds": cases,
        "environment": {
            "python": platform.python_version(),
            "ripser": metadata.version("ripser"),
            "persim": metadata.version("persim"),
        },
        "window_benchmarks": window_benchmarks,
        "section_wall_seconds": {
            "h2_cases": _positive_seconds(h2_cases_wall),
            "h2_oracles": _positive_seconds(h2_oracles_wall),
            "window_benchmarks": _positive_seconds(window_wall),
            "feature_battery": _positive_seconds(feature_wall),
            "persistence_image": _positive_seconds(image_wall),
            "total": _positive_seconds(total_wall),
        },
        "extrapolation": extrapolation,
        "primary_extraction_budget_seconds": PRIMARY_BUDGET_SECONDS,
        "within_budget": within_budget,
        "feature_battery_seconds": feature_battery_seconds,
        "persistence_image_seconds": persistence_image_seconds,
        "garch_status": "deferred",
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine() or "unknown",
            "cpu_count": int(os.cpu_count() or 1),
        },
        "package_versions": package_versions,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output} (H2 decision: {payload['h2_decision']})")


if __name__ == "__main__":
    main()
