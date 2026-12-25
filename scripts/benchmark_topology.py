#!/usr/bin/env python3
"""Run the Phase 1 topology benchmark and record the H2 decision."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import subprocess
import sys
import time
import tracemalloc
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
MEMORY_MEASUREMENT_METHOD = "isolated_subprocess_vmhwm"
MEMORY_PROBE_TIMEOUT_SECONDS = 120.0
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


def _benchmark_series() -> np.ndarray:
    rng = np.random.default_rng(20261224)
    return rng.standard_normal(WINDOW + WINDOW_REPLICATES - 1) * 0.01


def _window_points(values: np.ndarray, offset: int, dim: int) -> np.ndarray:
    window = values[offset : offset + WINDOW]
    return takens_embedding(window, dim, TAU).points


def _run_memory_probe(dim: int, maxdim: int) -> dict[str, object]:
    """Run one warmed isolated memory probe after imports and synthetic setup.

    The child reads ``initial_vmhwm_before_mb`` and ``initial_rss_before_mb``
    after imports and point generation, runs one warmup persistence call with
    the same points and ``maxdim``, then reads the post-warmup baseline
    ``warmup_vmhwm_after_mb``/``warmup_rss_after_mb``. The measured call runs
    from that baseline with ``tracemalloc`` active. This separates the one-time
    warmup cost (``warmup_delta_mb``) from the recurring per-call native peak in
    a warmed process (``native_peak_delta_mb``), while
    ``cold_total_delta_mb`` reports warmup plus measured call. ``ru_maxrss`` is
    retained only as non-isolated informational data and never enters formulas.
    """
    series = _benchmark_series()
    points = _window_points(series, 0, dim)

    initial_rss = round(max(_current_rss_mb(), 1e-6), 6)
    initial_vmhwm = round(max(_proc_status_mb("VmHWM") or initial_rss, 1e-6), 6)
    ru_before = round(max(_ru_maxrss_mb(), 1e-6), 6)

    # One-time warmup call: same points and maxdim as the measured call.
    warmup_start = time.perf_counter()
    compute_persistence(points, maxdim=maxdim)
    warmup_elapsed = time.perf_counter() - warmup_start
    gc.collect()

    warm_rss = round(max(_current_rss_mb(), 1e-6), 6)
    warm_vmhwm = round(max(_proc_status_mb("VmHWM") or warm_rss, 1e-6), 6)

    tracemalloc.start()
    try:
        start = time.perf_counter()
        compute_persistence(points, maxdim=maxdim)
        elapsed = time.perf_counter() - start
        _, traced_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    rss_after = round(max(_current_rss_mb(), 1e-6), 6)
    vmhwm_after = round(max(_proc_status_mb("VmHWM") or rss_after, 1e-6), 6)
    ru_after = round(max(_ru_maxrss_mb(), 1e-6), 6)
    python_peak_mb = round(max(float(traced_peak) / _MB, 1e-6), 6)
    rss_delta = round(rss_after - warm_rss, 6)
    warmup_delta = round(max(0.0, warm_vmhwm - initial_vmhwm), 6)
    native_peak_delta = round(max(0.0, vmhwm_after - warm_vmhwm), 6)
    cold_total_delta = round(max(0.0, vmhwm_after - initial_vmhwm), 6)
    native_peak = round(max(vmhwm_after, rss_after, warm_rss, initial_rss, 1e-6), 6)
    legacy_memory_mb = round(max(python_peak_mb, native_peak_delta, 1e-6), 6)
    memory = {
        "measurement_method": MEMORY_MEASUREMENT_METHOD,
        "warmup_performed": True,
        "warmup_elapsed_seconds": _positive_seconds(warmup_elapsed),
        "python_tracemalloc_peak_mb": python_peak_mb,
        "initial_rss_before_mb": initial_rss,
        "warmup_rss_after_mb": warm_rss,
        "baseline_rss_mb": warm_rss,
        "after_rss_mb": rss_after,
        "rss_before_mb": warm_rss,
        "rss_after_mb": rss_after,
        "rss_delta_mb": rss_delta,
        "initial_vmhwm_before_mb": initial_vmhwm,
        "warmup_vmhwm_after_mb": warm_vmhwm,
        "vmhwm_before_mb": warm_vmhwm,
        "vmhwm_after_mb": vmhwm_after,
        "warmup_delta_mb": warmup_delta,
        "native_peak_delta_mb": native_peak_delta,
        "cold_total_delta_mb": cold_total_delta,
        "ru_maxrss_before_mb": ru_before,
        "ru_maxrss_after_mb": ru_after,
        "ru_maxrss_isolated": False,
        "ru_maxrss_note": (
            "Informational only (not isolated on Linux): ru_maxrss can inherit "
            "the parent process high-water mark through fork/exec and is "
            "excluded from all memory formulas."
        ),
        "native_peak_rss_mb": native_peak,
        "legacy_memory_mb": legacy_memory_mb,
    }
    return {"elapsed_seconds": _positive_seconds(elapsed), "memory": memory}


def _measure_call_isolated(dim: int, maxdim: int) -> tuple[float, dict[str, object]]:
    """Measure one call in a fresh Python subprocess.

    Each probe starts with a clean process high-water mark after imports and
    synthetic setup, runs one warmup persistence call, and then measures the
    following call. ``native_peak_delta_mb`` therefore reflects only the
    recurring native peak above the warmed child baseline (not inherited parent
    VmHWM or one-time backend initialization), while ``warmup_delta_mb`` records
    the one-time initialization cost separately.
    """
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--memory-probe",
        "--probe-dim",
        str(dim),
        "--probe-maxdim",
        str(maxdim),
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=MEMORY_PROBE_TIMEOUT_SECONDS,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("isolated memory probe produced no JSON output")
    payload = json.loads(lines[-1])
    memory = payload["memory"]
    if memory.get("measurement_method") != MEMORY_MEASUREMENT_METHOD:
        raise RuntimeError("isolated memory probe returned an unexpected method")
    return _positive_seconds(float(payload["elapsed_seconds"])), dict(memory)


def _benchmark_windows() -> tuple[dict[str, object], object]:
    series = _benchmark_series()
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

        _, h0_memory = _measure_call_isolated(dim, 0)
        _, full_memory = _measure_call_isolated(dim, 1)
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
    parser.add_argument("--memory-probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--probe-dim", type=int, choices=(3, 5), default=3, help=argparse.SUPPRESS)
    parser.add_argument(
        "--probe-maxdim", type=int, choices=(0, 1), default=0, help=argparse.SUPPRESS
    )
    args = parser.parse_args()

    if args.memory_probe:
        print(json.dumps(_run_memory_probe(args.probe_dim, args.probe_maxdim), allow_nan=False))
        return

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
