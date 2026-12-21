#!/usr/bin/env python3
"""Run the Phase 1 topology benchmark and record the H2 decision."""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from tda_engine.synthetic.manifolds import sphere, torus
from tda_engine.topology.backend import compute_persistence


def _timed(points: np.ndarray, maxdim: int) -> float:
    start = time.perf_counter()
    compute_persistence(points, maxdim=maxdim)
    return round(time.perf_counter() - start, 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="reports/phase1_benchmark.json",
        help="Output JSON path relative to the project root.",
    )
    args = parser.parse_args()

    sphere_points = sphere(n=64)
    torus_points = torus(n_major=12, n_minor=12)
    cases = {
        "sphere_n64_maxdim1": _timed(sphere_points, 1),
        "sphere_n64_maxdim2": _timed(sphere_points, 2),
        "torus_12x12_maxdim1": _timed(torus_points, 1),
        "torus_12x12_maxdim2": _timed(torus_points, 2),
    }

    sphere_diagrams = compute_persistence(sphere_points, maxdim=2)
    torus_diagrams = compute_persistence(torus_points, maxdim=2)
    h2_oracles_passed = (
        sphere_diagrams[1].positive_bars(min_lifetime=0.2).n_features == 0
        and sphere_diagrams[2].positive_bars().n_features == 1
        and torus_diagrams[1].positive_bars(min_lifetime=0.2).n_features >= 2
        and torus_diagrams[2].positive_bars(min_lifetime=0.05).n_features >= 1
    )
    supported = h2_oracles_passed and max(cases.values()) <= 5.0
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
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output} (H2 decision: {payload['h2_decision']})")


if __name__ == "__main__":
    main()
