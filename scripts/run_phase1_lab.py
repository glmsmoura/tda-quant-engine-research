#!/usr/bin/env python3
"""Run the Phase 1.7 synthetic calibration lab and write the JSON report."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from tda_engine.evaluation import lab


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run the reduced quick calibration smoke configuration.",
    )
    parser.add_argument(
        "--output",
        default="reports/phase1_lab.json",
        help="Output JSON path relative to the project root.",
    )
    args = parser.parse_args(argv)
    report = lab.run_lab(quick=bool(args.quick))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {output} (all_passed={report.get('all_passed')}, "
        f"runtime={float(report.get('runtime_seconds', 0.0)):.2f}s)"
    )
    return 0 if report.get("all_passed") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
