#!/usr/bin/env python3
"""Build the Phase 0 dataset: clean prices/earnings, labels and reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tda_engine.config import load_config  # noqa: E402
from tda_engine.pipeline import build_phase0_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run the pipeline without writing processed files and reports.",
    )
    args = parser.parse_args()

    config = load_config(ROOT)
    result = build_phase0_dataset(config, write=not args.no_write)

    print("Phase 0 dataset")
    print(f"  prices: {len(result.prices):,} rows")
    print(f"  earnings: {len(result.earnings):,} rows")
    print(f"  excluded tickers: {len(result.exclusions):,}")
    print(f"  index: {result.index_level.name}")
    print(
        "  event rate "
        f"(H={config.labels.horizon_days}, delta={config.labels.drawdown_threshold:.0%}): "
        f"{result.labels['label'].mean():.2%}"
    )
    print(f"  price validation ok: {result.price_report.ok}")
    print(f"  earnings validation ok: {result.earnings_report.ok}")
    if not args.no_write:
        print(f"  reports: {config.paths.root / 'reports'}")


if __name__ == "__main__":
    main()
