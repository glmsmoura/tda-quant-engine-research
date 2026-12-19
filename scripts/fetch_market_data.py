#!/usr/bin/env python3
"""Fetch external market series (S&P 500, VIX) used as baselines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tda_engine.config import load_config  # noqa: E402
from tda_engine.io.market import fetch_market_data, save_market_data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=None, help="Start date (inclusive).")
    parser.add_argument("--end", default=None, help="End date (exclusive for yfinance).")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Symbols to fetch. Defaults to config/parameters.yaml.",
    )
    args = parser.parse_args()

    config = load_config(ROOT)
    symbols = tuple(args.symbols) if args.symbols else config.market.symbols
    start = args.start or config.market.start
    end = args.end or config.market.end

    frame = fetch_market_data(symbols, start=start, end=end)
    save_market_data(frame, config.paths.market_data)

    print(f"Saved {len(frame):,} rows to {config.paths.market_data}")
    for symbol, block in frame.groupby("symbol", observed=True):
        print(
            f"  {symbol}: {len(block):,} rows, "
            f"{block['date'].min().date()} -> {block['date'].max().date()}"
        )


if __name__ == "__main__":
    main()
