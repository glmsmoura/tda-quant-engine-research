"""Console entry points for dataset preparation and manifest tooling."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from tda_engine.config import load_config
from tda_engine.data.earnings_raw import extract_earnings_data
from tda_engine.data.ohlcv_fetch import fetch_quant500_ohlcv
from tda_engine.io.manifest import check_manifest, write_manifest
from tda_engine.pipeline import build_phase0_dataset


def build_dataset_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tda-build-dataset",
        description="Build the Phase 0 dataset: clean prices/earnings, labels and reports.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run the pipeline without writing processed files and reports.",
    )
    args = parser.parse_args(argv)

    config = load_config()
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
        print(f"  reports: {config.paths.reports}")
    return 0


def fetch_market_main(argv: Sequence[str] | None = None) -> int:
    from tda_engine.io.market import fetch_market_data, save_market_data

    parser = argparse.ArgumentParser(
        prog="tda-fetch-market",
        description="Fetch external market series (S&P 500, VIX) used as baselines.",
    )
    parser.add_argument("--start", default=None, help="Start date (inclusive).")
    parser.add_argument("--end", default=None, help="End date (exclusive for yfinance).")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Symbols to fetch. Defaults to config/parameters.yaml.",
    )
    args = parser.parse_args(argv)

    config = load_config()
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
    return 0


def extract_earnings_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tda-extract-earnings",
        description="Extract cleaned earnings announcements from the raw CSV.",
    )
    parser.parse_args(argv)
    config = load_config()
    result = extract_earnings_data(config.paths.earnings_raw, config.paths.earnings_clean)
    print(
        f"Extracted {result['total_rows']:,} filings from "
        f"{result['unique_companies']:,} companies to {result['output_file']}"
    )
    return 0


def fetch_ohlcv_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tda-fetch-ohlcv",
        description="Fetch the full Quant500 OHLCV panel from Yahoo Finance.",
    )
    parser.add_argument("--start", default=None, help="Start date (inclusive).")
    parser.add_argument(
        "--end",
        default=None,
        help="End date (exclusive, matching yfinance semantics).",
    )
    args = parser.parse_args(argv)

    config = load_config()
    start = args.start or config.market.start
    end = args.end or config.market.end
    combined, failed = fetch_quant500_ohlcv(
        earnings_clean=config.paths.earnings_clean,
        output_parquet=config.paths.prices_parquet,
        failed_tickers_csv=config.paths.failed_tickers,
        start=start,
        end=end,
    )
    print(f"Saved {len(combined):,} rows ({len(failed)} failed tickers)")
    return 0


def make_manifest_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tda-make-manifest",
        description="Generate or verify data/manifest.json checksums and row counts.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing manifest against files; exit 1 on drift.",
    )
    args = parser.parse_args(argv)

    if args.check:
        report = check_manifest()
        if report.ok:
            print("Manifest check OK")
            return 0
        for problem in report.problems:
            print(f"ERROR: {problem}")
        return 1

    output = write_manifest()
    print(f"Wrote {output}")
    return 0
