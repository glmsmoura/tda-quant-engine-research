"""Fetch and load external market series such as the S&P 500 and VIX."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

MARKET_COLUMNS: tuple[str, ...] = (
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
)


def _normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.reset_index()
    frame.columns = [str(column).strip().lower().replace(" ", "_") for column in frame.columns]
    return frame


def fetch_market_data(
    symbols: Sequence[str],
    start: str,
    end: str,
    *,
    auto_adjust: bool = False,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
) -> pd.DataFrame:
    """Download daily market series from Yahoo Finance.

    Returns a long frame with one row per ``(symbol, date)``. ``end`` is passed
    to yfinance, which treats it as exclusive; callers should pass a date after
    the last observation they need. Transient download failures are retried up
    to ``max_retries`` times with exponential backoff starting at
    ``retry_backoff`` seconds. Every requested symbol must produce data;
    missing symbols raise ``RuntimeError`` naming them instead of being
    silently skipped.
    """
    import yfinance as yf

    symbols = list(symbols)
    if not symbols:
        raise ValueError("At least one symbol is required")
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")
    if retry_backoff < 0:
        raise ValueError("retry_backoff must be >= 0")

    raw = None
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            candidate = yf.download(
                symbols,
                start=start,
                end=end,
                auto_adjust=auto_adjust,
                group_by="ticker",
                progress=False,
                threads=True,
            )
        except Exception as exc:
            last_error = exc
            if attempt + 1 < max_retries:
                if retry_backoff > 0:
                    time.sleep(retry_backoff * (2**attempt))
                continue
            raise RuntimeError(
                f"Yahoo Finance download failed after {max_retries} attempts: {exc}"
            ) from exc
        raw = candidate
        if raw is not None and not raw.empty:
            break
        if attempt + 1 < max_retries and retry_backoff > 0:
            time.sleep(retry_backoff * (2**attempt))

    if raw is None or raw.empty:
        detail = f": {last_error}" if last_error is not None else ""
        raise RuntimeError(f"No market data returned for {symbols}{detail}")

    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for symbol in symbols:
        if isinstance(raw.columns, pd.MultiIndex):
            if symbol not in raw.columns.get_level_values(0):
                missing.append(symbol)
                continue
            block = raw[symbol].copy()
        else:
            block = raw.copy()

        block = _normalise_columns(block)
        if "date" not in block.columns:
            raise ValueError(f"Missing date column for {symbol}")
        value_columns = [
            column
            for column in ("open", "high", "low", "close", "adj_close", "volume")
            if column in block.columns
        ]
        if value_columns:
            block = block.dropna(how="all", subset=value_columns)
        if block.empty:
            missing.append(symbol)
            continue
        block["symbol"] = symbol
        frames.append(block)

    if missing:
        raise RuntimeError(f"Missing market data for requested symbols: {', '.join(missing)}")
    if not frames:
        raise RuntimeError(f"No usable blocks returned for {symbols}")

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    available = [column for column in MARKET_COLUMNS if column in combined.columns]
    combined = combined[available]
    return combined.sort_values(["symbol", "date"]).reset_index(drop=True)


def load_market_data(path: Path | str, *, symbol: str | None = None) -> pd.DataFrame:
    """Load a previously saved long market-data frame."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Market data not found: {source}")
    frame = pd.read_parquet(source)
    frame["date"] = pd.to_datetime(frame["date"])
    if symbol is not None:
        frame = frame[frame["symbol"] == symbol]
    return frame.sort_values(["symbol", "date"]).reset_index(drop=True)


def save_market_data(frame: pd.DataFrame, path: Path | str) -> None:
    """Persist a long market-data frame as Parquet."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(destination, index=False)
