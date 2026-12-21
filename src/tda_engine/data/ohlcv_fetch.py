"""Fetch full Quant500 OHLCV panels from Yahoo Finance."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

PRICE_ORDER = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
logger = logging.getLogger(__name__)


def unique_tickers(csv_path: Path | str) -> list[str]:
    frame = pd.read_csv(csv_path, usecols=["ticker"])
    stripped = {str(ticker).strip() for ticker in frame["ticker"].dropna()}
    return sorted(ticker for ticker in stripped if ticker)


def _download_batch(
    batch: list[str],
    *,
    start: str,
    end: str,
    max_retries: int,
    retry_backoff: float,
) -> pd.DataFrame | None:
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            data = yf.download(
                batch,
                start=start,
                end=end,
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
            )
        except Exception as exc:  # noqa: BLE001 - yfinance raises many exception types
            last_error = exc
            data = None
        else:
            if data is not None and not data.empty:
                return data
            last_error = None

        if attempt + 1 < max_retries:
            detail = f": {last_error}" if last_error is not None else " (empty response)"
            logger.warning(
                "Batch %s download attempt %d/%d failed%s",
                batch,
                attempt + 1,
                max_retries,
                detail,
            )
            if retry_backoff > 0:
                time.sleep(retry_backoff * (2**attempt))
    if last_error is not None:
        logger.error(
            "Batch %s download failed after %d attempts: %s",
            batch,
            max_retries,
            last_error,
        )
    else:
        logger.error("Batch %s returned no rows after %d attempts", batch, max_retries)
    return None


def fetch_quant500_ohlcv(
    *,
    earnings_clean: Path,
    output_parquet: Path,
    failed_tickers_csv: Path,
    start: str,
    end: str,
    batch_size: int = 50,
    pause_seconds: float = 1.5,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
) -> tuple[pd.DataFrame, list[str]]:
    """Download OHLCV series for every ticker in the cleaned earnings file.

    ``end`` is passed to yfinance (exclusive). Transient batch failures are
    retried ``max_retries`` times with exponential backoff starting at
    ``retry_backoff`` seconds. Failed or missing tickers are written to
    ``failed_tickers_csv`` and also returned as a list. If no rows are fetched,
    an existing ``output_parquet`` is left untouched and a warning is logged
    because it may be stale.
    """
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")
    if retry_backoff < 0:
        raise ValueError("retry_backoff must be >= 0")

    tickers = unique_tickers(earnings_clean)
    mapping = {ticker.replace(".", "-"): ticker for ticker in tickers}
    yf_tickers = list(mapping)
    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    offsets = range(0, len(yf_tickers), batch_size)
    for batch_index, offset in enumerate(tqdm(offsets)):
        batch = yf_tickers[offset : offset + batch_size]
        data = _download_batch(
            batch,
            start=start,
            end=end,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        if data is None:
            failed.extend(mapping[ticker] for ticker in batch)
        else:
            for yf_ticker in batch:
                original = mapping[yf_ticker]
                if isinstance(data.columns, pd.MultiIndex):
                    if yf_ticker not in data.columns.get_level_values(0):
                        failed.append(original)
                        continue
                    block = data[yf_ticker]
                else:
                    block = data
                block = block.dropna(how="all").copy()
                if block.empty:
                    failed.append(original)
                    continue
                block = block.reset_index()
                block["ticker"] = original
                block.columns = [str(column).lower().replace(" ", "_") for column in block.columns]
                frames.append(block)

        if pause_seconds > 0 and batch_index + 1 < len(offsets):
            time.sleep(pause_seconds)

    if failed:
        failed_tickers_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.Series(failed).to_csv(failed_tickers_csv, index=False, header=["ticker"])

    if not frames:
        if output_parquet.exists():
            logger.warning(
                "Fetch returned no rows; existing OHLCV parquet %s was left unchanged "
                "and may be stale",
                output_parquet,
            )
        return pd.DataFrame(columns=PRICE_ORDER), failed

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.tz_localize(None)
    combined["ticker"] = combined["ticker"].astype("category")
    combined = combined[PRICE_ORDER].sort_values(["ticker", "date"]).reset_index(drop=True)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_parquet, engine="pyarrow", compression="snappy", index=False)
    return combined, failed
