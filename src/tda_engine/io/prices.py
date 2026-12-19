"""Load and filter OHLCV price data."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

PRICE_COLUMNS: tuple[str, ...] = (
    "ticker",
    "date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
)


def load_prices(
    path: Path | str,
    *,
    tickers: Iterable[str] | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load OHLCV data from Parquet or CSV.

    The returned frame is sorted by ``ticker`` and ``date`` and has a plain
    string ``ticker`` column, which keeps downstream group operations stable.
    ``start`` and ``end`` are inclusive.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Price file not found: {source}")

    selected = list(columns) if columns is not None else list(PRICE_COLUMNS)
    missing = {"ticker", "date"}.difference(selected)
    if missing:
        raise ValueError(f"columns must include {sorted(missing)}")

    if source.suffix == ".parquet":
        frame = pd.read_parquet(source, columns=selected)
    elif source.suffix == ".csv":
        frame = pd.read_csv(source, usecols=selected)
    else:
        raise ValueError(f"Unsupported price format: {source.suffix}")

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["ticker"] = frame["ticker"].astype(str)

    if tickers is not None:
        wanted = {str(ticker) for ticker in tickers}
        frame = frame[frame["ticker"].isin(wanted)]
    if start is not None:
        frame = frame[frame["date"] >= pd.Timestamp(start)]
    if end is not None:
        frame = frame[frame["date"] <= pd.Timestamp(end)]

    return frame.sort_values(["ticker", "date"]).reset_index(drop=True)
