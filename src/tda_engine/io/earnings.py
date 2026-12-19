"""Load and filter SEC earnings announcement data."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

EARNINGS_COLUMNS: tuple[str, ...] = (
    "cik",
    "ticker",
    "company",
    "announcement_date",
    "session",
    "time_et",
    "filing_date",
    "accepted_raw",
    "time_convention",
    "date_source",
    "date_uncertain",
    "form",
    "items",
    "rule",
    "accession_number",
    "sec_url",
)

_DTYPES = {
    "cik": "string",
    "ticker": "string",
    "company": "string",
    "session": "string",
    "time_et": "string",
    "accepted_raw": "string",
    "time_convention": "string",
    "date_source": "string",
    "date_uncertain": "string",
    "form": "string",
    "items": "string",
    "accession_number": "string",
    "sec_url": "string",
}


def load_earnings(
    path: Path | str,
    *,
    tickers: Iterable[str] | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load earnings announcements from CSV.

    ``start`` and ``end`` filter on ``announcement_date`` (inclusive). The
    ``cik`` and ``ticker`` identifiers are kept as strings to avoid losing
    leading zeros.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Earnings file not found: {source}")

    selected = list(columns) if columns is not None else list(EARNINGS_COLUMNS)
    missing = {"cik", "ticker", "announcement_date"}.difference(selected)
    if missing:
        raise ValueError(f"columns must include {sorted(missing)}")

    parse_dates = [
        column for column in ("announcement_date", "filing_date") if column in selected
    ]
    dtypes = {key: value for key, value in _DTYPES.items() if key in selected}

    frame = pd.read_csv(
        source,
        usecols=selected,
        dtype=dtypes,
        parse_dates=parse_dates,
    )

    frame["ticker"] = frame["ticker"].astype(str).str.strip()
    if tickers is not None:
        wanted = {str(ticker) for ticker in tickers}
        frame = frame[frame["ticker"].isin(wanted)]
    if start is not None:
        frame = frame[frame["announcement_date"] >= pd.Timestamp(start)]
    if end is not None:
        frame = frame[frame["announcement_date"] <= pd.Timestamp(end)]

    return frame.sort_values(["ticker", "announcement_date"]).reset_index(drop=True)
