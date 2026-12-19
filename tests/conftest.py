"""Shared fixtures and synthetic data factories for the test suite."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def make_prices():
    """Factory for clean synthetic OHLCV frames on business days."""

    def _make(
        tickers: Iterable[str] = ("AAA", "BBB"),
        periods: int = 10,
        start: str = "2020-01-01",
        base: float = 100.0,
    ) -> pd.DataFrame:
        dates = pd.bdate_range(start, periods=periods)
        frames = []
        for position, ticker in enumerate(tickers):
            prices = base + 10.0 * position + np.arange(periods, dtype=float)
            frames.append(
                pd.DataFrame(
                    {
                        "ticker": ticker,
                        "date": dates,
                        "open": prices,
                        "high": prices + 1.0,
                        "low": prices - 1.0,
                        "close": prices,
                        "adj_close": prices,
                        "volume": np.full(periods, 1000.0),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    return _make


def earnings_row(**overrides) -> dict:
    """Default earnings row matching the source schema."""
    row = {
        "cik": "0000320193",
        "ticker": "AAPL",
        "company": "APPLE INC",
        "announcement_date": pd.Timestamp("2020-01-28"),
        "session": "after_close",
        "time_et": "16:30",
        "filing_date": pd.Timestamp("2020-01-28"),
        "accepted_raw": "2020-01-28T21:30:00.000Z",
        "time_convention": "utc",
        "date_source": "reportDate",
        "date_uncertain": "no",
        "form": "8-K",
        "items": "2.02",
        "rule": "2.02",
        "accession_number": "0000320193-20-000010",
        "sec_url": "https://www.sec.gov/example",
    }
    row.update(overrides)
    return row


@pytest.fixture
def make_earnings():
    """Factory for synthetic earnings frames."""

    def _make(rows: list[dict] | None = None) -> pd.DataFrame:
        payload = rows if rows is not None else [earnings_row()]
        return pd.DataFrame(payload)

    return _make
