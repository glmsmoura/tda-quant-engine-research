"""Tests for earnings de-duplication and trading-date alignment."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tda_engine.data.earnings import dedup_earnings, effective_trading_date
from tda_engine.io.earnings import load_earnings
from tests.conftest import earnings_row

FIXTURES = Path(__file__).parent / "fixtures"


def test_dedup_prefers_original_8k_and_counts_filings(make_earnings) -> None:
    first = earnings_row(
        form="8-K/A",
        filing_date=pd.Timestamp("2020-01-29"),
        accepted_raw="2020-01-29T21:31:00.000Z",
        accession_number="amended",
    )
    second = earnings_row(
        form="8-K",
        filing_date=pd.Timestamp("2020-01-28"),
        accepted_raw="2020-01-28T21:30:00.000Z",
        accession_number="original",
    )
    third = earnings_row(
        announcement_date=pd.Timestamp("2020-04-30"),
        session="before_open",
        accession_number="q2",
    )

    deduplicated = dedup_earnings(make_earnings([first, second, third]))

    assert len(deduplicated) == 2
    january = deduplicated.loc[
        deduplicated["announcement_date"] == pd.Timestamp("2020-01-28")
    ].iloc[0]
    assert january["form"] == "8-K"
    assert january["accession_number"] == "original"
    assert january["n_filings"] == 2
    assert deduplicated["n_filings"].sum() == 3


def test_dedup_fixture_collapses_amended_filing() -> None:
    frame = load_earnings(FIXTURES / "earnings_tiny.csv")

    deduplicated = dedup_earnings(frame)

    assert len(frame) == 4
    assert len(deduplicated) == 3
    row = deduplicated.loc[
        (deduplicated["ticker"] == "AAPL")
        & (deduplicated["announcement_date"] == pd.Timestamp("2020-01-28"))
    ].iloc[0]
    assert row["form"] == "8-K"
    assert row["n_filings"] == 2


def test_effective_trading_date_session_mapping(make_earnings) -> None:
    trading_days = pd.bdate_range("2020-01-06", periods=12)  # Jan 6 - Jan 21
    trading_days = trading_days[trading_days != pd.Timestamp("2020-01-20")]  # holiday
    rows = [
        earnings_row(
            event_id=1, announcement_date=pd.Timestamp("2020-01-06"), session="before_open"
        ),
        earnings_row(
            event_id=2, announcement_date=pd.Timestamp("2020-01-07"), session="during_session"
        ),
        earnings_row(
            event_id=3, announcement_date=pd.Timestamp("2020-01-08"), session="after_close"
        ),
        earnings_row(
            event_id=4, announcement_date=pd.Timestamp("2020-01-10"), session="after_close"
        ),
        earnings_row(
            event_id=5, announcement_date=pd.Timestamp("2020-01-11"), session="before_open"
        ),
        earnings_row(
            event_id=6, announcement_date=pd.Timestamp("2020-01-12"), session="unknown"
        ),
        earnings_row(
            event_id=7, announcement_date=pd.Timestamp("2020-01-20"), session="before_open"
        ),
        earnings_row(
            event_id=8, announcement_date=pd.Timestamp("2020-01-17"), session="after_close"
        ),
        earnings_row(
            event_id=9, announcement_date=pd.Timestamp("2020-01-21"), session="after_close"
        ),
    ]
    frame = make_earnings(rows)

    mapped = effective_trading_date(frame, trading_days).set_index("event_id")

    assert mapped.loc[1, "effective_date"] == pd.Timestamp("2020-01-06")
    assert mapped.loc[2, "effective_date"] == pd.Timestamp("2020-01-07")
    assert mapped.loc[3, "effective_date"] == pd.Timestamp("2020-01-09")
    assert mapped.loc[4, "effective_date"] == pd.Timestamp("2020-01-13")
    assert mapped.loc[5, "effective_date"] == pd.Timestamp("2020-01-13")
    assert mapped.loc[6, "effective_date"] == pd.Timestamp("2020-01-13")
    assert mapped.loc[7, "effective_date"] == pd.Timestamp("2020-01-21")
    assert mapped.loc[8, "effective_date"] == pd.Timestamp("2020-01-21")
    assert pd.isna(mapped.loc[9, "effective_date"])
    assert bool(mapped.loc[9, "effective_date_missing"]) is True
    assert bool(mapped.loc[8, "effective_date_missing"]) is False


def test_effective_trading_date_requires_trading_days(make_earnings) -> None:
    with pytest.raises(ValueError, match="at least one date"):
        effective_trading_date(make_earnings(), [])
