"""Feature: Price, earnings and market-data I/O.

Tests for loading price/earnings CSV and Parquet files and fetching/saving market data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tda_engine.io.earnings import load_earnings
from tda_engine.io.market import fetch_market_data, load_market_data, save_market_data
from tda_engine.io.prices import load_prices

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_prices_csv_sorts_and_filters() -> None:
    """Given a tiny prices CSV fixture with unsorted dates and multiple tickers.
    When load_prices loads the full file and then filters by ticker and date range.
    Then the output has the expected columns, is date-sorted per ticker, and the filtered
    rows match only AAA within the range.
    """
    frame = load_prices(FIXTURES / "prices_tiny.csv")

    assert list(frame.columns) == [
        "ticker",
        "date",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
    ]
    assert frame["ticker"].tolist() == ["AAA", "AAA", "AAA", "BBB", "BBB"]
    assert (
        frame.groupby("ticker", observed=True)["date"]
        .apply(lambda values: values.is_monotonic_increasing)
        .all()
    )

    filtered = load_prices(
        FIXTURES / "prices_tiny.csv",
        tickers=["AAA"],
        start="2020-01-03",
        end="2020-01-06",
    )
    assert len(filtered) == 2
    assert filtered["ticker"].unique().tolist() == ["AAA"]
    assert filtered["date"].tolist() == list(pd.to_datetime(["2020-01-03", "2020-01-06"]))


def test_load_prices_parquet_roundtrip(tmp_path: Path) -> None:
    """Given prices loaded from the CSV fixture and written to a temporary Parquet file.
    When load_prices reads the Parquet file filtered to ticker BBB.
    Then it returns two BBB rows.
    """
    source = load_prices(FIXTURES / "prices_tiny.csv")
    path = tmp_path / "prices.parquet"
    source.to_parquet(path, index=False)

    loaded = load_prices(path, tickers=["BBB"])
    assert len(loaded) == 2
    assert loaded["ticker"].unique().tolist() == ["BBB"]


def test_load_prices_missing_file_raises() -> None:
    """Given a path to a non-existent Parquet file.
    When load_prices is called on that path.
    Then it raises FileNotFoundError.
    """
    with pytest.raises(FileNotFoundError):
        load_prices("does-not-exist.parquet")


def test_load_prices_requires_identifier_columns() -> None:
    """Given a prices CSV and a column selection missing the ticker identifier.
    When load_prices is called with only date and close columns.
    Then it raises ValueError mentioning required columns.
    """
    with pytest.raises(ValueError, match="must include"):
        load_prices(FIXTURES / "prices_tiny.csv", columns=["date", "close"])


def test_load_earnings_preserves_identifiers_and_dates() -> None:
    """Given an earnings CSV fixture with CIKs, tickers and announcement dates.
    When load_earnings loads the full file and then filters to MSFT for 2020.
    Then CIKs remain strings including leading zeros, announcement_date is datetime, and the
    filter returns one during-session row.
    """
    frame = load_earnings(FIXTURES / "earnings_tiny.csv")

    assert frame["cik"].tolist()[0] == "0000320193"
    assert "0000789019" in frame["cik"].tolist()
    assert pd.api.types.is_datetime64_any_dtype(frame["announcement_date"])
    assert frame["ticker"].tolist() == ["AAPL", "AAPL", "AAPL", "MSFT"]

    filtered = load_earnings(
        FIXTURES / "earnings_tiny.csv",
        tickers=["MSFT"],
        start="2020-01-01",
        end="2020-12-31",
    )
    assert len(filtered) == 1
    assert filtered["session"].iloc[0] == "during_session"


def _fake_market_frame(symbols: list[str]) -> pd.DataFrame:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    columns = pd.MultiIndex.from_product(
        [symbols, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]],
        names=["Ticker", "Price"],
    )
    values = np.arange(len(dates) * len(columns), dtype=float).reshape(len(dates), -1) + 100
    frame = pd.DataFrame(values, index=dates, columns=columns)
    return frame.rename_axis("Date")


def test_fetch_market_data_normalizes_multi_symbol_frame(monkeypatch) -> None:
    """Given a fake yfinance download returning a multi-symbol MultiIndex price frame.
    When fetch_market_data downloads ^GSPC and ^VIX.
    Then it returns stacked rows with normalized columns, sorted dates per symbol and
    positive closes.
    """
    import yfinance

    symbols = ["^GSPC", "^VIX"]
    monkeypatch.setattr(yfinance, "download", lambda *args, **kwargs: _fake_market_frame(symbols))

    frame = fetch_market_data(symbols, start="2024-01-01", end="2024-02-01")

    assert len(frame) == 4
    assert sorted(frame["symbol"].unique().tolist()) == sorted(symbols)
    assert {"date", "open", "high", "low", "close", "adj_close", "volume"}.issubset(frame.columns)
    assert (
        frame.groupby("symbol", observed=True)["date"]
        .apply(lambda values: values.is_monotonic_increasing)
        .all()
    )
    assert frame["close"].gt(0).all()


def test_fetch_market_data_handles_single_flat_symbol(monkeypatch) -> None:
    """Given a fake yfinance download returning a flat single-symbol price frame.
    When fetch_market_data downloads ^GSPC.
    Then the result has two ^GSPC rows with closes matching the fixture values.
    """
    import yfinance

    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    flat = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Adj Close": [101.0, 102.0],
            "Volume": [10.0, 11.0],
        },
        index=dates.rename("Date"),
    )
    monkeypatch.setattr(yfinance, "download", lambda *args, **kwargs: flat)

    frame = fetch_market_data(["^GSPC"], start="2024-01-01", end="2024-02-01")

    assert frame["symbol"].tolist() == ["^GSPC", "^GSPC"]
    assert frame["close"].tolist() == [101.0, 102.0]


def test_fetch_market_data_drops_empty_placeholder_rows(monkeypatch) -> None:
    """Given a fake yfinance frame containing an all-NaN placeholder date row.
    When fetch_market_data downloads ^GSPC.
    Then the placeholder row is dropped and only two valid rows with non-null closes remain.
    """
    import yfinance

    symbols = ["^GSPC"]
    frame = _fake_market_frame(symbols)
    placeholder = pd.DataFrame(
        np.nan,
        index=pd.DatetimeIndex([pd.Timestamp("2024-01-04")], name="Date"),
        columns=frame.columns,
    )
    frame = pd.concat([frame, placeholder])
    monkeypatch.setattr(yfinance, "download", lambda *args, **kwargs: frame)

    result = fetch_market_data(symbols, start="2024-01-01", end="2024-02-01")

    assert len(result) == 2
    assert result["close"].notna().all()


def test_market_data_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Given a two-symbol market DataFrame saved to a temporary Parquet path.
    When load_market_data reads it back filtered to ^VIX.
    Then one row is returned with close equal to 14.0.
    """
    frame = pd.DataFrame(
        {
            "symbol": ["^GSPC", "^VIX"],
            "date": pd.to_datetime(["2024-01-02", "2024-01-02"]),
            "close": [4800.0, 14.0],
        }
    )
    path = tmp_path / "external" / "market.parquet"
    save_market_data(frame, path)

    loaded = load_market_data(path, symbol="^VIX")
    assert len(loaded) == 1
    assert loaded["close"].iloc[0] == 14.0


def test_fetch_market_data_raises_for_missing_requested_symbol(monkeypatch) -> None:
    """Given a fake yfinance download that returns only ^GSPC while both ^GSPC and ^VIX are
    requested.
    When fetch_market_data runs.
    Then it raises RuntimeError mentioning the missing ^VIX symbol.
    """
    import yfinance

    monkeypatch.setattr(
        yfinance,
        "download",
        lambda *args, **kwargs: _fake_market_frame(["^GSPC"]),
    )

    with pytest.raises(RuntimeError, match="\\^VIX"):
        fetch_market_data(["^GSPC", "^VIX"], start="2024-01-01", end="2024-02-01")


def test_fetch_market_data_retries_transient_download_failure(monkeypatch) -> None:
    """Given a fake yfinance download that raises ConnectionError twice before succeeding.
    When fetch_market_data runs with max_retries=3 and zero backoff.
    Then it makes three download attempts and returns two rows.
    """
    import yfinance

    calls: list[int] = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("temporary failure")
        return _fake_market_frame(["^GSPC"])

    monkeypatch.setattr(yfinance, "download", flaky)

    frame = fetch_market_data(
        ["^GSPC"],
        start="2024-01-01",
        end="2024-02-01",
        max_retries=3,
        retry_backoff=0.0,
    )

    assert len(calls) == 3
    assert len(frame) == 2


def test_fetch_market_data_gives_up_after_retries(monkeypatch) -> None:
    """Given a fake yfinance download that always raises ConnectionError.
    When fetch_market_data runs with max_retries=2 and zero backoff.
    Then it raises RuntimeError matching the failure message after two attempts.
    """
    import yfinance

    calls: list[int] = []

    def always_fail(*args, **kwargs):
        calls.append(1)
        raise ConnectionError("permanent failure")

    monkeypatch.setattr(yfinance, "download", always_fail)

    with pytest.raises(RuntimeError, match="permanent failure"):
        fetch_market_data(
            ["^GSPC"],
            start="2024-01-01",
            end="2024-02-01",
            max_retries=2,
            retry_backoff=0.0,
        )
    assert len(calls) == 2
