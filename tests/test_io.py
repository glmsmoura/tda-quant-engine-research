"""Tests for price, earnings and market-data I/O."""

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
    source = load_prices(FIXTURES / "prices_tiny.csv")
    path = tmp_path / "prices.parquet"
    source.to_parquet(path, index=False)

    loaded = load_prices(path, tickers=["BBB"])
    assert len(loaded) == 2
    assert loaded["ticker"].unique().tolist() == ["BBB"]


def test_load_prices_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_prices("does-not-exist.parquet")


def test_load_prices_requires_identifier_columns() -> None:
    with pytest.raises(ValueError, match="must include"):
        load_prices(FIXTURES / "prices_tiny.csv", columns=["date", "close"])


def test_load_earnings_preserves_identifiers_and_dates() -> None:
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
    import yfinance

    monkeypatch.setattr(
        yfinance,
        "download",
        lambda *args, **kwargs: _fake_market_frame(["^GSPC"]),
    )

    with pytest.raises(RuntimeError, match="\\^VIX"):
        fetch_market_data(["^GSPC", "^VIX"], start="2024-01-01", end="2024-02-01")


def test_fetch_market_data_retries_transient_download_failure(monkeypatch) -> None:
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
