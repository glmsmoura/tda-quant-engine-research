"""Feature: Quant500 OHLCV panel fetcher.

Tests for ticker extraction and fetching, saving and failure handling of OHLCV panels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tda_engine.data import ohlcv_fetch
from tda_engine.data.ohlcv_fetch import PRICE_ORDER, fetch_quant500_ohlcv, unique_tickers


def _write_tickers(path: Path, tickers: list[str]) -> Path:
    path.write_text("ticker\n" + "\n".join(tickers) + "\n", encoding="utf-8")
    return path


def _multiindex_frame(symbols: list[str]) -> pd.DataFrame:
    dates = pd.to_datetime(["2024-01-03", "2024-01-02"])
    columns = pd.MultiIndex.from_product(
        [symbols, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]],
        names=["Ticker", "Price"],
    )
    values = np.arange(len(dates) * len(columns), dtype=float).reshape(len(dates), -1) + 100
    frame = pd.DataFrame(values, index=dates.rename("Date"), columns=columns)
    return frame.sort_index()


def test_unique_tickers_strips_sorts_and_deduplicates(tmp_path: Path) -> None:
    """Given a ticker CSV with whitespace, duplicates and a blank line.
    When unique_tickers reads the file.
    Then it returns sorted, stripped, deduplicated non-empty tickers AAA, BBB and CCC.
    """
    path = _write_tickers(
        tmp_path / "earnings.csv",
        [" BBB ", "AAA", "AAA", " AAA ", " CCC", "   "],
    )

    assert unique_tickers(path) == ["AAA", "BBB", "CCC"]


def test_fetch_quant500_ohlcv_retries_and_records_missing_symbol(
    tmp_path: Path, monkeypatch
) -> None:
    """Given a ticker file with AAA, BBB and ZZZ and a download that fails once then returns
    only AAA and BBB.
    When fetch_quant500_ohlcv runs with retries enabled.
    Then it retries, records ZZZ as failed, and saves a sorted categorical panel of four
    rows with PRICE_ORDER columns and typed fields.
    """
    earnings = _write_tickers(tmp_path / "earnings.csv", ["AAA", "BBB", "ZZZ"])
    output = tmp_path / "prices.parquet"
    failed_csv = tmp_path / "failed.csv"
    calls: list[int] = []

    def flaky_download(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("temporary failure")
        return _multiindex_frame(["AAA", "BBB"])

    monkeypatch.setattr(ohlcv_fetch.yf, "download", flaky_download)

    combined, failed = fetch_quant500_ohlcv(
        earnings_clean=earnings,
        output_parquet=output,
        failed_tickers_csv=failed_csv,
        start="2024-01-01",
        end="2024-02-01",
        batch_size=10,
        pause_seconds=0.0,
        max_retries=2,
        retry_backoff=0.0,
    )

    assert len(calls) == 2
    assert failed == ["ZZZ"]
    assert list(combined.columns) == PRICE_ORDER
    assert str(combined["ticker"].dtype) == "category"
    assert len(combined) == 4
    assert combined[["ticker", "date"]].equals(
        combined[["ticker", "date"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    )
    saved = pd.read_parquet(output)
    assert list(saved.columns) == PRICE_ORDER
    assert str(saved["ticker"].dtype) == "category"
    assert pd.api.types.is_datetime64_any_dtype(saved["date"])
    for column in ("open", "high", "low", "close", "adj_close", "volume"):
        assert pd.api.types.is_numeric_dtype(saved[column]), column
    assert set(saved["ticker"].astype(str).unique()) == {"AAA", "BBB"}
    assert pd.read_csv(failed_csv)["ticker"].tolist() == ["ZZZ"]


def test_fetch_quant500_ohlcv_handles_empty_frame(tmp_path: Path, monkeypatch) -> None:
    """Given a ticker file with AAA and BBB and a download returning an empty DataFrame.
    When fetch_quant500_ohlcv runs.
    Then it retries the batch, returns an empty PRICE_ORDER frame, marks both tickers failed
    and writes no output Parquet.
    """
    earnings = _write_tickers(tmp_path / "earnings.csv", ["AAA", "BBB"])
    output = tmp_path / "prices.parquet"
    failed_csv = tmp_path / "failed.csv"
    calls: list[int] = []

    def empty_download(*args, **kwargs):
        calls.append(1)
        return pd.DataFrame()

    monkeypatch.setattr(ohlcv_fetch.yf, "download", empty_download)

    combined, failed = fetch_quant500_ohlcv(
        earnings_clean=earnings,
        output_parquet=output,
        failed_tickers_csv=failed_csv,
        start="2024-01-01",
        end="2024-02-01",
        batch_size=10,
        pause_seconds=0.0,
        max_retries=2,
        retry_backoff=0.0,
    )

    assert len(calls) == 2
    assert combined.empty
    assert list(combined.columns) == PRICE_ORDER
    assert failed == ["AAA", "BBB"]
    assert not output.exists()
    assert pd.read_csv(failed_csv)["ticker"].tolist() == ["AAA", "BBB"]


def test_fetch_quant500_ohlcv_retries_exhausted_marks_batch_failed(
    tmp_path: Path, monkeypatch
) -> None:
    """Given a ticker file with AAA and a download that always raises ConnectionError.
    When fetch_quant500_ohlcv runs with max_retries=2.
    Then it attempts twice, returns an empty frame and marks AAA as failed.
    """
    earnings = _write_tickers(tmp_path / "earnings.csv", ["AAA"])
    calls: list[int] = []

    def always_fail(*args, **kwargs):
        calls.append(1)
        raise ConnectionError("network down")

    monkeypatch.setattr(ohlcv_fetch.yf, "download", always_fail)

    combined, failed = fetch_quant500_ohlcv(
        earnings_clean=earnings,
        output_parquet=tmp_path / "prices.parquet",
        failed_tickers_csv=tmp_path / "failed.csv",
        start="2024-01-01",
        end="2024-02-01",
        batch_size=10,
        pause_seconds=0.0,
        max_retries=2,
        retry_backoff=0.0,
    )

    assert len(calls) == 2
    assert combined.empty
    assert failed == ["AAA"]


def test_fetch_quant500_ohlcv_total_failure_warns_about_existing_output(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """Given a stale output Parquet file and a download that always fails.
    When fetch_quant500_ohlcv runs under WARNING log capture.
    Then it returns an empty frame, marks AAA failed, leaves the stale output untouched and
    logs a warning naming stale and the output path.
    """
    earnings = _write_tickers(tmp_path / "earnings.csv", ["AAA"])
    output = tmp_path / "prices.parquet"
    failed_csv = tmp_path / "failed.csv"
    stale = pd.DataFrame({"stale": [1, 2]})
    stale.to_parquet(output, index=False)

    def always_fail(*args, **kwargs):
        raise ConnectionError("network down")

    monkeypatch.setattr(ohlcv_fetch.yf, "download", always_fail)

    with caplog.at_level("WARNING"):
        combined, failed = fetch_quant500_ohlcv(
            earnings_clean=earnings,
            output_parquet=output,
            failed_tickers_csv=failed_csv,
            start="2024-01-01",
            end="2024-02-01",
            batch_size=10,
            pause_seconds=0.0,
            max_retries=1,
            retry_backoff=0.0,
        )

    assert combined.empty
    assert failed == ["AAA"]
    assert output.exists()
    pd.testing.assert_frame_equal(pd.read_parquet(output), stale)
    assert "stale" in caplog.text.lower()
    assert str(output) in caplog.text
    assert pd.read_csv(failed_csv)["ticker"].tolist() == ["AAA"]


def test_pause_seconds_only_sleeps_between_batches(tmp_path: Path, monkeypatch) -> None:
    """Given two tickers fetched one per batch with pause_seconds=1.5 and a patched sleep.
    When fetch_quant500_ohlcv completes.
    Then no tickers fail, four rows are returned, and sleep is called once with 1.5 between
    batches.
    """
    earnings = _write_tickers(tmp_path / "earnings.csv", ["AAA", "BBB"])
    sleeps: list[float] = []

    def download(batch, **kwargs):
        return _multiindex_frame(list(batch))

    monkeypatch.setattr(ohlcv_fetch.yf, "download", download)
    monkeypatch.setattr(ohlcv_fetch.time, "sleep", lambda seconds: sleeps.append(seconds))

    combined, failed = fetch_quant500_ohlcv(
        earnings_clean=earnings,
        output_parquet=tmp_path / "prices.parquet",
        failed_tickers_csv=tmp_path / "failed.csv",
        start="2024-01-01",
        end="2024-02-01",
        batch_size=1,
        pause_seconds=1.5,
        max_retries=1,
        retry_backoff=0.0,
    )

    assert failed == []
    assert len(combined) == 4
    assert sleeps == [1.5]
