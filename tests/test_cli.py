"""Feature: Console entry points for earnings extraction and OHLCV fetching.

Tests for console entry points.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tda_engine import cli


def _fake_config(tmp_path: Path) -> SimpleNamespace:
    paths = SimpleNamespace(
        earnings_raw=tmp_path / "raw.csv",
        earnings_clean=tmp_path / "clean.csv",
        prices_parquet=tmp_path / "prices.parquet",
        failed_tickers=tmp_path / "failed.csv",
    )
    market = SimpleNamespace(start="2003-01-01", end="2026-12-31")
    return SimpleNamespace(paths=paths, market=market)


def test_extract_earnings_main_success(tmp_path: Path, monkeypatch, capsys) -> None:
    """Given a fake config and patched earnings extraction returning summary counts.
    When extract_earnings_main is called with no arguments.
    Then it returns 0, passes configured raw and clean paths to extraction, and prints the
    counts.
    """
    config = _fake_config(tmp_path)
    calls: list[tuple[Path, Path]] = []

    def fake_extract(source: Path, destination: Path) -> dict:
        calls.append((source, destination))
        return {
            "total_rows": 7,
            "unique_companies": 3,
            "output_file": str(destination),
        }

    monkeypatch.setattr(cli, "load_config", lambda: config)
    monkeypatch.setattr(cli, "extract_earnings_data", fake_extract)

    assert cli.extract_earnings_main([]) == 0
    assert calls == [(config.paths.earnings_raw, config.paths.earnings_clean)]
    output = capsys.readouterr().out
    assert "7" in output and "3" in output


def test_extract_earnings_main_help(capsys) -> None:
    """Given the extract_earnings_main CLI.
    When invoked with --help.
    Then it exits with code 0 and prints usage text.
    """
    with pytest.raises(SystemExit) as excinfo:
        cli.extract_earnings_main(["--help"])

    assert excinfo.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_fetch_ohlcv_main_success(tmp_path: Path, monkeypatch, capsys) -> None:
    """Given a fake config and patched OHLCV fetch returning a 12-row frame and one failed
    ticker.
    When fetch_ohlcv_main is called with explicit start and end dates.
    Then it returns 0, passes configured paths and date range to the fetcher, and prints the
    counts.
    """
    config = _fake_config(tmp_path)
    captured: dict = {}

    class FakeFrame:
        def __len__(self) -> int:
            return 12

    def fake_fetch(**kwargs):
        captured.update(kwargs)
        return FakeFrame(), ["ZZZ"]

    monkeypatch.setattr(cli, "load_config", lambda: config)
    monkeypatch.setattr(cli, "fetch_quant500_ohlcv", fake_fetch)

    code = cli.fetch_ohlcv_main(["--start", "2020-01-01", "--end", "2021-01-01"])

    assert code == 0
    assert captured == {
        "earnings_clean": config.paths.earnings_clean,
        "output_parquet": config.paths.prices_parquet,
        "failed_tickers_csv": config.paths.failed_tickers,
        "start": "2020-01-01",
        "end": "2021-01-01",
    }
    output = capsys.readouterr().out
    assert "12" in output and "1" in output


def test_fetch_ohlcv_main_help_documents_exclusive_end(capsys) -> None:
    """Given the fetch_ohlcv_main CLI.
    When invoked with --help.
    Then it exits with code 0 and documents that the end date is exclusive.
    """
    with pytest.raises(SystemExit) as excinfo:
        cli.fetch_ohlcv_main(["--help"])

    assert excinfo.value.code == 0
    output = capsys.readouterr().out
    assert "exclusive" in output.lower()
