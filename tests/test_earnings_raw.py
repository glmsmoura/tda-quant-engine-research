"""Feature: Raw earnings CSV extraction and validation.

Tests for raw earnings CSV extraction.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from tda_engine.data.earnings_raw import FIELDNAMES, extract_earnings_data


def _csv_row(values: list[str]) -> str:
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerow(values)
    return buffer.getvalue()


def _valid_values(**overrides: str) -> list[str]:
    values = [
        "0000320193",
        "AAPL",
        "APPLE INC",
        "2020-01-28",
        "after_close",
        "16:30",
        "2020-01-28",
        "2020-01-28T21:30:00.000Z",
        "utc",
        "reportDate",
        "no",
        "8-K",
        "2.02",
        "2.02",
        "0000320193-20-000010",
        "https://www.sec.gov/example",
    ]
    for index, name in enumerate(FIELDNAMES):
        if name in overrides:
            values[index] = overrides[name]
    return values


def test_extract_earnings_skips_comments_short_and_invalid_rows(tmp_path: Path) -> None:
    """Given a raw earnings CSV with comments, quoted commas, short rows, and invalid or empty
    CIKs.
    When extract_earnings_data runs.
    Then only the two valid rows are written with the expected FIELDNAMES, unquoted company
    value, and summary counts.
    """
    source = tmp_path / "raw_earnings.csv"
    destination = tmp_path / "clean" / "earnings.csv"
    lines = [
        "# leading comment",
        "# another comment with commas, inside",
        ",".join(FIELDNAMES) + "\n",
        _csv_row(_valid_values(company='APPLE "INC", CORP')),
        _csv_row(_valid_values(cik="0000789019", ticker="MSFT", company="MICROSOFT CORP")),
        _csv_row(["0000320193", "SHORT", "TOO FEW FIELDS"]),
        _csv_row(_valid_values(cik="INVALID", ticker="BAD")),
        _csv_row(_valid_values(cik="", ticker="EMPTY")),
        "\n",
    ]
    source.write_text("".join(lines), encoding="utf-8")

    result = extract_earnings_data(source, destination)

    assert result["total_rows"] == 2
    assert result["unique_companies"] == 2
    assert result["output_file"] == str(destination)
    with destination.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == FIELDNAMES
        rows = list(reader)
    assert len(rows) == 2
    assert rows[0]["ticker"] == "AAPL"
    assert rows[0]["company"] == "APPLE INC, CORP"
    assert rows[1]["ticker"] == "MSFT"
    assert rows[1]["cik"] == "0000789019"


def test_extract_earnings_raises_without_header(tmp_path: Path) -> None:
    """Given a raw earnings file containing only comments and blank lines.
    When extract_earnings_data runs.
    Then it raises ValueError about the missing header.
    """
    source = tmp_path / "no_header.csv"
    destination = tmp_path / "clean.csv"
    source.write_text("# comment only\n\n# still comment\n", encoding="utf-8")

    with pytest.raises(ValueError, match="header"):
        extract_earnings_data(source, destination)
