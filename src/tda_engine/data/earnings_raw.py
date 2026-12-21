"""Extract earnings announcements from the raw Quant500 CSV file."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

FIELDNAMES = [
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
]


def extract_earnings_data(input_file: Path | str, output_file: Path | str) -> dict[str, Any]:
    """Parse the comment-prefixed raw announcement CSV into a clean CSV."""
    source = Path(input_file)
    destination = Path(output_file)
    with source.open(encoding="utf-8") as handle:
        all_lines = handle.readlines()

    data_start_idx = -1
    for index, line in enumerate(all_lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            data_start_idx = index
            break
    if data_start_idx < 0:
        raise ValueError(f"No header row found in {source}")

    rows: list[list[str]] = []
    for row in csv.reader(all_lines):
        if not row or all(cell.strip() == "" for cell in row):
            continue
        if len(row) < 16:
            continue
        cik = row[0].strip()
        if cik and (cik.isdigit() or cik.startswith("000")):
            rows.append(row)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "cik": row[0],
                    "ticker": row[1].strip(),
                    "company": row[2].strip().replace('"', ""),
                    "announcement_date": row[3],
                    "session": row[4],
                    "time_et": row[5],
                    "filing_date": row[6],
                    "accepted_raw": row[7],
                    "time_convention": row[8],
                    "date_source": row[9],
                    "date_uncertain": row[10],
                    "form": row[11],
                    "items": row[12],
                    "rule": row[13],
                    "accession_number": row[14],
                    "sec_url": row[15],
                }
            )

    companies = {row[2].strip().replace('"', "") for row in rows}
    return {
        "total_rows": len(rows),
        "unique_companies": len(companies),
        "output_file": str(destination),
    }
