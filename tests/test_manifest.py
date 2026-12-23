"""Feature: Manifest generation, metadata and verification.

Tests for manifest generation, row/column metadata and verification.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from tda_engine.io.manifest import build_manifest, check_manifest, write_manifest


def _project(tmp_path: Path) -> Path:
    config = tmp_path / "config"
    config.mkdir()
    (config / "paths.yaml").write_text(
        "\n".join(
            [
                "files:",
                "  prices_csv: data/raw/prices.csv",
                "  market_parquet: data/external/market.parquet",
                "  manifest: data/manifest.json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "external").mkdir(parents=True)
    frame = pd.DataFrame({"ticker": ["A", "A", "B"], "close": [1.0, 2.0, 3.0]})
    frame.to_csv(tmp_path / "data" / "raw" / "prices.csv", index=False)
    frame.to_parquet(tmp_path / "data" / "external" / "market.parquet", index=False)
    return tmp_path


def test_manifest_records_rows_and_columns(tmp_path: Path) -> None:
    """Given a temporary project containing configured prices CSV and market Parquet files.
    When build_manifest is called on the project root.
    Then the manifest reports both files as existing with three rows, two columns and a
    64-character SHA-256 hash.
    """
    root = _project(tmp_path)

    manifest = build_manifest(root)

    files = manifest["files"]
    assert files["prices_csv"]["exists"] is True
    assert files["prices_csv"]["rows"] == 3
    assert files["prices_csv"]["columns"] == 2
    assert files["market_parquet"]["rows"] == 3
    assert files["market_parquet"]["columns"] == 2
    assert len(files["prices_csv"]["sha256"]) == 64


def test_manifest_check_accepts_matching_files_and_ignores_timestamp(
    tmp_path: Path,
) -> None:
    """Given a project with a written manifest whose generated_at timestamp is edited.
    When check_manifest verifies the project.
    Then the report is ok with no problems, because timestamps are ignored.
    """
    root = _project(tmp_path)
    write_manifest(root)
    manifest_path = root / "data" / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["generated_at"] = "1999-01-01T00:00:00+00:00"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    report = check_manifest(root)

    assert report.ok is True
    assert list(report.problems) == []


def test_manifest_check_detects_tampered_file(tmp_path: Path) -> None:
    """Given a project with a written manifest and a modified prices CSV.
    When check_manifest verifies the project.
    Then the report is not ok and includes a problem mentioning prices_csv.
    """
    root = _project(tmp_path)
    write_manifest(root)
    target = root / "data" / "raw" / "prices.csv"
    target.write_text(target.read_text(encoding="utf-8") + "X,4.0\n", encoding="utf-8")

    report = check_manifest(root)

    assert report.ok is False
    assert any("prices_csv" in problem for problem in report.problems)


def test_manifest_check_reports_missing_manifest(tmp_path: Path) -> None:
    """Given a project without a generated manifest file.
    When check_manifest is called on the project root.
    Then the report is not ok and includes a problem mentioning manifest.
    """
    root = _project(tmp_path)

    report = check_manifest(root)

    assert report.ok is False
    assert any("manifest" in problem for problem in report.problems)
