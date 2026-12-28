"""Feature: Phase 2 frozen snapshot and drawdown episode artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tda_engine.data.episodes import (
    EPISODE_COLUMNS,
    PROVISIONAL_EPISODES,
    detect_drawdown_episodes,
)
from tda_engine.io.snapshot import build_phase2_snapshot, write_phase2_snapshot

ROOT = Path(__file__).resolve().parents[1]


def test_detect_drawdown_episodes_tracks_peak_trough_recovery_and_open() -> None:
    """Given a synthetic price path with one recovered and one open >=10% drawdown.
    When episodes are detected with the deterministic peak-to-trough rule.
    Then each drawdown is reported once with peak, trough, recovery and status.
    """
    dates = pd.bdate_range("2020-01-02", periods=14)
    prices = pd.Series(
        [
            100.0,
            105.0,
            110.0,
            104.0,
            98.0,
            95.0,
            103.0,
            108.0,
            112.0,
            115.0,
            110.0,
            104.0,
            99.0,
            97.0,
        ],
        index=dates,
    )
    episodes = detect_drawdown_episodes(prices, threshold=0.10, peak_window=252)

    assert list(episodes.columns) == list(EPISODE_COLUMNS)
    assert len(episodes) == 2
    first = episodes.iloc[0]
    assert first["peak_date"] == dates[2]
    assert first["trough_date"] == dates[5]
    assert first["recovery_date"] == dates[8]
    assert first["peak_price"] == 110.0
    assert first["trough_price"] == 95.0
    assert first["drawdown"] == pytest.approx(95.0 / 110.0 - 1.0)
    assert first["recovery_status"] == "recovered"
    second = episodes.iloc[1]
    assert second["peak_date"] == dates[9]
    assert second["trough_date"] == dates[13]
    assert pd.isna(second["recovery_date"])
    assert second["recovery_status"] == "unrecovered"


def test_detect_drawdown_episodes_recovers_against_rolling_peak_window() -> None:
    """Given an old peak older than the rolling window and a new lower recovery.
    When episodes are detected with the frozen 252-session rolling peak rule.
    Then recovery occurs at the first close at or above the rolling peak even
    though the cumulative old peak is never exceeded again.
    """
    dates = pd.bdate_range("2020-01-02", periods=260)
    values = [100.0, 120.0, 200.0, 175.0, 170.0] + [180.0] * 255
    prices = pd.Series(values, index=dates)
    episodes = detect_drawdown_episodes(prices, threshold=0.10)
    assert len(episodes) == 1
    episode = episodes.iloc[0]
    assert episode["peak_date"] == dates[2]
    assert episode["trough_date"] == dates[4]
    assert episode["recovery_date"] == dates[254]
    assert episode["recovery_status"] == "recovered"
    assert episode["drawdown"] == pytest.approx(170.0 / 200.0 - 1.0)


def test_analysis_plan_change_log_formalizes_episode_rolling_peak() -> None:
    """Given the frozen pre-registered analysis plan.
    When the change log is inspected for the drawdown episode rule.
    Then the 252-session rolling peak definition is recorded with a dated entry.
    """
    plan = (ROOT / "docs" / "ANALYSIS_PLAN.md").read_text(encoding="utf-8")
    change_log = plan.split("## 12. Change log", 1)[1]
    assert "252-session rolling" in change_log
    assert "2026-12-28" in change_log
    assert "1.0.2" in change_log


def test_detect_drawdown_episodes_ignores_shallow_moves_and_validates_inputs() -> None:
    """Given prices that never fall 10% and invalid arguments.
    When the detector is called.
    Then shallow moves yield no episodes and invalid inputs raise ValueError.
    """
    dates = pd.bdate_range("2020-01-02", periods=5)
    shallow = pd.Series([100.0, 95.0, 92.0, 94.0, 91.0], index=dates)
    assert detect_drawdown_episodes(shallow, threshold=0.10).empty
    with pytest.raises(ValueError):
        detect_drawdown_episodes(shallow, threshold=0.0)
    with pytest.raises(ValueError):
        detect_drawdown_episodes(shallow, threshold=1.0)
    with pytest.raises(ValueError):
        detect_drawdown_episodes(shallow, peak_window=0)
    with pytest.raises(ValueError):
        detect_drawdown_episodes(pd.Series([1.0, -1.0], index=dates[:2]))
    with pytest.raises(ValueError):
        detect_drawdown_episodes(pd.Series([1.0, 2.0], index=[dates[0], dates[0]]))


def _write_minimal_project(tmp_path: Path) -> Path:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "parameters.yaml").write_text(
        'protocol_version: "1.0.1"\n', encoding="utf-8"
    )
    (tmp_path / "config" / "paths.yaml").write_text(
        "files:\n  market_data: data/external/market_data.parquet\n"
        "  prices_clean: data/processed/prices_clean.parquet\n"
        "  earnings_clean_parquet: data/processed/earnings_clean.parquet\n"
        "  labels_parquet: data/processed/labels.parquet\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "external").mkdir(parents=True)
    frame = pd.DataFrame({"x": [1, 2, 3]})
    frame.to_parquet(tmp_path / "data" / "external" / "market_data.parquet")
    manifest = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "files": {
            "market_data": {
                "path": "data/external/market_data.parquet",
                "exists": True,
                "rows": 3,
                "columns": 1,
            }
        },
    }
    (tmp_path / "data" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "phase1_feature_schema.json").write_text(
        json.dumps({"schema_version": "1.1.0"}), encoding="utf-8"
    )
    return tmp_path


def test_build_phase2_snapshot_records_hashes_shapes_and_provenance(tmp_path: Path) -> None:
    """Given a minimal project tree with a manifest, config and schema file.
    When build_phase2_snapshot is called with fixed commit and timestamp.
    Then the snapshot records manifest/file hashes, shapes, protocol, env and provenance.
    """
    root = _write_minimal_project(tmp_path)
    snapshot = build_phase2_snapshot(
        root,
        input_files={"market_data": "data/external/market_data.parquet"},
        command="pytest",
        git_commit="deadbeef",
        generated_at="2026-01-02T03:04:05+00:00",
    )
    assert snapshot["snapshot_version"] == "1.0.0"
    assert snapshot["phase"] == 2
    assert snapshot["protocol_version"] == "1.0.1"
    assert snapshot["git_commit"] == "deadbeef"
    assert snapshot["generated_at"] == "2026-01-02T03:04:05+00:00"
    assert snapshot["manifest_sha256"]
    assert snapshot["manifest"]["path"] == "data/manifest.json"
    market = snapshot["files"]["market_data"]
    assert market["rows"] == 3
    assert market["columns"] == 1
    assert len(market["sha256"]) == 64
    assert snapshot["config"]["parameters"]["sha256"]
    assert snapshot["config"]["paths"]["sha256"]
    assert snapshot["feature_schema"]["sha256"]
    assert snapshot["feature_schema"]["schema_version"] == "1.1.0"
    assert "python" in snapshot["environment"]
    assert "packages" in snapshot["environment"]
    out = tmp_path / "reports" / "phase2_snapshot.json"
    write_phase2_snapshot(snapshot, out)
    assert json.loads(out.read_text(encoding="utf-8")) == snapshot


@pytest.mark.integration
def test_committed_phase2_snapshot_matches_frozen_data_manifest() -> None:
    """Given the committed Phase 2 snapshot and the local frozen data snapshot.
    When the snapshot is loaded and compared with data/manifest.json and real files.
    Then hashes, row/column counts and data files match without drift.
    """
    snapshot_path = ROOT / "reports" / "phase2_snapshot.json"
    manifest_path = ROOT / "data" / "manifest.json"
    if not snapshot_path.is_file() or not manifest_path.is_file():
        pytest.skip("Phase 2 snapshot or local data snapshot is absent")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    from tda_engine.io.manifest import sha256

    assert snapshot["manifest_sha256"] == sha256(manifest_path)
    for name in (
        "market_data",
        "prices_clean",
        "earnings_clean_parquet",
        "labels_parquet",
    ):
        entry = snapshot["files"][name]
        manifest_entry = manifest["files"][name]
        assert entry["path"] == manifest_entry["path"]
        assert entry["rows"] == manifest_entry["rows"]
        assert entry["columns"] == manifest_entry["columns"]
        assert entry["sha256"] == manifest_entry["sha256"]


@pytest.mark.integration
def test_committed_phase2_episodes_match_detector_and_provisional_table() -> None:
    """Given the committed episodes CSV and the frozen ^GSPC snapshot.
    When episodes are recomputed from adjusted closes with the documented rule.
    Then the CSV matches bit-for-bit semantically, covers all provisional episodes
    and includes any additional >=10% drawdowns through the snapshot end.
    """
    episodes_path = ROOT / "reports" / "phase2_episodes.csv"
    market_path = ROOT / "data" / "external" / "market_data.parquet"
    if not episodes_path.is_file() or not market_path.is_file():
        pytest.skip("Phase 2 episodes or local market snapshot is absent")
    committed = pd.read_csv(
        episodes_path, parse_dates=["peak_date", "trough_date", "recovery_date"]
    )
    market = pd.read_parquet(market_path)
    gspc = market[market["symbol"] == "^GSPC"].sort_values("date").set_index("date")["adj_close"]
    recomputed = detect_drawdown_episodes(gspc, threshold=0.10, peak_window=252)
    assert list(committed.columns) == list(EPISODE_COLUMNS)
    assert len(committed) == len(recomputed)
    for left, right in zip(
        committed.itertuples(index=False), recomputed.itertuples(index=False), strict=True
    ):
        assert left.peak_date == right.peak_date
        assert left.trough_date == right.trough_date
        assert (pd.isna(left.recovery_date) and pd.isna(right.recovery_date)) or (
            left.recovery_date == right.recovery_date
        )
        assert left.drawdown == pytest.approx(right.drawdown, abs=1e-12)
    confirmed = set(committed.loc[committed["provisional_confirmed"], "name"])
    assert confirmed == {item.name for item in PROVISIONAL_EPISODES}
    assert committed["recovery_status"].isin(["recovered", "unrecovered"]).all()
    last = committed.iloc[-1]
    assert last["peak_date"].year == 2026
    assert last["recovery_status"] == "unrecovered"


def test_episode_columns_and_provisional_table_contract() -> None:
    """Given the public episode constants.
    When inspected.
    Then the column order is frozen and the provisional table mirrors ANALYSIS_PLAN §7.1.
    """
    assert EPISODE_COLUMNS == (
        "episode_id",
        "name",
        "shock_type",
        "peak_date",
        "trough_date",
        "recovery_date",
        "peak_price",
        "trough_price",
        "drawdown",
        "recovery_status",
        "provisional_confirmed",
    )
    assert len(PROVISIONAL_EPISODES) == 8
    assert PROVISIONAL_EPISODES[0].name == "Global Financial Crisis"
    assert PROVISIONAL_EPISODES[-1].name == "2025 tariff shock"
