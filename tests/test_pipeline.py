"""Feature: Phase 0 dataset builder integration behavior.

Covers dataclass wiring, index-level selection, label generation, event-rate
tabulation, provenance reporting, and data-cleaning policy reports.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tda_engine.config import load_config
from tda_engine.data.labels import make_drawdown_labels
from tda_engine.io.market import save_market_data
from tda_engine.pipeline import build_phase0_dataset

FIXTURES = Path(__file__).parent / "fixtures"


def _crash_prices(make_prices) -> pd.DataFrame:
    frame = make_prices(tickers=("AAA", "BBB"), periods=40)
    values = np.concatenate(
        [
            np.linspace(100.0, 110.0, 15),
            np.linspace(109.0, 80.0, 10),
            np.linspace(82.0, 100.0, 15),
        ]
    )
    for ticker in ("AAA", "BBB"):
        mask = frame["ticker"] == ticker
        frame.loc[mask, "open"] = values
        frame.loc[mask, "close"] = values
        frame.loc[mask, "adj_close"] = values
        frame.loc[mask, "high"] = values + 1.0
        frame.loc[mask, "low"] = values - 1.0

    # A ticker with insufficient history to exercise the exclusion report.
    short_dates = pd.bdate_range("2020-01-01", periods=3)
    short = pd.DataFrame(
        {
            "ticker": "ZZZ",
            "date": short_dates,
            "open": [10.0, 10.1, 10.2],
            "high": [11.0, 11.1, 11.2],
            "low": [9.0, 9.1, 9.2],
            "close": [10.0, 10.1, 10.2],
            "adj_close": [10.0, 10.1, 10.2],
            "volume": [100.0, 100.0, 100.0],
        }
    )
    return pd.concat([frame, short], ignore_index=True)


def _write_project_root(
    tmp_path: Path,
    make_prices,
    *,
    with_market: bool = False,
) -> Path:
    root = tmp_path / "project"
    for directory in ("config", "data/raw", "data/processed", "data/external", "data/metadata"):
        (root / directory).mkdir(parents=True, exist_ok=True)

    parameters = {
        "data": {
            "min_history_days": 5,
            "min_start_date": None,
            "max_abs_return": 0.5,
            "max_ratio_jump": 0.5,
            "price_field": "adj_close",
        },
        "labels": {
            "horizon_days": 3,
            "drawdown_threshold": 0.05,
            "horizon_sensitivity": [10],
            "threshold_sensitivity": [0.10],
        },
        "validation": {
            "train_years": 1,
            "test_months": 3,
            "embargo_days": 2,
            "expanding": True,
            "min_train_days": 5,
        },
        "embedding": {
            "window": 10,
            "stride": 1,
            "stride_sensitivity": [5, 10],
            "dim_range": [3, 5],
            "max_delay": 5,
        },
        "topology": {"homology_dimensions": [0, 1]},
        "market": {
            "symbols": ["^GSPC", "^VIX"],
            "index_symbol": "^GSPC",
            "start": "2020-01-01",
            "end": "2020-12-31",
        },
    }
    paths = {
        "data": {
            "raw": "data/raw",
            "processed": "data/processed",
            "external": "data/external",
            "metadata": "data/metadata",
        },
        "reports": "reports",
        "files": {
            "earnings_raw": "data/raw/earnings_raw.csv",
            "earnings_clean": "data/raw/earnings_clean.csv",
            "prices_parquet": "data/raw/prices.parquet",
            "failed_tickers": "data/metadata/failed_tickers.csv",
            "market_data": "data/external/market.parquet",
            "prices_clean": "data/processed/prices_clean.parquet",
            "earnings_clean_parquet": "data/processed/earnings_clean.parquet",
            "labels_parquet": "data/processed/labels.parquet",
            "manifest": "data/manifest.json",
        },
    }
    (root / "config" / "parameters.yaml").write_text(yaml.safe_dump(parameters), encoding="utf-8")
    (root / "config" / "paths.yaml").write_text(yaml.safe_dump(paths), encoding="utf-8")

    _crash_prices(make_prices).to_parquet(root / "data/raw/prices.parquet", index=False)
    shutil.copy(FIXTURES / "earnings_tiny.csv", root / "data/raw/earnings_clean.csv")

    if with_market:
        dates = pd.bdate_range("2020-01-01", periods=41)
        close = np.linspace(3000.0, 3200.0, 41)
        market = pd.DataFrame(
            {
                "symbol": "^GSPC",
                "date": dates,
                "open": close,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "adj_close": close,
                "volume": 0.0,
            }
        )
        # Simulate a holiday placeholder with no close.
        market.loc[10, ["open", "high", "low", "close", "adj_close", "volume"]] = np.nan
        save_market_data(market, root / "data/external/market.parquet")

    return root


def test_build_phase0_writes_clean_outputs_and_reports(tmp_path, make_prices) -> None:
    """Given a temporary project root with crash-shaped prices, tiny earnings, and configured
    paths.
    When the Phase 0 dataset is built with writes enabled.
    Then clean outputs and reports are written with an EW_PROXY index, 80 prices, 3
    earnings, 40 labels, ZZZ excluded for insufficient_history, and the expected report
    payloads and label columns.
    """
    root = _write_project_root(tmp_path, make_prices)
    config = load_config(root)

    result = build_phase0_dataset(config)

    assert result.price_report.ok
    assert result.earnings_report.ok
    assert result.index_level.name == "EW_PROXY"
    assert len(result.prices) == 80
    assert len(result.earnings) == 3
    assert result.exclusions["ticker"].tolist() == ["ZZZ"]
    assert result.exclusions["reason"].iloc[0] == "insufficient_history"
    assert "effective_date" in result.earnings.columns
    assert len(result.labels) == 40
    assert result.labels["label"].iloc[-3:].isna().all()
    assert result.labels["label"].sum() > 0
    assert len(result.event_rates) == 4
    primary_rows = result.event_rates[
        (result.event_rates["horizon_days"] == 3) & (result.event_rates["threshold"] == 0.05)
    ]
    assert len(primary_rows) == 1

    processed = config.paths.data_processed
    assert (processed / "prices_clean.parquet").exists()
    assert (processed / "earnings_clean.parquet").exists()
    assert (processed / "labels.parquet").exists()

    reports = root / "reports"
    payload = json.loads((reports / "data_quality.json").read_text(encoding="utf-8"))
    assert payload["rows"] == {
        "prices_clean": 80,
        "earnings_clean": 3,
        "excluded_tickers": 1,
    }
    assert payload["exclusions_by_reason"] == {"insufficient_history": 1}
    assert payload["index"]["name"] == "EW_PROXY"
    assert payload["labels"]["horizon_days"] == 3
    assert payload["labels"]["n_events"] == int(result.labels["label"].sum())
    assert (reports / "exclusions.csv").exists()
    assert (reports / "event_rates.csv").exists()
    assert "Phase 0 Data Summary" in (reports / "phase0_summary.md").read_text(encoding="utf-8")

    saved = pd.read_parquet(processed / "labels.parquet")
    assert list(saved.columns) == [
        "date",
        "index_name",
        "index_level",
        "forward_drawdown",
        "label",
    ]


def test_build_phase0_prefers_external_index(tmp_path, make_prices) -> None:
    """Given a project root whose external market file contains a NaN holiday row.
    When the Phase 0 dataset is built.
    Then the index is ^GSPC starting at 3000.0 with 40 levels, labels use ^GSPC, and the
    last 3 labels are NaN.
    """
    root = _write_project_root(tmp_path, make_prices, with_market=True)
    config = load_config(root)

    result = build_phase0_dataset(config)

    assert result.index_level.name == "^GSPC"
    assert result.index_level.iloc[0] == 3000.0
    assert len(result.index_level) == 40
    assert result.labels["index_name"].unique().tolist() == ["^GSPC"]
    assert result.labels["label"].isna().sum() == 3


def test_build_phase0_can_skip_writes(tmp_path, make_prices) -> None:
    """Given a configured project root.
    When the Phase 0 dataset is built with write disabled.
    Then 80 price rows are returned while the processed directory stays empty and no reports
    directory is created.
    """
    root = _write_project_root(tmp_path, make_prices)
    config = load_config(root)

    result = build_phase0_dataset(config, write=False)

    assert len(result.prices) == 80
    assert list(config.paths.data_processed.iterdir()) == []
    assert not (root / "reports").exists()


def test_build_index_level_uses_adjusted_close(tmp_path, make_prices) -> None:
    """Given saved market data whose adjusted closes are 90, 91, and 92.
    When build_index_level reads ^GSPC with price_field adj_close.
    Then the returned name is ^GSPC and the level values are 90, 91, and 92.
    """
    from tda_engine.pipeline import build_index_level

    dates = pd.bdate_range("2020-01-01", periods=3)
    market = pd.DataFrame(
        {
            "symbol": "^GSPC",
            "date": dates,
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.0, 101.0, 102.0],
            "adj_close": [90.0, 91.0, 92.0],
            "volume": [1.0, 1.0, 1.0],
        }
    )
    path = tmp_path / "market.parquet"
    save_market_data(market, path)

    level, name = build_index_level(
        make_prices(), market_path=path, symbol="^GSPC", price_field="adj_close"
    )

    assert name == "^GSPC"
    assert level.tolist() == [90.0, 91.0, 92.0]


def test_build_index_level_falls_back_to_close(tmp_path, make_prices) -> None:
    """Given saved market data without an adjusted close column.
    When build_index_level reads ^GSPC with price_field adj_close.
    Then the returned level falls back to the close values 100, 101, and 102.
    """
    from tda_engine.pipeline import build_index_level

    dates = pd.bdate_range("2020-01-01", periods=3)
    market = pd.DataFrame(
        {
            "symbol": "^GSPC",
            "date": dates,
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.0, 101.0, 102.0],
            "volume": [1.0, 1.0, 1.0],
        }
    )
    path = tmp_path / "market.parquet"
    save_market_data(market, path)

    level, _ = build_index_level(
        make_prices(), market_path=path, symbol="^GSPC", price_field="adj_close"
    )

    assert level.tolist() == [100.0, 101.0, 102.0]


def test_build_phase0_labels_align_by_date_with_shuffled_market(tmp_path, make_prices) -> None:
    """Given an external market parquet whose rows have been randomly shuffled.
    When the Phase 0 dataset is built without writing.
    Then label dates are strictly increasing and unique, labels align with the reset index
    level, and the last 3 labels are NaN.
    """
    root = _write_project_root(tmp_path, make_prices, with_market=True)
    market_path = root / "data/external/market.parquet"
    market = pd.read_parquet(market_path)
    market.sample(frac=1.0, random_state=5).to_parquet(market_path, index=False)
    config = load_config(root)

    result = build_phase0_dataset(config, write=False)

    labels = result.labels
    assert labels["date"].is_monotonic_increasing
    assert labels["date"].is_unique
    expected = result.index_level.reset_index(drop=True)
    assert labels["index_level"].tolist() == expected.tolist()
    assert result.labels["label"].iloc[-3:].isna().all()


def test_event_rate_table_uses_config_primary_labels(tmp_path, make_prices) -> None:
    """Given a declining index series and a LabelConfig with primary horizon 5, threshold 0.06,
    and sensitivity values.
    When event_rate_table is called with that configuration.
    Then the table includes horizons 3 and 5 and thresholds 0.04 and 0.06, and the primary
    row matches drawdown labels for horizon 5 and threshold 0.06.
    """
    from tda_engine.config import LabelConfig
    from tda_engine.pipeline import event_rate_table

    dates = pd.bdate_range("2020-01-01", periods=30)
    values = np.linspace(100.0, 80.0, 30)
    index_level = pd.Series(values, index=dates)
    labels = LabelConfig(
        horizon_days=5,
        drawdown_threshold=0.06,
        horizon_sensitivity=(3,),
        threshold_sensitivity=(0.04,),
    )

    table = event_rate_table(index_level, label_config=labels)

    assert sorted(table["horizon_days"].unique().tolist()) == [3, 5]
    assert sorted(table["threshold"].unique().tolist()) == [0.04, 0.06]
    primary = table[(table["horizon_days"] == 5) & (table["threshold"] == 0.06)].iloc[0]
    expected = make_drawdown_labels(index_level, horizon=5, threshold=0.06)
    assert primary["event_rate"] == pytest.approx(expected.mean())
    assert primary["n_valid"] == int(expected.notna().sum())


def test_event_rate_table_all_nan_reports_nan_rate() -> None:
    """Given a two-day index series and a label configuration with horizon 5.
    When event_rate_table is called.
    Then the single row has zero valid labels, zero events, and a NaN event rate.
    """
    from tda_engine.config import LabelConfig
    from tda_engine.pipeline import event_rate_table

    dates = pd.bdate_range("2020-01-01", periods=2)
    index_level = pd.Series([100.0, 101.0], index=dates)
    labels = LabelConfig(
        horizon_days=5,
        drawdown_threshold=0.05,
        horizon_sensitivity=(5,),
        threshold_sensitivity=(0.05,),
    )

    table = event_rate_table(index_level, label_config=labels)

    row = table.iloc[0]
    assert row["n_valid"] == 0
    assert row["n_events"] == 0
    assert np.isnan(row["event_rate"])


def test_pipeline_reports_provenance(tmp_path, make_prices) -> None:
    """Given a project root with an empty manifest and a custom build command name.
    When the Phase 0 dataset is built.
    Then data_quality provenance records the manifest SHA-256, command, git commit, and
    timestamp, and the summary includes the provenance hash.
    """
    root = _write_project_root(tmp_path, make_prices)
    manifest = root / "data/manifest.json"
    manifest.write_text('{"files": {}}\n', encoding="utf-8")
    config = load_config(root)

    build_phase0_dataset(config, command="pytest-provenance")

    reports = root / "reports"
    payload = json.loads((reports / "data_quality.json").read_text(encoding="utf-8"))
    provenance = payload["provenance"]
    assert provenance["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert provenance["command"] == "pytest-provenance"
    assert "git_commit" in provenance
    assert provenance["generated_at"]
    summary = (reports / "phase0_summary.md").read_text(encoding="utf-8")
    assert "Provenance" in summary
    assert provenance["manifest_sha256"] in summary


def test_pipeline_writes_to_configured_reports_directory(tmp_path, make_prices) -> None:
    """Given a project root whose paths configuration redirects reports to custom_reports.
    When the Phase 0 dataset is built.
    Then data_quality.json appears under custom_reports and the default reports directory is
    not created.
    """
    root = _write_project_root(tmp_path, make_prices)
    paths_path = root / "config/paths.yaml"
    paths = yaml.safe_load(paths_path.read_text(encoding="utf-8"))
    paths["reports"] = "custom_reports"
    paths_path.write_text(yaml.safe_dump(paths), encoding="utf-8")
    config = load_config(root)

    build_phase0_dataset(config)

    assert (root / "custom_reports/data_quality.json").exists()
    assert not (root / "reports").exists()


def test_pipeline_leaves_raw_data_byte_identical(tmp_path, make_prices) -> None:
    """Given a project root with raw data files hashed before the build.
    When the Phase 0 dataset is built.
    Then every raw file retains the same SHA-256 hash afterward.
    """
    root = _write_project_root(tmp_path, make_prices)
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((root / "data/raw").iterdir())
    }
    config = load_config(root)

    build_phase0_dataset(config)

    after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((root / "data/raw").iterdir())
    }
    assert after == before


def test_pipeline_refuses_output_inside_raw(tmp_path, make_prices) -> None:
    """Given a paths configuration that places prices_clean inside data/raw.
    When the Phase 0 dataset build is attempted.
    Then a ValueError mentioning raw is raised and no cleaned file is written to the raw
    directory.
    """
    root = _write_project_root(tmp_path, make_prices)
    paths_path = root / "config/paths.yaml"
    paths = yaml.safe_load(paths_path.read_text(encoding="utf-8"))
    paths["files"]["prices_clean"] = "data/raw/prices_clean.parquet"
    paths_path.write_text(yaml.safe_dump(paths), encoding="utf-8")
    config = load_config(root)

    with pytest.raises(ValueError, match="raw"):
        build_phase0_dataset(config)

    assert not (root / "data/raw/prices_clean.parquet").exists()


def test_pipeline_reports_anomaly_policy_and_cleaning_stats(tmp_path, make_prices) -> None:
    """Given raw prices with one NaN adjusted close for ticker AAA.
    When the Phase 0 dataset is built.
    Then the data policy reports keep_flagged, one dropped missing-price row, the
    return_outlier and ratio_discontinuity flags, configured thresholds, and 39 remaining
    AAA rows.
    """
    root = _write_project_root(tmp_path, make_prices)
    prices_path = root / "data/raw/prices.parquet"
    prices = pd.read_parquet(prices_path)
    mask = (prices["ticker"] == "AAA") & (prices["date"] == prices["date"].iloc[1])
    prices.loc[mask, "adj_close"] = float("nan")
    prices.to_parquet(prices_path, index=False)
    config = load_config(root)

    result = build_phase0_dataset(config)

    payload = json.loads((root / "reports/data_quality.json").read_text(encoding="utf-8"))
    policy = payload["data_policy"]
    assert policy["anomaly_policy"] == "keep_flagged"
    assert policy["missing_price_rows_dropped"] == 1
    assert set(policy["anomaly_flags"]) == {"return_outlier", "ratio_discontinuity"}
    assert policy["max_abs_return"] == config.data.max_abs_return
    assert policy["max_ratio_jump"] == config.data.max_ratio_jump
    assert int((result.prices["ticker"] == "AAA").sum()) == 39


def test_phase0_result_is_frozen(tmp_path, make_prices) -> None:
    """Given a Phase 0 build result produced without writing.
    When an attempt is made to replace its prices attribute.
    Then a FrozenInstanceError is raised.
    """
    from dataclasses import FrozenInstanceError

    root = _write_project_root(tmp_path, make_prices)
    config = load_config(root)
    result = build_phase0_dataset(config, write=False)

    with pytest.raises(FrozenInstanceError):
        result.prices = result.prices.iloc[:0]


def test_pipeline_provenance_manifest_path_is_relative(tmp_path, make_prices) -> None:
    """Given a project root containing a data manifest and a custom build command.
    When the Phase 0 dataset is built.
    Then the provenance manifest_path is relative, does not include the root path, and
    exists under the configured root.
    """
    root = _write_project_root(tmp_path, make_prices)
    (root / "data/manifest.json").write_text('{"files": {}}\n', encoding="utf-8")
    config = load_config(root)

    build_phase0_dataset(config, command="pytest-relative")

    payload = json.loads((root / "reports/data_quality.json").read_text(encoding="utf-8"))
    manifest_path = payload["provenance"]["manifest_path"]
    assert not Path(manifest_path).is_absolute()
    assert str(root) not in manifest_path
    assert (config.paths.root / manifest_path).exists()


def test_pipeline_reports_duplicate_cleaning_stats(tmp_path, make_prices) -> None:
    """Given raw prices containing a duplicated first row with a conflicting close value.
    When the Phase 0 dataset is built.
    Then the data policy reports one duplicate row removed and one duplicate conflict, and
    both appear in the summary markdown.
    """
    root = _write_project_root(tmp_path, make_prices)
    prices_path = root / "data/raw/prices.parquet"
    prices = pd.read_parquet(prices_path)
    duplicate = prices.iloc[[0]].copy()
    duplicate["close"] = float(duplicate.iloc[0]["close"]) + 10.0
    pd.concat([prices, duplicate], ignore_index=True).to_parquet(prices_path, index=False)
    config = load_config(root)

    build_phase0_dataset(config)

    payload = json.loads((root / "reports/data_quality.json").read_text(encoding="utf-8"))
    policy = payload["data_policy"]
    assert policy["duplicate_rows_removed"] == 1
    assert policy["duplicate_conflicts"] == 1
    summary = (root / "reports/phase0_summary.md").read_text(encoding="utf-8")
    assert "Duplicate rows removed: 1" in summary
    assert "Duplicate conflicts: 1" in summary
