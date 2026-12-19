"""Integration tests for the Phase 0 dataset builder."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tda_engine.config import load_config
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
            "price_field": "adj_close",
        },
        "labels": {"horizon_days": 3, "drawdown_threshold": 0.05},
        "validation": {
            "train_years": 1,
            "test_months": 3,
            "embargo_days": 2,
            "expanding": True,
            "min_train_days": 5,
        },
        "embedding": {
            "window": 10,
            "stride": 5,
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
    (root / "config" / "parameters.yaml").write_text(
        yaml.safe_dump(parameters), encoding="utf-8"
    )
    (root / "config" / "paths.yaml").write_text(yaml.safe_dump(paths), encoding="utf-8")

    _crash_prices(make_prices).to_parquet(
        root / "data/raw/prices.parquet", index=False
    )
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
    assert len(result.event_rates) == 6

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
    assert "Phase 0 Data Summary" in (reports / "phase0_summary.md").read_text(
        encoding="utf-8"
    )

    saved = pd.read_parquet(processed / "labels.parquet")
    assert list(saved.columns) == [
        "date",
        "index_name",
        "index_level",
        "forward_drawdown",
        "label",
    ]


def test_build_phase0_prefers_external_index(tmp_path, make_prices) -> None:
    root = _write_project_root(tmp_path, make_prices, with_market=True)
    config = load_config(root)

    result = build_phase0_dataset(config)

    assert result.index_level.name == "^GSPC"
    assert result.index_level.iloc[0] == 3000.0
    assert len(result.index_level) == 40
    assert result.labels["index_name"].unique().tolist() == ["^GSPC"]
    assert result.labels["label"].isna().sum() == 3


def test_build_phase0_can_skip_writes(tmp_path, make_prices) -> None:
    root = _write_project_root(tmp_path, make_prices)
    config = load_config(root)

    result = build_phase0_dataset(config, write=False)

    assert len(result.prices) == 80
    assert list(config.paths.data_processed.iterdir()) == []
    assert not (root / "reports").exists()
