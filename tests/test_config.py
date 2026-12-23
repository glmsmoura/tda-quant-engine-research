"""Feature: Configuration loading, defaults, and protocol alignment.

Tests for configuration loading and protocol alignment.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tda_engine.config import load_config


def _write_config_root(
    root: Path,
    *,
    parameters: dict | None = None,
    paths: dict | None = None,
) -> Path:
    (root / "config").mkdir(parents=True, exist_ok=True)
    if parameters is not None:
        (root / "config" / "parameters.yaml").write_text(
            yaml.safe_dump(parameters), encoding="utf-8"
        )
    if paths is not None:
        (root / "config" / "paths.yaml").write_text(yaml.safe_dump(paths), encoding="utf-8")
    return root


def _paths_payload() -> dict:
    return {
        "data": {
            "raw": "data/raw",
            "processed": "data/processed",
            "external": "data/external",
            "metadata": "data/metadata",
        },
        "reports": "reports",
        "files": {
            "earnings_raw": "data/raw/earnings_raw.csv",
            "earnings_clean": "data/processed/earnings_clean.csv",
            "prices_parquet": "data/raw/prices.parquet",
            "failed_tickers": "data/metadata/failed_tickers.csv",
            "market_data": "data/external/market.parquet",
            "prices_clean": "data/processed/prices_clean.parquet",
            "earnings_clean_parquet": "data/processed/earnings_clean.parquet",
            "labels_parquet": "data/processed/labels.parquet",
            "manifest": "data/manifest.json",
        },
    }


def _parameters_payload() -> dict:
    return {
        "protocol_version": "1.0.1",
        "data": {
            "min_history_days": 500,
            "min_start_date": None,
            "max_abs_return": 0.5,
            "max_ratio_jump": 0.5,
            "price_field": "adj_close",
        },
        "labels": {
            "horizon_days": 20,
            "drawdown_threshold": 0.07,
            "horizon_sensitivity": [10],
            "threshold_sensitivity": [0.05, 0.10],
        },
        "validation": {
            "train_years": 5,
            "test_months": 6,
            "embargo_days": 20,
            "expanding": True,
            "min_train_days": 252,
        },
        "embedding": {
            "window": 100,
            "stride": 1,
            "stride_sensitivity": [5, 10],
            "dim_range": [3, 5],
            "max_delay": 20,
        },
        "topology": {"homology_dimensions": [0, 1]},
        "market": {
            "symbols": ["^GSPC", "^VIX"],
            "index_symbol": "^GSPC",
            "start": "2003-01-01",
            "end": "2026-12-31",
        },
    }


def test_load_config_matches_frozen_protocol_defaults() -> None:
    """Given the repository's default configuration files.
    When load_config is called with no root override.
    Then all frozen protocol defaults for data, labels, validation, embedding, topology, and
    market are loaded.
    """
    config = load_config()

    assert config.protocol_version == "1.0.1"
    assert config.data.min_history_days == 500
    assert config.data.max_abs_return == 0.5
    assert config.data.max_ratio_jump == 0.5
    assert config.data.price_field == "adj_close"
    assert config.labels.horizon_days == 20
    assert config.labels.drawdown_threshold == 0.07
    assert config.labels.horizon_sensitivity == (10,)
    assert config.labels.threshold_sensitivity == (0.05, 0.10)
    assert config.validation.train_years == 5
    assert config.validation.test_months == 6
    assert config.validation.embargo_days == 20
    assert config.validation.expanding is True
    assert config.embedding.window == 100
    assert config.embedding.stride == 1
    assert 5 in config.embedding.stride_sensitivity
    assert 10 in config.embedding.stride_sensitivity
    assert config.embedding.stride_sensitivity == (5, 10)
    assert config.embedding.dim_range == (3, 5)
    assert config.embedding.max_delay == 20
    assert config.topology.homology_dimensions == (0, 1)
    assert config.market.index_symbol == "^GSPC"


def test_load_config_reports_path_in_config(tmp_path: Path) -> None:
    """Given a config root with a custom reports path.
    When load_config is called on that root.
    Then the resolved config reports path matches root/custom_reports.
    """
    conf = _parameters_payload()
    paths = _paths_payload()
    paths["reports"] = "custom_reports"
    root = _write_config_root(tmp_path, parameters=conf, paths=paths)

    config = load_config(root)

    assert config.paths.reports == root / "custom_reports"


def test_load_config_legacy_yaml_without_new_keys(tmp_path: Path) -> None:
    """Given old Phase 0 YAML lacks stride_sensitivity and protocol_version, as well as
    max_ratio_jump, sensitivity keys, and reports.
    When load_config loads the legacy config root.
    Then protocol_version defaults to 1.0.1, embedding stride_sensitivity defaults to (5,
    10), data max_ratio_jump defaults to 0.5, label sensitivities default to (10,) and
    (0.05, 0.10), and reports defaults to root/reports.
    """
    conf = _parameters_payload()
    conf.pop("protocol_version")
    conf["embedding"].pop("stride_sensitivity")
    conf["data"].pop("max_ratio_jump")
    conf["labels"].pop("horizon_sensitivity")
    conf["labels"].pop("threshold_sensitivity")
    paths = _paths_payload()
    paths.pop("reports")
    root = _write_config_root(tmp_path, parameters=conf, paths=paths)

    config = load_config(root)

    assert config.protocol_version == "1.0.1"
    assert config.embedding.stride == 1
    assert config.embedding.stride_sensitivity == (5, 10)
    assert config.data.max_ratio_jump == 0.5
    assert config.labels.horizon_sensitivity == (10,)
    assert config.labels.threshold_sensitivity == (0.05, 0.10)
    assert config.paths.reports == root / "reports"


def test_load_config_rejects_missing_required_paths_key(tmp_path: Path) -> None:
    """Given a paths config missing the prices_parquet file key.
    When load_config is called on that root.
    Then it raises ValueError naming prices_parquet.
    """
    paths = _paths_payload()
    paths["files"].pop("prices_parquet")
    root = _write_config_root(tmp_path, parameters=_parameters_payload(), paths=paths)

    with pytest.raises(ValueError, match="prices_parquet"):
        load_config(root)


@pytest.mark.integration
def test_configured_paths_point_to_existing_inputs() -> None:
    """Given the default configured input paths and a local data snapshot.
    When load_config is loaded and the snapshot exists.
    Then prices, cleaned earnings, failed tickers, and manifest paths all exist (otherwise
    the test skips).
    """
    config = load_config()
    targets = [
        config.paths.prices_parquet,
        config.paths.earnings_clean,
        config.paths.failed_tickers,
        config.paths.manifest,
    ]
    missing = [str(path) for path in targets if not path.exists()]
    if missing:
        pytest.skip(f"local data snapshot not present: {missing}")

    for path in targets:
        assert path.exists()


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    [
        ("labels", "horizon_days", 0, "horizon_days"),
        ("labels", "drawdown_threshold", 0.0, "drawdown_threshold"),
        ("labels", "drawdown_threshold", 1.0, "drawdown_threshold"),
        ("data", "min_history_days", -1, "min_history_days"),
        ("data", "max_abs_return", 0.0, "max_abs_return"),
        ("data", "max_ratio_jump", -0.1, "max_ratio_jump"),
        ("embedding", "window", 0, "window"),
        ("embedding", "stride", 0, "stride"),
        ("embedding", "dim_range", [5, 3], "dim_range"),
        ("validation", "train_years", 0, "train_years"),
        ("validation", "embargo_days", -1, "embargo_days"),
        ("topology", "homology_dimensions", [-1, 0], "homology_dimensions"),
        ("topology", "homology_dimensions", [0, 2], "homology_dimensions"),
    ],
)
def test_load_config_rejects_invalid_schema_values(
    tmp_path: Path, section: str, key: str, value: object, match: str
) -> None:
    """Given a parameters config with one schema-invalid value in a section key.
    When load_config is called on that root.
    Then it raises ValueError matching the invalid key.
    """
    conf = _parameters_payload()
    conf[section][key] = value
    root = _write_config_root(tmp_path, parameters=conf, paths=_paths_payload())

    with pytest.raises(ValueError, match=match):
        load_config(root)


def test_load_config_rejects_missing_required_data_path(tmp_path: Path) -> None:
    """Given a paths config missing the data.processed entry.
    When load_config is called on that root.
    Then it raises ValueError naming processed.
    """
    paths = _paths_payload()
    paths["data"].pop("processed")
    root = _write_config_root(tmp_path, parameters=_parameters_payload(), paths=paths)

    with pytest.raises(ValueError, match="processed"):
        load_config(root)
