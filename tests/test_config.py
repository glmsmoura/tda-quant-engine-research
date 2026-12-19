"""Tests for configuration loading."""

from __future__ import annotations

from tda_engine.config import load_config


def test_load_config_matches_phase0_defaults() -> None:
    config = load_config()

    assert config.data.min_history_days == 500
    assert config.data.max_abs_return == 0.5
    assert config.data.price_field == "adj_close"
    assert config.labels.horizon_days == 20
    assert config.labels.drawdown_threshold == 0.07
    assert config.validation.train_years == 5
    assert config.validation.test_months == 6
    assert config.validation.embargo_days == 20
    assert config.validation.expanding is True
    assert config.embedding.window == 100
    assert config.embedding.stride == 10
    assert config.embedding.dim_range == (3, 5)
    assert config.embedding.max_delay == 20
    assert config.topology.homology_dimensions == (0, 1)
    assert config.market.index_symbol == "^GSPC"


def test_configured_paths_point_to_existing_inputs() -> None:
    config = load_config()

    assert config.paths.prices_parquet.exists()
    assert config.paths.earnings_clean.exists()
    assert config.paths.failed_tickers.exists()
    assert config.paths.manifest.exists()
