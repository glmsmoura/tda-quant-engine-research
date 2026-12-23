"""Feature: Leakage meta-tests.

Prove the causality checker accepts causal features and catches cheating features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tda_engine.features.volatility import log_returns, realized_volatility


def assert_causal(feature_fn, series: pd.Series, at: pd.Timestamp) -> None:
    """Assert that a feature at ``at`` is identical when future data is removed."""
    full = feature_fn(series).loc[at]
    truncated = feature_fn(series.loc[:at]).loc[at]
    assert np.isclose(full, truncated), (
        f"feature at {at} changes when data after {at} is removed ({full!r} != {truncated!r})"
    )


def _prices() -> pd.Series:
    dates = pd.bdate_range("2020-01-01", periods=30)
    values = 100 + np.sin(np.arange(30) / 3.0) * 5
    return pd.Series(values, index=dates, name="price")


def test_causal_features_pass_the_checker() -> None:
    """Given a sinusoidal price series and a target timestamp at index 10.
    When the causality checker is applied to log_returns and rolling realized_volatility.
    Then both pass because their values are unchanged when future data is removed.
    """
    prices = _prices()
    at = prices.index[10]

    assert_causal(log_returns, prices, at)
    assert_causal(
        lambda series: realized_volatility(log_returns(series), window=5),
        prices,
        at,
    )


def test_centered_rolling_feature_is_caught() -> None:
    """Given a sinusoidal price series and a centered rolling-mean feature.
    When the causality checker is applied at index 10.
    Then it raises AssertionError because future data changes the feature value.
    """
    prices = _prices()
    at = prices.index[10]

    def cheating(series: pd.Series) -> pd.Series:
        return series.rolling(3, center=True, min_periods=1).mean()

    with pytest.raises(AssertionError):
        assert_causal(cheating, prices, at)


def test_shifted_negative_feature_is_caught() -> None:
    """Given a sinusoidal price series and a feature using shift(-1).
    When the causality checker is applied at index 10.
    Then it raises AssertionError because the feature peeks at future data.
    """
    prices = _prices()
    at = prices.index[10]

    def cheating(series: pd.Series) -> pd.Series:
        return series.shift(-1)

    with pytest.raises(AssertionError):
        assert_causal(cheating, prices, at)


def test_causal_checker_passes_on_constant_path() -> None:
    """Given a constant price series of five values.
    When the causality checker is applied to a trailing rolling mean at index 2.
    Then it passes because a constant path cannot expose leakage.
    """
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.Series([100.0] * 5, index=dates)
    # A constant path cannot expose a leak; causality tests must use non-trivial data.
    assert_causal(lambda series: series.rolling(2).mean(), prices, dates[2])
