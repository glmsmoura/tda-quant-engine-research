"""Feature: baseline return and realized-volatility features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tda_engine.features.volatility import (
    log_returns,
    realized_volatility,
    simple_returns,
)


def test_log_returns_known_values() -> None:
    """Given a price series of 100, 110, and 99.
    When log_returns is computed.
    Then the first return is NaN and the next two equal log(1.1) and log(0.9).
    """
    prices = pd.Series([100.0, 110.0, 99.0])

    returns = log_returns(prices)

    assert np.isnan(returns.iloc[0])
    assert returns.iloc[1] == pytest.approx(np.log(1.1))
    assert returns.iloc[2] == pytest.approx(np.log(0.9))


def test_simple_returns_known_values() -> None:
    """Given a price series of 100, 110, and 99.
    When simple_returns is computed.
    Then the second return is approximately 0.10 and the third approximately -0.10.
    """
    prices = pd.Series([100.0, 110.0, 99.0])

    returns = simple_returns(prices)

    assert returns.iloc[1] == pytest.approx(0.10)
    assert returns.iloc[2] == pytest.approx(-0.10)


def test_realized_volatility_window_math() -> None:
    """Given alternating positive and negative 0.01 returns.
    When realized_volatility is computed with window 2 and annualization 252.
    Then the first value is NaN and later values equal sqrt(252) times the sample standard
    deviation of a two-value window.
    """
    returns = pd.Series([0.01, -0.01, 0.01, -0.01])

    volatility = realized_volatility(returns, window=2, annualization=252)

    expected = np.sqrt(252) * np.std([0.01, -0.01], ddof=1)
    assert np.isnan(volatility.iloc[0])
    assert volatility.iloc[1:].tolist() == pytest.approx([expected] * 3)


def test_realized_volatility_is_zero_for_constant_returns() -> None:
    """Given ten identical 0.005 returns.
    When realized_volatility is computed with window 3 and annualization 252.
    Then every value from the third observation onward is approximately 0.0.
    """
    returns = pd.Series([0.005] * 10)

    volatility = realized_volatility(returns, window=3, annualization=252)

    assert volatility.iloc[2:].tolist() == pytest.approx([0.0] * 8)


def test_invalid_inputs_raise() -> None:
    """Given non-positive prices, a negative price, a too-small window, or zero annualization.
    When the return and volatility helpers are called with those invalid inputs.
    Then each call raises ValueError, with window and annualization messages where
    applicable.
    """
    with pytest.raises(ValueError):
        log_returns(pd.Series([100.0, 0.0]))
    with pytest.raises(ValueError):
        simple_returns(pd.Series([-1.0, 100.0]))
    with pytest.raises(ValueError, match="window"):
        realized_volatility(pd.Series([0.01, 0.02]), window=1)
    with pytest.raises(ValueError, match="annualization"):
        realized_volatility(pd.Series([0.01, 0.02]), window=2, annualization=0)


def test_simple_returns_do_not_forward_fill_nan() -> None:
    """Given prices containing a NaN in the middle of the series.
    When simple_returns is computed.
    Then the first return and returns touching the NaN are NaN while the second return is
    approximately 0.10.
    """
    prices = pd.Series([100.0, 110.0, np.nan, 99.0])

    returns = simple_returns(prices)

    assert np.isnan(returns.iloc[0])
    assert returns.iloc[1] == pytest.approx(0.10)
    assert np.isnan(returns.iloc[2])
    assert np.isnan(returns.iloc[3])


def test_realized_volatility_rejects_invalid_min_periods() -> None:
    """Given three returns and a window of 3.
    When realized_volatility is called with min_periods 0 or 4, then with min_periods 1.
    Then 0 and 4 raise ValueError mentioning min_periods while min_periods 1 returns a
    length-3 series.
    """
    returns = pd.Series([0.01, -0.01, 0.02])

    with pytest.raises(ValueError, match="min_periods"):
        realized_volatility(returns, window=3, min_periods=0)
    with pytest.raises(ValueError, match="min_periods"):
        realized_volatility(returns, window=3, min_periods=4)
    result = realized_volatility(returns, window=3, min_periods=1)
    assert len(result) == 3
