"""Tests for baseline volatility features."""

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
    prices = pd.Series([100.0, 110.0, 99.0])

    returns = log_returns(prices)

    assert np.isnan(returns.iloc[0])
    assert returns.iloc[1] == pytest.approx(np.log(1.1))
    assert returns.iloc[2] == pytest.approx(np.log(0.9))


def test_simple_returns_known_values() -> None:
    prices = pd.Series([100.0, 110.0, 99.0])

    returns = simple_returns(prices)

    assert returns.iloc[1] == pytest.approx(0.10)
    assert returns.iloc[2] == pytest.approx(-0.10)


def test_realized_volatility_window_math() -> None:
    returns = pd.Series([0.01, -0.01, 0.01, -0.01])

    volatility = realized_volatility(returns, window=2, annualization=252)

    expected = np.sqrt(252) * np.std([0.01, -0.01], ddof=1)
    assert np.isnan(volatility.iloc[0])
    assert volatility.iloc[1:].tolist() == pytest.approx([expected] * 3)


def test_realized_volatility_is_zero_for_constant_returns() -> None:
    returns = pd.Series([0.005] * 10)

    volatility = realized_volatility(returns, window=3, annualization=252)

    assert volatility.iloc[2:].tolist() == pytest.approx([0.0] * 8)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        log_returns(pd.Series([100.0, 0.0]))
    with pytest.raises(ValueError):
        simple_returns(pd.Series([-1.0, 100.0]))
    with pytest.raises(ValueError, match="window"):
        realized_volatility(pd.Series([0.01, 0.02]), window=1)
    with pytest.raises(ValueError, match="annualization"):
        realized_volatility(pd.Series([0.01, 0.02]), window=2, annualization=0)


def test_simple_returns_do_not_forward_fill_nan() -> None:
    prices = pd.Series([100.0, 110.0, np.nan, 99.0])

    returns = simple_returns(prices)

    assert np.isnan(returns.iloc[0])
    assert returns.iloc[1] == pytest.approx(0.10)
    assert np.isnan(returns.iloc[2])
    assert np.isnan(returns.iloc[3])


def test_realized_volatility_rejects_invalid_min_periods() -> None:
    returns = pd.Series([0.01, -0.01, 0.02])

    with pytest.raises(ValueError, match="min_periods"):
        realized_volatility(returns, window=3, min_periods=0)
    with pytest.raises(ValueError, match="min_periods"):
        realized_volatility(returns, window=3, min_periods=4)
    result = realized_volatility(returns, window=3, min_periods=1)
    assert len(result) == 3
