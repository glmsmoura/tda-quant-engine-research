"""Volatility features used as baselines for topological signals."""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(prices: pd.Series) -> pd.Series:
    """Continuously compounded returns: ``log(P_t / P_{t-1})``."""
    series = prices.astype(float)
    if (series <= 0).any():
        raise ValueError("prices must be strictly positive")
    return np.log(series / series.shift(1)).rename("log_return")


def simple_returns(prices: pd.Series) -> pd.Series:
    """Simple returns: ``P_t / P_{t-1} - 1``."""
    series = prices.astype(float)
    if (series <= 0).any():
        raise ValueError("prices must be strictly positive")
    return series.pct_change(fill_method=None).rename("return")


def realized_volatility(
    returns: pd.Series,
    *,
    window: int = 20,
    annualization: int = 252,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling standard deviation of returns, annualised."""
    if window < 2:
        raise ValueError("window must be >= 2")
    if annualization < 1:
        raise ValueError("annualization must be >= 1")
    periods = window if min_periods is None else int(min_periods)
    if not 1 <= periods <= window:
        raise ValueError("min_periods must satisfy 1 <= min_periods <= window")
    volatility = returns.rolling(window=window, min_periods=periods).std(ddof=1)
    return (volatility * np.sqrt(annualization)).rename("realized_volatility")
