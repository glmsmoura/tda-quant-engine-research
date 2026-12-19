"""Forward drawdown labels for crash early-warning experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_drawdown(index: pd.Series, horizon: int) -> pd.Series:
    """Maximum drawdown over the next ``horizon`` sessions.

    For each date ``t`` the value is ``min(P[t+1..t+horizon]) / P[t] - 1``.
    The last ``horizon`` observations are ``NaN`` because their forward window
    is incomplete; they must not be treated as non-events.
    """
    if horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(index, pd.Series):
        index = pd.Series(index)

    series = index.astype(float).sort_index()
    if series.index.has_duplicates:
        raise ValueError("index must have unique dates")
    if not series.index.is_monotonic_increasing:
        series = series.sort_index()
    if (series <= 0).any():
        raise ValueError("index levels must be strictly positive")

    future_min = (
        series[::-1]
        .rolling(window=horizon, min_periods=horizon)
        .min()[::-1]
        .shift(-1)
    )
    return (future_min / series - 1.0).rename("forward_drawdown")


def make_drawdown_labels(
    index: pd.Series,
    *,
    horizon: int = 20,
    threshold: float = 0.07,
) -> pd.Series:
    """Binary labels for a forward drawdown of at least ``threshold``.

    Returns ``1.0`` for an event, ``0.0`` for a non-event and ``NaN`` when the
    forward window is incomplete.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must lie in (0, 1)")

    drawdown = forward_drawdown(index, horizon)
    values = np.where(
        drawdown.isna().to_numpy(),
        np.nan,
        (drawdown <= -threshold).astype(float).to_numpy(),
    )
    return pd.Series(values, index=drawdown.index, name="label")
