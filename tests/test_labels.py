"""Tests for forward drawdown labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tda_engine.data.labels import forward_drawdown, make_drawdown_labels


def _series(values: list[float]) -> pd.Series:
    dates = pd.bdate_range("2020-01-01", periods=len(values))
    return pd.Series(values, index=dates, dtype=float)


def test_forward_drawdown_v_shape() -> None:
    prices = _series([100, 95, 90, 85, 80, 85, 90, 95, 100])

    drawdown = forward_drawdown(prices, horizon=3)

    assert drawdown.iloc[0] == pytest.approx(-0.15)
    assert drawdown.iloc[1] == pytest.approx(80 / 95 - 1)
    assert drawdown.iloc[2] == pytest.approx(-1 / 9)
    assert drawdown.iloc[3] == pytest.approx(80 / 85 - 1)
    assert drawdown.iloc[6:].isna().all()


def test_drawdown_labels_v_shape() -> None:
    prices = _series([100, 95, 90, 85, 80, 85, 90, 95, 100])

    labels = make_drawdown_labels(prices, horizon=3, threshold=0.10)

    assert labels.iloc[:3].tolist() == [1.0, 1.0, 1.0]
    assert labels.iloc[3:6].tolist() == [0.0, 0.0, 0.0]
    assert labels.iloc[6:].isna().all()


def test_incomplete_forward_window_is_nan_not_zero() -> None:
    prices = _series([100, 101, 102, 103, 104])

    labels = make_drawdown_labels(prices, horizon=2, threshold=0.05)

    assert labels.iloc[:3].tolist() == [0.0, 0.0, 0.0]
    assert labels.iloc[3:].isna().all()


def test_label_at_t_ignores_prices_after_t_plus_horizon() -> None:
    prices = _series([100, 101, 102, 103, 104, 105, 106, 107, 108, 109])
    horizon = 3
    t = 2
    baseline = make_drawdown_labels(prices, horizon=horizon, threshold=0.05)

    modified = prices.copy()
    modified.iloc[t + horizon + 1 :] = 1.0  # crash strictly after the forward window

    altered = make_drawdown_labels(modified, horizon=horizon, threshold=0.05)

    assert altered.iloc[t] == baseline.iloc[t]
    assert not pd.isna(altered.iloc[t])


def test_label_reacts_to_price_inside_window() -> None:
    prices = _series([100, 101, 102, 103, 104])
    baseline = make_drawdown_labels(prices, horizon=3, threshold=0.05)
    assert baseline.iloc[0] == 0.0

    modified = prices.copy()
    modified.iloc[1] = 90.0  # inside the forward window of t=0

    altered = make_drawdown_labels(modified, horizon=3, threshold=0.05)

    assert altered.iloc[0] == 1.0


def test_higher_threshold_never_adds_events() -> None:
    prices = _series([100, 95, 90, 92, 85, 88, 91, 80, 84])
    low = make_drawdown_labels(prices, horizon=2, threshold=0.05)
    high = make_drawdown_labels(prices, horizon=2, threshold=0.10)

    assert (high.fillna(0) <= low.fillna(0)).all()
    assert high.sum() <= low.sum()


def test_invalid_label_arguments() -> None:
    prices = _series([100, 101, 102])
    with pytest.raises(ValueError):
        forward_drawdown(prices, horizon=0)
    with pytest.raises(ValueError):
        make_drawdown_labels(prices, horizon=1, threshold=0.0)
    with pytest.raises(ValueError):
        make_drawdown_labels(prices, horizon=1, threshold=1.0)


def test_negative_and_duplicate_index_levels_rejected() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        forward_drawdown(_series([100, 0, 100]), horizon=1)

    duplicated = pd.Series([100.0, 101.0], index=[pd.Timestamp("2020-01-01")] * 2)
    with pytest.raises(ValueError, match="unique"):
        forward_drawdown(duplicated, horizon=1)


@settings(max_examples=40, deadline=None)
@given(
    prices=st.lists(
        st.floats(min_value=1.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
        min_size=6,
        max_size=30,
    )
)
def test_label_properties(prices: list[float]) -> None:
    series = _series(prices)
    horizon = 2
    threshold = 0.10

    labels = make_drawdown_labels(series, horizon=horizon, threshold=threshold)
    drawdown = forward_drawdown(series, horizon=horizon)

    assert labels.iloc[-horizon:].isna().all()
    valid = labels.dropna()
    assert set(valid.unique()).issubset({0.0, 1.0})
    expected = (drawdown.dropna() <= -threshold).astype(float)
    assert np.array_equal(valid.to_numpy(), expected.to_numpy())


def test_forward_drawdown_rejects_unsorted_index() -> None:
    prices = _series([100, 95, 90, 85, 80, 85, 90, 95, 100])
    shuffled = prices.sample(frac=1.0, random_state=7)

    with pytest.raises(ValueError, match="sorted"):
        forward_drawdown(shuffled, horizon=3)
    with pytest.raises(ValueError, match="sorted"):
        make_drawdown_labels(shuffled, horizon=3, threshold=0.10)
