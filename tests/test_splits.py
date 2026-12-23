"""Feature: walk-forward data splits with purging and embargo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tda_engine.data.splits import WalkForwardSplit


def _dates() -> pd.DatetimeIndex:
    return pd.bdate_range("2010-01-01", "2018-12-31")


def test_walk_forward_produces_ordered_non_overlapping_folds() -> None:
    """Given business dates from 2010 through 2018 and an expanding 2-year train, 6-month test,
    10-day embargo, 5-day horizon, 200-day minimum train splitter.
    When the splitter yields folds.
    Then more than 5 folds are returned with disjoint train and test indices, bounds
    matching fold timestamps, train_end before test_start, ordered non-overlapping test
    periods, and contiguous fold numbering.
    """
    dates = _dates()
    splitter = WalkForwardSplit(
        train_years=2,
        test_months=6,
        embargo_days=10,
        horizon_days=5,
        expanding=True,
        min_train_days=200,
    )

    folds = list(splitter.split(dates))

    assert len(folds) > 5
    for fold in folds:
        assert len(np.intersect1d(fold.train_idx, fold.test_idx)) == 0
        assert fold.n_train >= 200
        assert fold.n_test > 0
        assert dates[fold.train_idx[0]] == fold.train_start
        assert dates[fold.train_idx[-1]] == fold.train_end
        assert dates[fold.test_idx[0]] == fold.test_start
        assert dates[fold.test_idx[-1]] == fold.test_end
        assert fold.train_end < fold.test_start

    for previous, current in zip(folds, folds[1:], strict=False):
        assert previous.test_end < current.test_start
        assert dates.get_loc(current.test_start) == dates.get_loc(previous.test_end) + 1
        assert current.fold == previous.fold + 1


def test_purge_and_embargo_gap_in_trading_days() -> None:
    """Given the base expanding splitter on 2010-2018 business dates.
    When folds are generated.
    Then each fold's train-to-test gap equals horizon_days plus embargo_days and no training
    label window reaches the test period.
    """
    dates = _dates()
    splitter = WalkForwardSplit(
        train_years=2,
        test_months=6,
        embargo_days=10,
        horizon_days=5,
        expanding=True,
        min_train_days=200,
    )

    folds = list(splitter.split(dates))
    assert folds
    for fold in folds:
        train_end_pos = int(dates.get_loc(fold.train_end))
        test_start_pos = int(dates.get_loc(fold.test_start))
        gap = test_start_pos - train_end_pos - 1
        assert gap == splitter.horizon_days + splitter.embargo_days
        # No training label window reaches the test period.
        assert train_end_pos + splitter.horizon_days < test_start_pos


def test_expanding_keeps_initial_train_start() -> None:
    """Given an expanding splitter with a 2-year initial train window.
    When folds are generated over the date range.
    Then folds exist and every fold keeps train_start at the first date.
    """
    dates = _dates()
    splitter = WalkForwardSplit(
        train_years=2,
        test_months=6,
        embargo_days=5,
        horizon_days=5,
        expanding=True,
        min_train_days=200,
    )

    folds = list(splitter.split(dates))
    assert folds
    assert all(fold.train_start == dates[0] for fold in folds)


def test_rolling_window_moves_train_start() -> None:
    """Given a rolling splitter with expanding disabled.
    When folds are generated over the date range.
    Then more than 3 folds appear, the first train_start starts near the first date, the
    last train_start moves later, and each train span exceeds 365 days.
    """
    dates = _dates()
    splitter = WalkForwardSplit(
        train_years=2,
        test_months=6,
        embargo_days=5,
        horizon_days=5,
        expanding=False,
        min_train_days=200,
    )

    folds = list(splitter.split(dates))
    assert len(folds) > 3
    assert folds[0].train_start <= dates[0] + pd.Timedelta(days=7)
    assert folds[-1].train_start > folds[0].train_start
    for fold in folds:
        span = fold.train_end - fold.train_start
        assert span > pd.Timedelta(days=365)


def test_short_history_yields_no_folds() -> None:
    """Given only 100 business days of dates and a splitter requiring 2 years of training.
    When the splitter attempts to produce folds.
    Then the result is an empty list.
    """
    dates = pd.bdate_range("2010-01-01", periods=100)
    splitter = WalkForwardSplit(train_years=2, test_months=6, min_train_days=50)

    assert list(splitter.split(dates)) == []


def test_empty_dates_yield_no_folds() -> None:
    """Given an empty list of dates and the default splitter.
    When the splitter attempts to produce folds.
    Then the result is an empty list.
    """
    splitter = WalkForwardSplit()
    assert list(splitter.split([])) == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"train_years": 0}, "train_years"),
        ({"test_months": 0}, "test_months"),
        ({"embargo_days": -1}, "embargo_days"),
        ({"horizon_days": -1}, "horizon_days"),
        ({"min_train_days": 0}, "min_train_days"),
    ],
)
def test_invalid_parameters_raise(kwargs: dict, match: str) -> None:
    """Given a splitter parameter set to zero or a negative value.
    When WalkForwardSplit is constructed with those keyword arguments.
    Then a ValueError is raised matching the offending parameter name.
    """
    with pytest.raises(ValueError, match=match):
        WalkForwardSplit(**kwargs)
