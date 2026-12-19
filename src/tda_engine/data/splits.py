"""Walk-forward splits with purging and embargo."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold expressed as positional indices."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_idx: np.ndarray
    test_idx: np.ndarray

    @property
    def n_train(self) -> int:
        return int(len(self.train_idx))

    @property
    def n_test(self) -> int:
        return int(len(self.test_idx))


class WalkForwardSplit:
    """Expanding or rolling walk-forward splitter.

    The splitter purges the last ``horizon_days`` training observations (their
    labels would peek into the test period) and then adds an extra
    ``embargo_days`` gap. Both gaps are measured in observed trading days, not
    calendar days.
    """

    def __init__(
        self,
        *,
        train_years: int = 5,
        test_months: int = 6,
        embargo_days: int = 20,
        horizon_days: int = 20,
        expanding: bool = True,
        min_train_days: int = 252,
    ) -> None:
        if train_years < 1:
            raise ValueError("train_years must be >= 1")
        if test_months < 1:
            raise ValueError("test_months must be >= 1")
        if embargo_days < 0:
            raise ValueError("embargo_days must be >= 0")
        if horizon_days < 0:
            raise ValueError("horizon_days must be >= 0")
        if min_train_days < 1:
            raise ValueError("min_train_days must be >= 1")

        self.train_years = int(train_years)
        self.test_months = int(test_months)
        self.embargo_days = int(embargo_days)
        self.horizon_days = int(horizon_days)
        self.expanding = bool(expanding)
        self.min_train_days = int(min_train_days)

    @property
    def purge_days(self) -> int:
        return self.horizon_days + self.embargo_days

    def split(self, dates: pd.DatetimeIndex | list[pd.Timestamp]) -> Iterator[Fold]:
        """Yield folds for a sorted collection of observation dates."""
        index = pd.DatetimeIndex(pd.to_datetime(dates)).sort_values().unique()
        n_dates = len(index)
        if n_dates == 0:
            return

        cursor = index[0] + pd.DateOffset(years=self.train_years)
        fold_number = 0

        while cursor <= index[-1]:
            test_start_pos = int(index.searchsorted(cursor, side="left"))
            if test_start_pos >= n_dates:
                break

            test_start = index[test_start_pos]
            test_end_cursor = test_start + pd.DateOffset(months=self.test_months)
            test_end_pos = int(index.searchsorted(test_end_cursor, side="left"))
            if test_end_pos <= test_start_pos:
                test_end_pos = min(n_dates, test_start_pos + 1)

            test_idx = np.arange(test_start_pos, test_end_pos)
            train_end_pos = test_start_pos - 1 - self.purge_days

            if train_end_pos >= 0:
                if self.expanding:
                    train_start_pos = 0
                else:
                    train_start_cursor = test_start - pd.DateOffset(years=self.train_years)
                    train_start_pos = int(index.searchsorted(train_start_cursor, side="left"))

                n_train = train_end_pos - train_start_pos + 1
                if n_train >= self.min_train_days:
                    train_idx = np.arange(train_start_pos, train_end_pos + 1)
                    yield Fold(
                        fold=fold_number,
                        train_start=index[train_start_pos],
                        train_end=index[train_end_pos],
                        test_start=index[test_start_pos],
                        test_end=index[test_end_pos - 1],
                        train_idx=train_idx,
                        test_idx=test_idx,
                    )
                    fold_number += 1

            if test_end_pos >= n_dates:
                break
            cursor = index[test_end_pos]
