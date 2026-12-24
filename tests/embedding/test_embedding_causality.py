"""Feature: Causality of Takens embeddings and causal sliding windows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tda_engine.embedding.takens import (
    multivariate_takens_embedding,
    takens_embedding,
)
from tda_engine.embedding.windows import iter_causal_windows

CAUSAL_CUTOFFS = (35, 70, 110, 150)
EXTREME_VALUES = (1e12, -1e12, 1e100, -1e100)


def test_univariate_embedding_truncation_and_future_poisoning() -> None:
    """Given a deterministic series and multiple cutoff indices t.
    When the series is truncated at t or has values after t replaced by extremes.
    Then embedding rows with end_index <= t are bit-identical to the baseline.
    """
    base_values = np.sin(np.arange(180, dtype=float) / 9.0) + 0.01 * np.arange(180)
    dates = pd.bdate_range("2023-01-02", periods=180)

    baseline = takens_embedding(base_values, dim=3, delay=3, timestamps=dates)

    for cutoff in CAUSAL_CUTOFFS:
        prefix_mask = baseline.end_indices <= cutoff
        expected_points = baseline.points[prefix_mask]
        expected_ends = baseline.end_indices[prefix_mask]
        expected_dates = baseline.end_timestamps[prefix_mask]

        truncated = takens_embedding(
            base_values[: cutoff + 1],
            dim=3,
            delay=3,
            timestamps=dates[: cutoff + 1],
        )
        assert truncated.points.tobytes() == expected_points.tobytes()
        assert np.array_equal(truncated.end_indices, expected_ends)
        assert list(truncated.end_timestamps) == list(expected_dates)

        for extreme in EXTREME_VALUES:
            poisoned = base_values.copy()
            poisoned[cutoff + 1 :] = np.where(
                np.arange(len(poisoned) - cutoff - 1) % 2 == 0, extreme, -extreme
            )
            embedded = takens_embedding(poisoned, dim=3, delay=3, timestamps=dates)
            mask = embedded.end_indices <= cutoff
            assert embedded.points[mask].tobytes() == expected_points.tobytes()
            assert np.array_equal(embedded.end_indices[mask], expected_ends)
            assert list(embedded.end_timestamps[mask]) == list(expected_dates)


def test_multivariate_embedding_truncation_and_future_poisoning() -> None:
    """Given a deterministic two-column series and multiple cutoff indices t.
    When the matrix is truncated at t or has rows after t poisoned with extremes.
    Then multivariate embedding rows with end_index <= t remain bit-identical.
    """
    t = np.arange(120, dtype=float)
    base_values = np.column_stack([np.cos(t / 5.0), np.sin(t / 7.0)])
    dates = pd.bdate_range("2024-03-01", periods=120)
    baseline = multivariate_takens_embedding(base_values, dim=2, delay=4, timestamps=dates)

    for cutoff in (25, 60, 95):
        mask = baseline.end_indices <= cutoff
        expected_points = baseline.points[mask]
        expected_ends = baseline.end_indices[mask]
        expected_dates = baseline.end_timestamps[mask]

        truncated = multivariate_takens_embedding(
            base_values[: cutoff + 1],
            dim=2,
            delay=4,
            timestamps=dates[: cutoff + 1],
        )
        assert truncated.points.tobytes() == expected_points.tobytes()
        assert np.array_equal(truncated.end_indices, expected_ends)
        assert list(truncated.end_timestamps) == list(expected_dates)

        poisoned = base_values.copy()
        poisoned[cutoff + 1 :, :] = 1e100
        embedded = multivariate_takens_embedding(poisoned, dim=2, delay=4, timestamps=dates)
        poisoned_mask = embedded.end_indices <= cutoff
        assert embedded.points[poisoned_mask].tobytes() == expected_points.tobytes()
        assert np.array_equal(embedded.end_indices[poisoned_mask], expected_ends)
        assert list(embedded.end_timestamps[poisoned_mask]) == list(expected_dates)


def test_window_truncation_and_nan_or_extreme_future_poisoning() -> None:
    """Given a deterministic series, timestamps, and multiple cutoff indices t.
    When the series is truncated at t or future values are replaced by NaN/extremes.
    Then windows with end_index <= t are bit-identical in all fields.
    """
    values = np.cos(np.arange(200, dtype=float) / 6.0)
    dates = pd.bdate_range("2022-05-02", periods=200)
    baseline = list(iter_causal_windows(values, window=25, stride=4, timestamps=dates))

    for cutoff in CAUSAL_CUTOFFS:
        expected = [item for item in baseline if item.end_index <= cutoff]

        truncated = list(
            iter_causal_windows(
                values[: cutoff + 1],
                window=25,
                stride=4,
                timestamps=dates[: cutoff + 1],
            )
        )
        assert [item.end_index for item in truncated] == [item.end_index for item in expected]
        for left, right in zip(expected, truncated, strict=True):
            assert left.timestamp == right.timestamp
            assert left.values.tobytes() == right.values.tobytes()

        for poison in (np.nan, 1e100, -1e100):
            poisoned = values.copy()
            poisoned[cutoff + 1 :] = poison
            windows = list(iter_causal_windows(poisoned, window=25, stride=4, timestamps=dates))
            prefix = [item for item in windows if item.end_index <= cutoff]
            assert len(prefix) == len(expected)
            for left, right in zip(expected, prefix, strict=True):
                assert left.timestamp == right.timestamp
                assert left.values.tobytes() == right.values.tobytes()


def test_window_at_t_ignores_single_change_at_t_plus_one() -> None:
    """Given two series identical up to index t and differing only at t+1.
    When causal windows with stride 3 are generated.
    Then the last window ending at or before t is bit-identical.
    """
    values = np.arange(80, dtype=float)
    modified = values.copy()
    modified[41] = 1e15

    first = list(iter_causal_windows(values, window=15, stride=3))
    second = list(iter_causal_windows(modified, window=15, stride=3))
    left = [item for item in first if item.end_index <= 40]
    right = [item for item in second if item.end_index <= 40]
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert a.end_index == b.end_index
        assert a.values.tobytes() == b.values.tobytes()
    changed = next(item for item in second if item.end_index >= 41)
    baseline = next(item for item in first if item.end_index == changed.end_index)
    assert not np.array_equal(changed.values, baseline.values)
