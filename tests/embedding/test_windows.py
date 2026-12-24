"""Feature: Causal sliding windows with exact end alignment and no look-ahead."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from tda_engine.embedding.windows import CausalWindow, iter_causal_windows

WINDOW = 100
N_OBSERVATIONS = 260
STRIDES = (1, 5, 10)
CUTOFFS = (75, 130, 210)


def _assert_windows_match_oracle(
    windows: list[CausalWindow],
    values: np.ndarray,
    timestamps: pd.DatetimeIndex | None,
    window: int,
    min_periods: int | None = None,
    stride: int = 1,
) -> None:
    """Assert every emitted window equals the exact trailing slice ending at end_index."""
    periods = window if min_periods is None else min_periods
    expected_ends = list(range(periods - 1, len(values), stride))
    assert [item.end_index for item in windows] == expected_ends
    for item in windows:
        start = max(0, item.end_index - window + 1)
        expected_values = values[start : item.end_index + 1]
        assert np.array_equal(item.values, expected_values)
        if timestamps is None:
            assert item.timestamp == item.end_index
        else:
            assert item.timestamp == timestamps[item.end_index]


def test_window_alignment_first_end_and_content_for_strides() -> None:
    """Given 260 observations with business-day timestamps and window 100.
    When causal windows are produced for strides 1, 5 and 10.
    Then the first window ends at index 99 and every window/timestamp matches its slice.
    """
    values = np.sin(np.arange(N_OBSERVATIONS, dtype=float) / 7.0)
    dates = pd.bdate_range("2023-01-02", periods=N_OBSERVATIONS)

    for stride in STRIDES:
        windows = list(iter_causal_windows(values, window=WINDOW, stride=stride, timestamps=dates))
        assert windows[0].end_index == WINDOW - 1
        assert windows[0].timestamp == dates[WINDOW - 1]
        assert windows[0].values.shape == (WINDOW,)
        _assert_windows_match_oracle(windows, values, dates, WINDOW, stride=stride)


def test_window_timestamp_defaults_to_end_index() -> None:
    """Given a series and no timestamps.
    When causal windows are produced.
    Then each timestamp equals the integer end_index.
    """
    values = np.arange(30, dtype=float)

    windows = list(iter_causal_windows(values, window=10, stride=4))

    _assert_windows_match_oracle(windows, values, None, 10, stride=4)


def test_window_warmup_default_and_explicit_min_periods() -> None:
    """Given short and long series with default and explicit min_periods.
    When causal windows are produced.
    Then default warm-up emits nothing before a full window while smaller min_periods
    emits growing partial windows that cap at the full window length.
    """
    short = np.arange(50, dtype=float)
    assert list(iter_causal_windows(short, window=100)) == []

    values = np.arange(14, dtype=float)
    windows = list(iter_causal_windows(values, window=10, stride=1, min_periods=4))
    assert [item.end_index for item in windows] == list(range(3, 14))
    assert [len(item.values) for item in windows] == [4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 10]
    _assert_windows_match_oracle(windows, values, None, window=10, min_periods=4, stride=1)


def test_window_input_validation() -> None:
    """Given invalid window/stride/min_periods/rank/timestamp arguments.
    When causal windows are requested.
    Then ValueError is raised with a clear message.
    """
    values = np.arange(20, dtype=float)
    invalid = [
        lambda: list(iter_causal_windows(values, window=0)),
        lambda: list(iter_causal_windows(values, window=-1)),
        lambda: list(iter_causal_windows(values, window=True)),
        lambda: list(iter_causal_windows(values, window=2.0)),
        lambda: list(iter_causal_windows(values, window=5, stride=0)),
        lambda: list(iter_causal_windows(values, window=5, stride=-1)),
        lambda: list(iter_causal_windows(values, window=5, stride=False)),
        lambda: list(iter_causal_windows(values, window=5, stride=1.5)),
        lambda: list(iter_causal_windows(values, window=5, min_periods=0)),
        lambda: list(iter_causal_windows(values, window=5, min_periods=6)),
        lambda: list(iter_causal_windows(values, window=5, min_periods=True)),
        lambda: list(iter_causal_windows(values, window=5, min_periods=2.0)),
        lambda: list(iter_causal_windows(values.reshape(4, 5), window=2)),
        lambda: list(iter_causal_windows(values, window=5, timestamps=["a", "b"])),
        lambda: list(
            iter_causal_windows(values, window=5, timestamps=np.array(values).reshape(4, 5))
        ),
    ]
    for call in invalid:
        with pytest.raises(ValueError):
            call()


def test_window_iterator_is_lazy_with_future_nan() -> None:
    """Given a series whose tail is NaN after index 40.
    When the iterator is created and only the first windows are consumed.
    Then iteration succeeds without any global finiteness validation.
    """
    values = np.arange(60, dtype=float)
    values[40:] = np.nan

    iterator = iter_causal_windows(values, window=10, stride=1)
    assert isinstance(iterator, Iterator)
    first = next(iterator)
    second = next(iterator)
    assert first.end_index == 9
    assert second.end_index == 10
    assert np.array_equal(first.values, np.arange(10, dtype=float))


def test_window_timestamp_null_validation_is_lazy_per_emitted_window() -> None:
    """Given a timestamp list whose future element 40 is null.
    When the iterator is created and early windows are consumed.
    Then early windows succeed and iteration raises only when emitting the
    window whose end timestamp is the null element.
    """
    values = np.arange(60, dtype=float)
    timestamps: list[object] = [f"t{index}" for index in range(60)]
    timestamps[40] = None

    iterator = iter_causal_windows(values, window=10, stride=1, timestamps=timestamps)
    first = next(iterator)
    second = next(iterator)
    assert first.end_index == 9
    assert first.timestamp == "t9"
    assert second.end_index == 10
    assert second.timestamp == "t10"

    emitted: list[int] = []
    with pytest.raises(ValueError, match="timestamps"):
        for item in iterator:
            emitted.append(item.end_index)
    assert emitted == list(range(11, 40))


def test_window_slices_are_copies_not_views() -> None:
    """Given an iterator over a finite series.
    When the source series is mutated after yielding and writing to a yielded
    window is attempted.
    Then yielded arrays are read-only and earlier windows remain unchanged copies.
    """
    values = np.arange(25, dtype=float)
    original = values.copy()
    iterator = iter_causal_windows(values, window=5, stride=1)
    first = next(iterator)
    second = next(iterator)

    assert not first.values.flags.writeable
    with pytest.raises(ValueError):
        first.values[:] = -999.0

    values[0] = -777.0
    assert np.array_equal(first.values, np.arange(5, dtype=float))
    assert np.array_equal(second.values, np.arange(1, 6, dtype=float))
    assert np.array_equal(values[1:], original[1:])


def test_future_poisoning_and_truncation_leave_prior_windows_unchanged() -> None:
    """Given a series and multiple cutoff indices.
    When the future after t is replaced by NaN/extremes or truncated away.
    Then windows with end_index <= t are bit-identical in values, end index and timestamp.
    """
    values = np.sin(np.arange(140, dtype=float) / 5.0)
    dates = pd.bdate_range("2022-01-03", periods=140)
    base = list(iter_causal_windows(values, window=20, stride=3, timestamps=dates))

    for cutoff in CUTOFFS:
        prefix_base = [item for item in base if item.end_index <= cutoff]

        truncated = list(
            iter_causal_windows(
                values[: cutoff + 1],
                window=20,
                stride=3,
                timestamps=dates[: cutoff + 1],
            )
        )
        assert [item.end_index for item in truncated] == [item.end_index for item in prefix_base]
        for left, right in zip(prefix_base, truncated, strict=True):
            assert left.end_index == right.end_index
            assert left.timestamp == right.timestamp
            assert left.values.tobytes() == right.values.tobytes()

        for poison in (np.nan, 1e300, -1e300):
            poisoned = values.copy()
            poisoned[cutoff + 1 :] = poison
            windows = list(iter_causal_windows(poisoned, window=20, stride=3, timestamps=dates))
            prefix_poisoned = [item for item in windows if item.end_index <= cutoff]
            assert len(prefix_poisoned) == len(prefix_base)
            for left, right in zip(prefix_base, prefix_poisoned, strict=True):
                assert left.end_index == right.end_index
                assert left.timestamp == right.timestamp
                assert left.values.tobytes() == right.values.tobytes()


def test_changing_next_observation_does_not_affect_window_ending_at_t() -> None:
    """Given two series identical through index t but differing at t+1.
    When causal windows ending at t are produced.
    Then both windows are bit-identical and shifted windows reflect the change.
    """
    values = np.arange(40, dtype=float)
    modified = values.copy()
    modified[21] = 1e6

    first = list(iter_causal_windows(values, window=10, stride=1))
    second = list(iter_causal_windows(modified, window=10, stride=1))

    window_t = next(item for item in first if item.end_index == 20)
    changed_t = next(item for item in second if item.end_index == 20)
    assert window_t.values.tobytes() == changed_t.values.tobytes()
    window_next = next(item for item in first if item.end_index == 21)
    changed_next = next(item for item in second if item.end_index == 21)
    assert not np.array_equal(window_next.values, changed_next.values)


@dataclass(frozen=True)
class _WindowStub:
    end_index: int
    timestamp: object
    values: np.ndarray


def _leaky_windows(
    values: np.ndarray,
    window: int,
    stride: int,
    timestamps: pd.DatetimeIndex,
) -> list[_WindowStub]:
    """Deliberately leaky helper: shifts each slice one observation forward."""
    result: list[_WindowStub] = []
    for end in range(window - 1, len(values) - 1, stride):
        start = end - window + 1
        result.append(
            _WindowStub(
                end_index=end,
                timestamp=timestamps[end],
                values=np.array(values[start + 1 : end + 2], copy=True),
            )
        )
    return result


def test_alignment_oracle_detects_deliberately_leaky_helper() -> None:
    """Given a deliberately leaky helper whose slice ends at t+1.
    When the alignment oracle is applied to its output.
    Then the oracle raises AssertionError, proving look-ahead is detected.
    """
    values = np.sin(np.arange(60, dtype=float))
    dates = pd.bdate_range("2023-02-01", periods=60)
    leaky = _leaky_windows(values, window=10, stride=3, timestamps=dates)
    leaky_causal: list[CausalWindow] = [
        CausalWindow(item.end_index, item.timestamp, item.values) for item in leaky
    ]

    with pytest.raises(AssertionError):
        _assert_windows_match_oracle(leaky_causal, values, dates, 10, stride=3)
