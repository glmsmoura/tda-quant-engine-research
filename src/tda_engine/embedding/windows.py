"""Causal sliding windows with strict end-index timestamp alignment."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CausalWindow:
    """A trailing observation window ending at a known index and timestamp.

    ``values`` is a read-only private copy; copy with
    ``np.array(value, copy=True)`` before any in-place mutation.
    """

    end_index: int
    timestamp: object
    values: np.ndarray


# Structural timestamps validation is eager, while null-value checks run only
# for emitted windows so future metadata cannot affect earlier iteration.
def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return int(value)


def _validate_min_periods(value: object, window: int) -> int:
    if value is None:
        return window
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("min_periods must be an integer")
    periods = int(value)
    if not 1 <= periods <= window:
        raise ValueError("min_periods must satisfy 1 <= min_periods <= window")
    return periods


def _validate_values_structure(values: object) -> int:
    if isinstance(values, (str, bytes)):
        raise ValueError("values must be a 1D numeric sequence")
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError("values must be a 1D sequence")
        return len(values)
    if hasattr(values, "ndim"):
        if int(values.ndim) != 1:
            raise ValueError("values must be a 1D sequence")
        return len(values)  # type: ignore[arg-type]
    try:
        length = len(values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("values must be a 1D sequence") from exc
    if length:
        first = values[0]  # type: ignore[index]
        if np.ndim(first) != 0:
            raise ValueError("values must be a 1D sequence")
    return length


def _validate_timestamps(timestamps: object, length: int) -> np.ndarray | None:
    if timestamps is None:
        return None
    try:
        array = np.asarray(timestamps, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamps must be a 1D sequence") from exc
    if array.ndim != 1:
        raise ValueError("timestamps must be a 1D sequence")
    if len(array) != length:
        raise ValueError("timestamps must have length equal to values")
    return array


def _validate_timestamp_value(item: object) -> None:
    if item is None:
        raise ValueError("timestamps must not contain null values")
    try:
        missing = pd.isna(item)
    except TypeError, ValueError:
        missing = False
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        raise ValueError("timestamps must not contain null values")


def _slice_copy(values: object, start: int, end: int) -> np.ndarray:
    if hasattr(values, "iloc"):
        data = values.iloc[start:end].to_numpy(copy=True)
    else:
        data = values[start:end]  # type: ignore[index]
    copied = np.array(data, copy=True)
    copied.setflags(write=False)
    return copied


def iter_causal_windows(
    values: object,
    window: int,
    stride: int = 1,
    *,
    timestamps: object = None,
    min_periods: int | None = None,
) -> Iterator[CausalWindow]:
    """Yield trailing causal windows lazily without checking future finiteness.

    End indices start at ``min_periods - 1`` and advance by ``stride`` while
    below the series length. Each window is a read-only private copy of
    ``values[max(0, end_index - window + 1) : end_index + 1]``. Timestamp
    rank/length structure is validated eagerly as in-memory metadata, while
    per-element null checks run lazily for each emitted window.
    """
    window_value = _validate_positive_int(window, "window")
    stride_value = _validate_positive_int(stride, "stride")
    periods = _validate_min_periods(min_periods, window_value)
    length = _validate_values_structure(values)
    checked_timestamps = _validate_timestamps(timestamps, length)

    def _generate() -> Iterator[CausalWindow]:
        end_index = periods - 1
        while end_index < length:
            start = max(0, end_index - window_value + 1)
            window_values = _slice_copy(values, start, end_index + 1)
            if checked_timestamps is None:
                timestamp: object = end_index
            else:
                timestamp = checked_timestamps[end_index]
                _validate_timestamp_value(timestamp)
            yield CausalWindow(
                end_index=int(end_index),
                timestamp=timestamp,
                values=window_values,
            )
            end_index += stride_value

    return _generate()
