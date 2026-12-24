"""Takens delay-coordinate embeddings for univariate and multivariate series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TakensEmbedding:
    """Delay-coordinate point cloud with exact last-index alignment.

    Array fields are read-only; copy with ``np.array(value, copy=True)`` before
    any in-place mutation.
    """

    points: np.ndarray
    end_indices: np.ndarray
    end_timestamps: np.ndarray | None


# Validation helpers are intentionally local to this module: embeddings
# validate values and timestamps eagerly, whereas the causal-window iterator
# validates timestamp nulls lazily per emitted window.
def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return int(value)


def _as_numeric_array(values: object, name: str) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if raw.dtype.kind in ("b", "U", "S", "c", "V", "M", "m"):
        raise ValueError(f"{name} must be a real numeric array")
    if raw.dtype.kind == "O":
        try:
            raw = raw.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a real numeric array") from exc
    elif raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a real numeric array")
    return np.asarray(raw, dtype=float)


def _validate_univariate(values: object) -> np.ndarray:
    array = _as_numeric_array(values, "values")
    if array.ndim != 1:
        raise ValueError("values must be a 1D array")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must contain only finite values")
    return array


def _validate_multivariate(values: object) -> np.ndarray:
    array = _as_numeric_array(values, "values")
    if array.ndim != 2:
        raise ValueError("values must be a 2D array of shape (n, m)")
    if array.shape[1] < 1:
        raise ValueError("values must have at least one column")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must contain only finite values")
    return array


def _validate_timestamps(timestamps: object, length: int) -> np.ndarray | None:
    if timestamps is None:
        return None
    try:
        array = np.asarray(timestamps)
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamps must be a 1D sequence") from exc
    if array.ndim != 1:
        raise ValueError("timestamps must be a 1D sequence")
    if len(array) != length:
        raise ValueError("timestamps must have the same length as values")
    for item in array:
        if item is None:
            raise ValueError("timestamps must not contain null values")
        try:
            missing = pd.isna(item)
        except TypeError, ValueError:
            missing = False
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            raise ValueError("timestamps must not contain null values")
    return array


def _freeze(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _end_indices(length: int, dim: int, delay: int) -> np.ndarray:
    start = (dim - 1) * delay
    minimum = start + 2
    if length < minimum:
        raise ValueError(
            f"values length must be at least (dim - 1) * delay + 2 ({minimum}); got {length}"
        )
    return np.arange(start, length, dtype=int)


def takens_embedding(
    values: object,
    dim: int,
    delay: int,
    *,
    timestamps: object = None,
) -> TakensEmbedding:
    """Embed a univariate series into delay coordinates ending at each index.

    Row ``k`` with end index ``e`` is
    ``(x[e - (dim - 1) * delay], ..., x[e])``.
    """
    dim_value = _validate_positive_int(dim, "dim")
    delay_value = _validate_positive_int(delay, "delay")
    series = _validate_univariate(values)
    ends = _end_indices(len(series), dim_value, delay_value)
    rows = len(ends)
    points = np.empty((rows, dim_value), dtype=float)
    for coordinate in range(dim_value):
        offset = coordinate * delay_value
        points[:, coordinate] = series[offset : offset + rows]
    checked_timestamps = _validate_timestamps(timestamps, len(series))
    end_timestamps = None if checked_timestamps is None else checked_timestamps[ends].copy()
    return TakensEmbedding(
        points=_freeze(points),
        end_indices=_freeze(ends),
        end_timestamps=None if end_timestamps is None else _freeze(end_timestamps),
    )


def multivariate_takens_embedding(
    values: object,
    dim: int,
    delay: int,
    *,
    timestamps: object = None,
) -> TakensEmbedding:
    """Embed a multivariate series with lag-major, variable-fastest layout.

    Row ``k`` is ``[values[i, :], values[i + delay, :], ...,
    values[i + (dim - 1) * delay, :]]``, giving ``dim * m`` columns.
    """
    dim_value = _validate_positive_int(dim, "dim")
    delay_value = _validate_positive_int(delay, "delay")
    matrix = _validate_multivariate(values)
    length, columns = matrix.shape
    ends = _end_indices(length, dim_value, delay_value)
    rows = len(ends)
    blocks = [matrix[lag * delay_value : lag * delay_value + rows, :] for lag in range(dim_value)]
    points = np.hstack(blocks) if blocks else np.empty((rows, 0), dtype=float)
    checked_timestamps = _validate_timestamps(timestamps, length)
    end_timestamps = None if checked_timestamps is None else checked_timestamps[ends].copy()
    frozen_points = np.asarray(points, dtype=float)
    return TakensEmbedding(
        points=_freeze(frozen_points),
        end_indices=_freeze(ends),
        end_timestamps=None if end_timestamps is None else _freeze(end_timestamps),
    )
