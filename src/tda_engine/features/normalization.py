"""Causal trailing normalization for Phase 1 feature series.

The normalizer is strictly trailing: the value at position ``t`` depends only
on observations at positions ``<= t`` inside the trailing lookback window.
NaN observations are treated as missing inputs and are never filled; a row is
emitted only when at least ``min_periods`` finite observations are available.
"""

from __future__ import annotations

import numpy as np

DEFAULT_LOOKBACK = 252


def _validate_series(values: object) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError("values must be a real numeric 1D array") from exc
    if raw.dtype.kind in ("b", "U", "S", "c", "V", "M", "m"):
        raise ValueError("values must be a real numeric 1D array")
    if raw.dtype.kind == "O":
        try:
            raw = raw.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("values must be a real numeric 1D array") from exc
    elif raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError("values must be a real numeric 1D array")
    array = np.asarray(raw, dtype=float)
    if array.ndim != 1:
        raise ValueError("values must be a 1D array")
    if np.any(np.isinf(array)):
        raise ValueError("values must not contain infinite entries")
    return array


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return int(value)


def trailing_robust_z(
    values: object,
    *,
    lookback: int = DEFAULT_LOOKBACK,
    min_periods: int | None = None,
) -> np.ndarray:
    """Return a causal trailing robust z-score series.

    For position ``t`` the trailing window is
    ``values[max(0, t - lookback + 1) : t + 1]`` restricted to finite entries.
    If fewer than ``min_periods`` finite entries exist (or the current value is
    NaN), the output is NaN. Otherwise:

    - ``z = (x_t - median) / IQR`` with ``IQR = Q75 - Q25`` computed with
      linear quantile interpolation, when ``IQR > 0``;
    - fallback ``z = (x_t - mean) / std`` with population standard deviation
      ``ddof = 0`` when ``IQR == 0``;
    - NaN when both ``IQR == 0`` and the fallback ``std == 0`` (constant or
      degenerate dispersion; no arbitrary zero is fabricated).

    ``min_periods`` defaults to ``lookback`` so warm-up rows are NaN until a
    complete trailing window of finite observations is available. The input is
    never mutated and the returned float array is read-only.
    """
    series = _validate_series(values)
    lookback_value = _validate_positive_int(lookback, "lookback")
    if min_periods is None:
        periods = lookback_value
    else:
        if (
            isinstance(min_periods, bool)
            or not isinstance(min_periods, (int, np.integer))
            or not 1 <= int(min_periods) <= lookback_value
        ):
            raise ValueError("min_periods must satisfy 1 <= min_periods <= lookback")
        periods = int(min_periods)

    output = np.full(len(series), np.nan, dtype=float)
    for index in range(len(series)):
        current = float(series[index])
        if np.isnan(current):
            continue
        start = max(0, index - lookback_value + 1)
        window = series[start : index + 1]
        finite = window[np.isfinite(window)]
        if finite.size < periods:
            continue
        median = float(np.median(finite))
        lower, upper = np.quantile(finite, [0.25, 0.75])
        iqr = float(upper - lower)
        if iqr > 0.0:
            output[index] = (current - median) / iqr
            continue
        mean = float(np.mean(finite))
        std = float(np.std(finite, ddof=0))
        if std > 0.0:
            output[index] = (current - mean) / std
    output.setflags(write=False)
    return output
