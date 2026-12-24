"""Deterministic AMI/FNN embedding diagnostics and training-only selection.

Cao's E1/E2 statistic is deliberately not implemented; it is an optional
diagnostic omitted from this phase and never reported as computed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy.spatial import cKDTree

# Diagnostic validation stays local to this module to keep the public
# submodules independent; rules and messages intentionally mirror the embedding
# contracts without introducing a coupled shared validation layer.


@dataclass(frozen=True)
class EmbeddingDiagnostics:
    """Immutable diagnostics and selected parameters for a time series."""

    ami_curve: tuple[float, ...]
    fnn_curve: tuple[tuple[int, float], ...]
    selected_dimension: int
    selected_delay: int
    delay_fallback: bool
    dimension_fallback: bool
    n_bins: int
    theiler_window: int
    fnn_rtol: float
    fnn_threshold: float
    dim_range: tuple[int, int]
    max_delay: int


Selector = Callable[..., tuple[int, int, EmbeddingDiagnostics]]


def _as_real_array(values: object, name: str) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc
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


def _validate_series(values: object) -> np.ndarray:
    array = _as_real_array(values, "values")
    if array.ndim != 1:
        raise ValueError("values must be a 1D array")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must contain only finite values")
    return array


def _validate_int(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _validate_real(
    value: object,
    name: str,
    *,
    positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be > 0")
    if not positive and result < 0.0:
        raise ValueError(f"{name} must be >= 0")
    return result


def _validate_dim_range(dim_range: object) -> tuple[int, int]:
    if isinstance(dim_range, (str, bytes)):
        raise ValueError("dim_range must be a pair of integers (low, high)")
    try:
        items = tuple(cast(Iterable[object], dim_range))
    except TypeError as exc:
        raise ValueError("dim_range must be a pair of integers (low, high)") from exc
    if len(items) != 2:
        raise ValueError("dim_range must contain exactly two values (low, high)")
    low = _validate_int(items[0], "dim_range low", minimum=1)
    high = _validate_int(items[1], "dim_range high", minimum=1)
    if low > high:
        raise ValueError("dim_range must satisfy 1 <= low <= high")
    return low, high


def ami_curve(
    values: object,
    max_delay: int,
    *,
    n_bins: int = 16,
) -> np.ndarray:
    """Return average mutual information in nats for lags 1..max_delay."""
    series = _validate_series(values)
    delay_limit = _validate_int(max_delay, "max_delay", minimum=1)
    bins = _validate_int(n_bins, "n_bins", minimum=2)
    if delay_limit >= len(series):
        raise ValueError("max_delay must be smaller than the series length")

    minimum = float(np.min(series))
    maximum = float(np.max(series))
    if minimum == maximum:
        return np.zeros(delay_limit, dtype=float)
    edges = np.linspace(minimum, maximum, bins + 1)
    curve = np.empty(delay_limit, dtype=float)
    length = len(series)
    for lag in range(1, delay_limit + 1):
        left = series[: length - lag]
        right = series[lag:]
        counts, _, _ = np.histogram2d(left, right, bins=(edges, edges))
        total = float(counts.sum())
        joint = counts / total
        p_left = joint.sum(axis=1, keepdims=True)
        p_right = joint.sum(axis=0, keepdims=True)
        mask = joint > 0.0
        marginal_product = p_left * p_right
        value = float(np.sum(joint[mask] * np.log(joint[mask] / marginal_product[mask])))
        curve[lag - 1] = max(0.0, value)
    return curve


def _validate_ami(values: object) -> np.ndarray:
    array = _as_real_array(values, "ami")
    if array.ndim != 1:
        raise ValueError("ami must be a 1D array")
    if len(array) == 0:
        raise ValueError("ami must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError("ami must contain only finite values")
    return array


def choose_delay(ami: object) -> tuple[int, bool]:
    """Choose the first interior local minimum or fall back to the global minimum."""
    curve = _validate_ami(ami)
    count = len(curve)
    if count >= 3:
        for index in range(1, count - 1):
            if curve[index] < curve[index - 1] and curve[index] <= curve[index + 1]:
                return int(index + 1), False
    global_minimum = int(np.argmin(curve))
    return int(global_minimum + 1), True


def _validate_fnn_options(
    delay: object,
    dim_range: object,
    theiler_window: object,
    rtol: object,
    atol: object,
) -> tuple[int, tuple[int, int], int, float, float]:
    delay_value = _validate_int(delay, "delay", minimum=1)
    bounds = _validate_dim_range(dim_range)
    theiler_value = _validate_int(theiler_window, "theiler_window", minimum=0)
    rtol_value = _validate_real(rtol, "rtol", positive=True)
    atol_value = float(_validate_real(atol, "atol"))
    return delay_value, bounds, theiler_value, rtol_value, atol_value


def _nearest_neighbors(points: np.ndarray, theiler_window: int) -> tuple[np.ndarray, np.ndarray]:
    """Find nearest valid neighbors and Euclidean distances for each row.

    Uses a cKDTree shortlist with deterministic smallest-index tie-breaking.
    Degenerate clouds with many identical points can trigger the boundary
    ``query_ball_point`` fallback on many rows and degrade toward O(M^2);
    accepted for P1.4 because market embedding clouds are not mass-degenerate.
    """
    count = len(points)
    tree = cKDTree(points)
    candidate_count = min(count, 2 * theiler_window + 2)
    raw_distances, raw_indices = tree.query(points, k=candidate_count, workers=1)
    distances = np.asarray(raw_distances, dtype=float)
    candidate_indices = np.asarray(raw_indices, dtype=int)
    if distances.ndim == 1:
        distances = distances.reshape(count, 1)
        candidate_indices = candidate_indices.reshape(count, 1)

    positions = np.arange(count)
    excluded = np.abs(positions[:, None] - candidate_indices) <= theiler_window
    masked_distances = np.where(excluded, np.inf, distances)
    min_distances = np.min(masked_distances, axis=1)

    # At most 2*theiler_window + 1 indices are excluded, so the k-nearest
    # candidates always contain a valid neighbor. When the minimal valid
    # distance is strictly below the k-th distance, every tie at that minimum is
    # already inside the candidate set and can be resolved vectorially by the
    # smallest index. Only boundary-tie rows need a ball query for extra ties.
    equal_min = (~excluded) & (distances == min_distances[:, None])
    nearest = np.min(np.where(equal_min, candidate_indices, count), axis=1)
    max_distances = np.max(distances, axis=1)
    boundary_tolerance = np.maximum(np.abs(max_distances), 1.0) * 1e-12
    at_boundary = min_distances >= max_distances - boundary_tolerance
    for row_value in np.flatnonzero(at_boundary):
        row = int(row_value)
        base_distance = float(min_distances[row])
        radius = base_distance + max(abs(base_distance), 1.0) * 1e-12
        ball = tree.query_ball_point(points[row], r=radius)
        valid = [int(index) for index in ball if abs(row - int(index)) > theiler_window]
        if not valid:
            valid = [
                int(index)
                for index in candidate_indices[row]
                if abs(row - int(index)) > theiler_window
            ]
        differences = points[valid] - points[row]
        squared = np.einsum("ij,ij->i", differences, differences)
        best_squared = np.min(squared)
        nearest[row] = min(
            index for index, value in zip(valid, squared, strict=True) if value == best_squared
        )

    chosen_differences = points - points[nearest]
    min_squared = np.einsum("ij,ij->i", chosen_differences, chosen_differences)
    return nearest, np.sqrt(np.maximum(min_squared, 0.0))


def false_nearest_neighbor_curve(
    values: object,
    delay: int,
    dim_range: tuple[int, int] = (3, 5),
    *,
    theiler_window: int = 10,
    rtol: float = 10.0,
    atol: float = 1e-12,
) -> tuple[tuple[int, float], ...]:
    """Return false-nearest-neighbor fractions for each candidate dimension."""
    series = _validate_series(values)
    delay_value, bounds, theiler, rtol_value, atol_value = _validate_fnn_options(
        delay, dim_range, theiler_window, rtol, atol
    )
    low, high = bounds
    minimum = 2 * theiler + 2
    high_count = len(series) - high * delay_value
    if high_count < minimum:
        raise ValueError(
            f"series is too short for FNN at dimension {high}: "
            f"need M >= {minimum}, got {high_count}"
        )
    pairs: list[tuple[int, float]] = []
    for dimension in range(low, high + 1):
        count = len(series) - dimension * delay_value
        base = np.empty((count, dimension), dtype=float)
        for coordinate in range(dimension):
            offset = coordinate * delay_value
            base[:, coordinate] = series[offset : offset + count]
        extra = series[dimension * delay_value : dimension * delay_value + count]
        nearest, distance = _nearest_neighbors(base, theiler)
        extra_difference = np.abs(extra - extra[nearest])
        safe_distance = np.where(distance > atol_value, distance, 1.0)
        ratio = extra_difference / safe_distance
        is_false = np.where(
            distance <= atol_value,
            extra_difference > atol_value,
            ratio > rtol_value,
        )
        pairs.append((int(dimension), float(np.mean(is_false))))
    return tuple(pairs)


def _validate_fnn_curve(curve: object) -> tuple[tuple[int, float], ...]:
    if isinstance(curve, (str, bytes)):
        raise ValueError("curve must contain (dim, fraction) pairs")
    try:
        raw_items = list(cast(Iterable[object], curve))
    except TypeError as exc:
        raise ValueError("curve must contain (dim, fraction) pairs") from exc
    if not raw_items:
        raise ValueError("curve must be non-empty")
    validated: list[tuple[int, float]] = []
    for item in raw_items:
        if isinstance(item, (str, bytes)):
            raise ValueError("curve entries must be (dim, fraction) pairs")
        try:
            pair = tuple(cast(Iterable[object], item))
        except TypeError as exc:
            raise ValueError("curve entries must be (dim, fraction) pairs") from exc
        if len(pair) != 2:
            raise ValueError("curve entries must be (dim, fraction) pairs")
        dimension = _validate_int(pair[0], "dimension", minimum=1)
        fraction = _validate_real(pair[1], "fraction")
        if fraction > 1.0:
            raise ValueError("fraction must be in [0, 1]")
        validated.append((dimension, fraction))
    return tuple(validated)


def choose_dimension(
    curve: Iterable[tuple[int, float]],
    threshold: float = 0.05,
) -> tuple[int, bool]:
    """Choose the smallest dimension at or below threshold, else smallest fraction."""
    threshold_value = _validate_real(threshold, "threshold")
    pairs = _validate_fnn_curve(curve)
    passing = [dimension for dimension, fraction in pairs if fraction <= threshold_value]
    if passing:
        return min(passing), False
    best_dimension, _ = min(pairs, key=lambda item: (item[1], item[0]))
    return best_dimension, True


def select_embedding_parameters(
    values: object,
    dim_range: tuple[int, int] = (3, 5),
    max_delay: int = 20,
    *,
    n_bins: int = 16,
    theiler_window: int = 10,
    fnn_rtol: float = 10.0,
    fnn_threshold: float = 0.05,
) -> tuple[int, int, EmbeddingDiagnostics]:
    """Select delay via AMI and dimension via FNN on the supplied series only."""
    series = _validate_series(values)
    bounds = _validate_dim_range(dim_range)
    delay_limit = _validate_int(max_delay, "max_delay", minimum=1)
    bins = _validate_int(n_bins, "n_bins", minimum=2)
    theiler = _validate_int(theiler_window, "theiler_window", minimum=0)
    rtol_value = _validate_real(fnn_rtol, "fnn_rtol", positive=True)
    threshold_value = _validate_real(fnn_threshold, "fnn_threshold")

    ami = ami_curve(series, delay_limit, n_bins=bins)
    delay, delay_fallback = choose_delay(ami)
    fnn = false_nearest_neighbor_curve(
        series,
        delay,
        bounds,
        theiler_window=theiler,
        rtol=rtol_value,
        atol=1e-12,
    )
    dimension, dimension_fallback = choose_dimension(fnn, threshold=threshold_value)
    diagnostics = EmbeddingDiagnostics(
        ami_curve=tuple(float(value) for value in ami),
        fnn_curve=tuple((int(dim), float(frac)) for dim, frac in fnn),
        selected_dimension=int(dimension),
        selected_delay=int(delay),
        delay_fallback=bool(delay_fallback),
        dimension_fallback=bool(dimension_fallback),
        n_bins=int(bins),
        theiler_window=int(theiler),
        fnn_rtol=float(rtol_value),
        fnn_threshold=float(threshold_value),
        dim_range=(int(bounds[0]), int(bounds[1])),
        max_delay=int(delay_limit),
    )
    return int(dimension), int(delay), diagnostics


def fit_embedding_parameters(
    training_values: object,
    dim_range: tuple[int, int] = (3, 5),
    max_delay: int = 20,
    *,
    selector: Selector = select_embedding_parameters,
    **selection_kwargs: Any,
) -> tuple[int, int, EmbeddingDiagnostics]:
    """Fit embedding parameters on training values only with an injectable selector."""
    if not callable(selector):
        raise ValueError("selector must be callable")
    return selector(
        training_values,
        dim_range=dim_range,
        max_delay=max_delay,
        **selection_kwargs,
    )
