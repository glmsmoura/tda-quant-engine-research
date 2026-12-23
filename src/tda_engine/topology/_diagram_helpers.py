"""Internal shared helpers for diagram vectorizations and distances.

These validation, bar-extraction, landscape-tent, and exact polynomial
integration utilities are shared by ``vectorize`` and ``distances`` without
introducing circular imports. They are private implementation details.
"""

from __future__ import annotations

import math

import numpy as np

from tda_engine.topology.diagrams import PersistenceDiagram


def _require_diagram(diagram: object) -> PersistenceDiagram:
    if not isinstance(diagram, PersistenceDiagram):
        raise TypeError("diagram must be a PersistenceDiagram")
    return diagram


def _bar_array(diagram: PersistenceDiagram) -> np.ndarray:
    """Return positive finite bars as an ``(n, 2)`` birth/death array."""
    positive = _require_diagram(diagram).positive_bars()
    if positive.is_empty:
        return np.empty((0, 2), dtype=float)
    return np.column_stack([positive.birth, positive.death])


def _validate_p_value(p: object) -> float:
    if isinstance(p, bool) or not isinstance(p, (int, float, np.integer, np.floating)):
        raise ValueError("p must be a number >= 1 or +inf")
    value = float(p)
    if np.isnan(value) or value < 1.0:
        raise ValueError("p must be >= 1 or +inf")
    return value


def _validate_top_k(top_k: object) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    return int(top_k)


def _validate_max_layers(max_layers: object) -> int:
    if (
        isinstance(max_layers, bool)
        or not isinstance(max_layers, (int, np.integer))
        or max_layers < 1
    ):
        raise ValueError("max_layers must be a positive integer")
    return int(max_layers)


def _validate_grid(
    grid: object,
    *,
    minimum_points: int,
    strictly_increasing: bool,
) -> np.ndarray:
    try:
        array = np.asarray(grid, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("grid must be a finite 1D numeric array") from exc
    if array.ndim != 1:
        raise ValueError("grid must be a 1D array")
    if len(array) < minimum_points:
        raise ValueError(f"grid must contain at least {minimum_points} points")
    if not np.all(np.isfinite(array)):
        raise ValueError("grid must contain only finite values")
    if strictly_increasing and len(array) > 1 and np.any(np.diff(array) <= 0.0):
        raise ValueError("grid must be strictly increasing")
    return array


def _tent_values_at(bars: np.ndarray, t: float) -> np.ndarray:
    if len(bars) == 0:
        return np.empty(0, dtype=float)
    return np.maximum(0.0, np.minimum(t - bars[:, 0], bars[:, 1] - t))


def _sorted_layers(bars: np.ndarray, t: float, layers: int) -> np.ndarray:
    result = np.zeros(layers, dtype=float)
    if layers == 0 or len(bars) == 0:
        return result
    values = _tent_values_at(bars, t)
    values.sort()
    take = min(layers, len(values))
    result[:take] = values[::-1][:take]
    return result


def _tent_breakpoints(bars: np.ndarray) -> np.ndarray:
    """Return all endpoints, peaks, and tent intersection abscissae."""
    if len(bars) == 0:
        return np.empty(0, dtype=float)
    segments: list[tuple[float, float, float, float]] = []
    points: list[float] = []
    for birth, death in bars:
        birth_value = float(birth)
        death_value = float(death)
        midpoint = 0.5 * (birth_value + death_value)
        points.extend([birth_value, midpoint, death_value])
        segments.append((birth_value, midpoint, 1.0, -birth_value))
        segments.append((midpoint, death_value, -1.0, death_value))

    tolerance = 1e-12 * max(1.0, float(np.max(bars)))
    for index, (lo_i, hi_i, slope_i, intercept_i) in enumerate(segments):
        for lo_j, hi_j, slope_j, intercept_j in segments[index + 1 :]:
            if slope_i == slope_j:
                continue
            crossing = (intercept_j - intercept_i) / (slope_i - slope_j)
            lower = max(lo_i, lo_j)
            upper = min(hi_i, hi_j)
            if lower - tolerance <= crossing <= upper + tolerance:
                points.append(float(min(max(crossing, lower), upper)))

    ordered = np.sort(np.asarray(points, dtype=float))
    unique: list[float] = [float(ordered[0])]
    for value in ordered[1:]:
        if float(value) - unique[-1] > tolerance:
            unique.append(float(value))
    return np.asarray(unique, dtype=float)


def _integrate_abs_linear_power(value0: float, value1: float, width: float, p: float) -> float:
    """Integrate ``|linear(t)|**p`` over a segment of length ``width``.

    The segment interpolates between ``value0`` and ``value1``. The closed
    form is exact for every finite ``p >= 1`` and uses a logarithmically
    stable ratio when both endpoint magnitudes are close.
    """
    if width <= 0.0:
        return 0.0
    start = float(value0)
    end = float(value1)
    x = abs(start)
    y = abs(end)
    if x == 0.0 and y == 0.0:
        return 0.0
    if start * end < 0.0:
        return width * (x ** (p + 1.0) + y ** (p + 1.0)) / ((p + 1.0) * (x + y))
    if x > y:
        x, y = y, x
    if x == y:
        return width * x**p
    if x == 0.0:
        return width * y**p / (p + 1.0)
    log_ratio = math.log(x / y)
    ratio = math.expm1((p + 1.0) * log_ratio) / math.expm1(log_ratio)
    return width * (y**p) / (p + 1.0) * ratio
