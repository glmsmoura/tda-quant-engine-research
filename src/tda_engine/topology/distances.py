"""Distances between persistence diagrams and diagram-derived curves.

Distances compare single-dimension diagrams after dropping finite
zero-persistence bars. Wasserstein, landscape, and Betti distances are exact
metrics (for finite ``p >= 1``); entropy difference is a pseudometric on the
scalar persistence entropy.
"""

from __future__ import annotations

import numpy as np
from persim import bottleneck
from scipy.optimize import linear_sum_assignment

from tda_engine.topology._diagram_helpers import (
    _bar_array,
    _integrate_abs_linear_power,
    _sorted_layers,
    _tent_breakpoints,
    _validate_p_value,
)
from tda_engine.topology.diagrams import PersistenceDiagram
from tda_engine.topology.vectorize import persistence_entropy


def _comparable_bars(
    diagram_a: object,
    diagram_b: object,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(diagram_a, PersistenceDiagram):
        raise TypeError("diagram_a must be a PersistenceDiagram")
    if not isinstance(diagram_b, PersistenceDiagram):
        raise TypeError("diagram_b must be a PersistenceDiagram")

    dims_a = set(int(value) for value in np.unique(diagram_a.dim))
    dims_b = set(int(value) for value in np.unique(diagram_b.dim))
    if len(dims_a) > 1 or len(dims_b) > 1:
        raise ValueError("each diagram must contain a single homology dimension")
    if dims_a and dims_b and dims_a != dims_b:
        raise ValueError("diagrams must have the same homology dimension")
    return _bar_array(diagram_a), _bar_array(diagram_b)


def _point_to_point_cost(bars_a: np.ndarray, bars_b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(
        bars_a[:, None, :] - bars_b[None, :, :],
        axis=2,
    )


def wasserstein_distance(
    diagram_a: PersistenceDiagram,
    diagram_b: PersistenceDiagram,
    *,
    p: float = 2.0,
) -> float:
    """Compute p-Wasserstein distance with Euclidean ground metric and diagonal.

    The distance to the diagonal is ``lifetime / sqrt(2)``; matching minimizes
    the sum of ``ground_distance ** p`` and the result is raised to ``1 / p``.
    """
    p_value = _validate_p_value(p)
    if np.isposinf(p_value):
        raise ValueError("p must be finite; use bottleneck_distance for p = inf")
    bars_a, bars_b = _comparable_bars(diagram_a, diagram_b)
    count_a = len(bars_a)
    count_b = len(bars_b)
    if count_a == 0 and count_b == 0:
        return 0.0

    cost = np.full((count_a + count_b, count_a + count_b), np.inf, dtype=float)
    if count_a and count_b:
        cost[:count_a, :count_b] = _point_to_point_cost(bars_a, bars_b) ** p_value
    if count_a:
        diagonal_a = (bars_a[:, 1] - bars_a[:, 0]) / np.sqrt(2.0)
        cost[np.arange(count_a), count_b + np.arange(count_a)] = diagonal_a**p_value
    if count_b:
        diagonal_b = (bars_b[:, 1] - bars_b[:, 0]) / np.sqrt(2.0)
        cost[count_a + np.arange(count_b), np.arange(count_b)] = diagonal_b**p_value
    cost[count_a:, count_b:] = 0.0

    rows, columns = linear_sum_assignment(cost)
    total = float(np.sum(cost[rows, columns]))
    return float(total ** (1.0 / p_value))


def bottleneck_distance(
    diagram_a: PersistenceDiagram,
    diagram_b: PersistenceDiagram,
) -> float:
    """Compute bottleneck (L-infinity matching) distance via ``persim``."""
    bars_a, bars_b = _comparable_bars(diagram_a, diagram_b)
    if len(bars_a) == 0 and len(bars_b) == 0:
        return 0.0
    return float(bottleneck(bars_a, bars_b))


def _integrate_landscape_difference(
    bars_a: np.ndarray,
    bars_b: np.ndarray,
    p: float,
) -> float:
    if len(bars_a) == 0 and len(bars_b) == 0:
        return 0.0
    layers = max(len(bars_a), len(bars_b))
    combined = (
        np.vstack([bars_a, bars_b])
        if len(bars_a) and len(bars_b)
        else (bars_a if len(bars_a) else bars_b)
    )
    breakpoints = _tent_breakpoints(combined)
    if len(breakpoints) < 2:
        return 0.0

    def layer_difference(t: float) -> np.ndarray:
        return _sorted_layers(bars_a, t, layers) - _sorted_layers(bars_b, t, layers)

    if np.isposinf(p):
        return max(float(np.max(np.abs(layer_difference(float(t))))) for t in breakpoints)

    total = 0.0
    if p == 1.0:
        for t0, t1 in zip(breakpoints[:-1], breakpoints[1:], strict=True):
            width = float(t1 - t0)
            if width <= 0.0:
                continue
            d0 = layer_difference(float(t0))
            d1 = layer_difference(float(t1))
            same_sign = d0 * d1 >= 0.0
            area = np.zeros_like(d0)
            area[same_sign] = 0.5 * width * (np.abs(d0[same_sign]) + np.abs(d1[same_sign]))
            crossing = ~same_sign
            if np.any(crossing):
                absolute_sum = np.abs(d0[crossing]) + np.abs(d1[crossing])
                area[crossing] = (
                    0.5 * width * (d0[crossing] ** 2 + d1[crossing] ** 2) / absolute_sum
                )
            total += float(np.sum(area))
    elif p == 2.0:
        for t0, t1 in zip(breakpoints[:-1], breakpoints[1:], strict=True):
            width = float(t1 - t0)
            if width <= 0.0:
                continue
            d0 = layer_difference(float(t0))
            d1 = layer_difference(float(t1))
            total += width / 3.0 * float(np.sum(d0 * d0 + d0 * d1 + d1 * d1))
    else:
        for t0, t1 in zip(breakpoints[:-1], breakpoints[1:], strict=True):
            width = float(t1 - t0)
            if width <= 0.0:
                continue
            d0 = layer_difference(float(t0))
            d1 = layer_difference(float(t1))
            for start, end in zip(d0, d1, strict=True):
                total += _integrate_abs_linear_power(float(start), float(end), width, p)
    return float(total ** (1.0 / p))


def landscape_distance(
    diagram_a: PersistenceDiagram,
    diagram_b: PersistenceDiagram,
    *,
    p: float = 2.0,
) -> float:
    """Return the exact ``Lp`` distance between persistence landscapes."""
    p_value = _validate_p_value(p)
    bars_a, bars_b = _comparable_bars(diagram_a, diagram_b)
    return _integrate_landscape_difference(bars_a, bars_b, p_value)


def betti_distance(
    diagram_a: PersistenceDiagram,
    diagram_b: PersistenceDiagram,
    *,
    p: float = 1.0,
) -> float:
    """Return the exact ``Lp`` distance between Betti curves."""
    p_value = _validate_p_value(p)
    bars_a, bars_b = _comparable_bars(diagram_a, diagram_b)
    if len(bars_a) == 0 and len(bars_b) == 0:
        return 0.0

    points = np.unique(
        np.concatenate(
            [
                bars_a[:, 0] if len(bars_a) else np.empty(0),
                bars_a[:, 1] if len(bars_a) else np.empty(0),
                bars_b[:, 0] if len(bars_b) else np.empty(0),
                bars_b[:, 1] if len(bars_b) else np.empty(0),
            ]
        )
    )
    if len(points) < 2:
        return 0.0

    def active_count(bars: np.ndarray, t: float) -> int:
        if len(bars) == 0:
            return 0
        return int(np.sum((bars[:, 0] <= t) & (t < bars[:, 1])))

    total = 0.0
    maximum = 0.0
    for t0, t1 in zip(points[:-1], points[1:], strict=True):
        width = float(t1 - t0)
        if width <= 0.0:
            continue
        midpoint = 0.5 * float(t0 + t1)
        difference = abs(active_count(bars_a, midpoint) - active_count(bars_b, midpoint))
        if np.isposinf(p_value):
            maximum = max(maximum, float(difference))
        else:
            total += width * float(difference) ** p_value
    if np.isposinf(p_value):
        return maximum
    return float(total ** (1.0 / p_value))


def entropy_distance(
    diagram_a: PersistenceDiagram,
    diagram_b: PersistenceDiagram,
) -> float:
    """Return the absolute difference of persistence entropies."""
    _comparable_bars(diagram_a, diagram_b)
    return abs(persistence_entropy(diagram_a) - persistence_entropy(diagram_b))


def homological_derivative(
    previous: PersistenceDiagram | None,
    current: PersistenceDiagram,
    *,
    p: float = 2.0,
) -> float:
    """Consecutive-window homological derivative using ``p``-Wasserstein.

    ``previous = None`` represents the first window and returns NaN. The
    finite Wasserstein exponent is validated before that early return.
    """
    if not isinstance(current, PersistenceDiagram):
        raise TypeError("current must be a PersistenceDiagram")
    if previous is not None and not isinstance(previous, PersistenceDiagram):
        raise TypeError("previous must be a PersistenceDiagram or None")
    p_value = _validate_p_value(p)
    if np.isposinf(p_value):
        raise ValueError("p must be finite; use bottleneck_distance for p = inf")
    if previous is None:
        return float("nan")
    return wasserstein_distance(previous, current, p=p_value)
