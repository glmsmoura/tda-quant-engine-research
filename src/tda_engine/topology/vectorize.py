"""Persistence-diagram vectorizations, norms, and descriptors.

All descriptor formulas follow the frozen Phase 1 convention: only finite
bars with strictly positive lifetime are used; zero-persistence bars are
ignored and an empty diagram yields zero-valued descriptors. Landscape norms
are exact (piecewise-linear integration); landscape values are reported as
``lambda_1 >= lambda_2 >= ...`` per grid point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tda_engine.topology.diagrams import PersistenceDiagram


@dataclass(frozen=True)
class LandscapeNorms:
    """Exact L1, L2, and Linf norms of all persistence landscape layers."""

    l1: float
    l2: float
    linf: float


@dataclass(frozen=True)
class BettiSummary:
    """Trapezoidal integral, mean, and maximum of a Betti curve on a grid."""

    integral: float
    mean: float
    max: float


@dataclass(frozen=True)
class PersistenceDescriptors:
    """Summary and bounding-box geometry descriptors for positive bars."""

    count: int
    total_persistence: float
    max_persistence: float
    mean_persistence: float
    median_persistence: float
    min_birth: float
    max_birth: float
    mean_birth: float
    min_death: float
    max_death: float
    mean_death: float
    width: float
    height: float
    inv: float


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


def _integrate_landscape_norm(
    bars: np.ndarray,
    p: float,
    top_k: int | None = None,
) -> float:
    if len(bars) == 0:
        return 0.0
    layers = len(bars) if top_k is None else min(top_k, len(bars))
    if layers == 0:
        return 0.0
    breakpoints = _tent_breakpoints(bars)
    if len(breakpoints) < 2:
        return 0.0

    if np.isposinf(p):
        maximum = max(float(np.max(_tent_values_at(bars, float(t)))) for t in breakpoints)
        return maximum

    total = 0.0
    if p == 1.0:
        for t0, t1 in zip(breakpoints[:-1], breakpoints[1:], strict=True):
            width = float(t1 - t0)
            if width <= 0.0:
                continue
            v0 = _sorted_layers(bars, float(t0), layers)
            v1 = _sorted_layers(bars, float(t1), layers)
            total += width * 0.5 * float(np.sum(v0 + v1))
    elif p == 2.0:
        for t0, t1 in zip(breakpoints[:-1], breakpoints[1:], strict=True):
            width = float(t1 - t0)
            if width <= 0.0:
                continue
            v0 = _sorted_layers(bars, float(t0), layers)
            v1 = _sorted_layers(bars, float(t1), layers)
            total += width / 3.0 * float(np.sum(v0 * v0 + v0 * v1 + v1 * v1))
    else:
        nodes, weights = np.polynomial.legendre.leggauss(16)
        for t0, t1 in zip(breakpoints[:-1], breakpoints[1:], strict=True):
            width = float(t1 - t0)
            if width <= 0.0:
                continue
            midpoint = 0.5 * (t0 + t1)
            half_width = 0.5 * width
            for node, weight in zip(nodes, weights, strict=True):
                t = float(midpoint + half_width * node)
                values = _sorted_layers(bars, t, layers)
                total += float(half_width * weight) * float(np.sum(values**p))
    return float(total ** (1.0 / p))


def persistence_landscape(
    diagram: PersistenceDiagram,
    grid: np.ndarray | list[float],
    *,
    max_layers: int | None = None,
) -> np.ndarray:
    """Evaluate persistence landscape layers on ``grid``.

    Returns an array of shape ``(max_layers, len(grid))``; when
    ``max_layers`` is ``None`` it equals the number of positive bars. Missing
    layers above the number of bars are zero rows.
    """
    _require_diagram(diagram)
    grid_array = _validate_grid(grid, minimum_points=1, strictly_increasing=False)
    bars = _bar_array(diagram)
    layers = len(bars) if max_layers is None else _validate_max_layers(max_layers)
    result = np.zeros((layers, len(grid_array)), dtype=float)
    if layers == 0 or len(bars) == 0:
        return result

    tents = np.maximum(
        0.0,
        np.minimum(
            grid_array[None, :] - bars[:, 0, None],
            bars[:, 1, None] - grid_array[None, :],
        ),
    )
    ordered = np.sort(tents, axis=0)[::-1, :]
    rows = min(layers, len(bars))
    result[:rows, :] = ordered[:rows, :]
    return result


def landscape_norm(
    diagram: PersistenceDiagram,
    p: float = 2.0,
    *,
    top_k: int | None = None,
) -> float:
    """Compute the exact ``Lp`` norm of persistence landscape layers.

    ``top_k`` restricts the norm to the first ``top_k`` layers. Closed-form
    single-tent integration is used when all layers are requested and
    ``p`` is 1, 2, or infinity; otherwise exact piecewise-linear integration
    is used.
    """
    _require_diagram(diagram)
    p_value = _validate_p_value(p)
    top_k_value = None if top_k is None else _validate_top_k(top_k)
    bars = _bar_array(diagram)
    if len(bars) == 0:
        return 0.0
    if top_k_value is not None:
        return _integrate_landscape_norm(bars, p_value, top_k=top_k_value)

    lifetimes = bars[:, 1] - bars[:, 0]
    if np.isposinf(p_value):
        return float(np.max(lifetimes) / 2.0)
    if p_value == 1.0:
        return float(np.sum(lifetimes**2) / 4.0)
    if p_value == 2.0:
        return float(np.sqrt(np.sum(lifetimes**3) / 12.0))
    return _integrate_landscape_norm(bars, p_value)


def landscape_norms(
    diagram: PersistenceDiagram,
    *,
    top_k: int | None = None,
) -> LandscapeNorms:
    """Return exact L1, L2, and Linf landscape norms together."""
    _require_diagram(diagram)
    top_k_value = None if top_k is None else _validate_top_k(top_k)
    return LandscapeNorms(
        l1=landscape_norm(diagram, p=1.0, top_k=top_k_value),
        l2=landscape_norm(diagram, p=2.0, top_k=top_k_value),
        linf=landscape_norm(diagram, p=np.inf, top_k=top_k_value),
    )


def persistence_entropy(diagram: PersistenceDiagram) -> float:
    """Return Shannon entropy of normalized finite positive lifetimes."""
    bars = _bar_array(diagram)
    if len(bars) <= 1:
        return 0.0
    lifetimes = bars[:, 1] - bars[:, 0]
    probabilities = lifetimes / float(np.sum(lifetimes))
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    return max(0.0, entropy)


def betti_curve(
    diagram: PersistenceDiagram,
    grid: np.ndarray | list[float],
) -> np.ndarray:
    """Evaluate ``beta(t) = #{i: birth_i <= t < death_i}`` on a frozen grid."""
    bars = _bar_array(diagram)
    grid_array = _validate_grid(grid, minimum_points=2, strictly_increasing=True)
    if len(bars) == 0:
        return np.zeros(len(grid_array), dtype=float)
    active = (grid_array[None, :] >= bars[:, 0, None]) & (grid_array[None, :] < bars[:, 1, None])
    return active.sum(axis=0).astype(float)


def betti_summary(
    diagram: PersistenceDiagram,
    grid: np.ndarray | list[float],
) -> BettiSummary:
    """Summarize a Betti curve by trapezoidal integral, mean, and maximum."""
    curve = betti_curve(diagram, grid)
    grid_array = _validate_grid(grid, minimum_points=2, strictly_increasing=True)
    integral = float(np.sum((curve[:-1] + curve[1:]) * np.diff(grid_array) / 2.0))
    return BettiSummary(
        integral=integral,
        mean=float(np.mean(curve)),
        max=float(np.max(curve)),
    )


def diagram_descriptors(diagram: PersistenceDiagram) -> PersistenceDescriptors:
    """Return persistence, birth/death, and bounding-box geometry descriptors.

    ``width`` is the birth range ``max(birth) - min(birth)``, ``height`` is
    the maximum persistence, and ``inv = height * width``.
    """
    bars = _bar_array(diagram)
    if len(bars) == 0:
        return PersistenceDescriptors(
            count=0,
            total_persistence=0.0,
            max_persistence=0.0,
            mean_persistence=0.0,
            median_persistence=0.0,
            min_birth=0.0,
            max_birth=0.0,
            mean_birth=0.0,
            min_death=0.0,
            max_death=0.0,
            mean_death=0.0,
            width=0.0,
            height=0.0,
            inv=0.0,
        )
    births = bars[:, 0]
    deaths = bars[:, 1]
    lifetimes = deaths - births
    width = float(np.max(births) - np.min(births))
    height = float(np.max(lifetimes))
    return PersistenceDescriptors(
        count=int(len(bars)),
        total_persistence=float(np.sum(lifetimes)),
        max_persistence=height,
        mean_persistence=float(np.mean(lifetimes)),
        median_persistence=float(np.median(lifetimes)),
        min_birth=float(np.min(births)),
        max_birth=float(np.max(births)),
        mean_birth=float(np.mean(births)),
        min_death=float(np.min(deaths)),
        max_death=float(np.max(deaths)),
        mean_death=float(np.mean(deaths)),
        width=width,
        height=height,
        inv=height * width,
    )
