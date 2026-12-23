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

from tda_engine.topology._diagram_helpers import (
    _bar_array,
    _integrate_abs_linear_power,
    _require_diagram,
    _sorted_layers,
    _tent_breakpoints,
    _tent_values_at,
    _validate_grid,
    _validate_max_layers,
    _validate_p_value,
    _validate_top_k,
)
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
        for t0, t1 in zip(breakpoints[:-1], breakpoints[1:], strict=True):
            width = float(t1 - t0)
            if width <= 0.0:
                continue
            v0 = _sorted_layers(bars, float(t0), layers)
            v1 = _sorted_layers(bars, float(t1), layers)
            for start, end in zip(v0, v1, strict=True):
                total += _integrate_abs_linear_power(float(start), float(end), width, p)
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

    ``top_k`` restricts the norm to the first ``top_k`` layers. When all
    layers are requested, the pointwise sum of ordered layers equals the sum
    of the tents, so the ``p``-th power of the norm is computed analytically
    per tent in linear time. With ``top_k`` set, layers are ordered on exact
    tent breakpoints and integrated analytically from the ``|linear|^p``
    closed form (no numerical quadrature for finite ``p``).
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
    total = 0.0
    for lifetime in lifetimes:
        half_width = float(lifetime) / 2.0
        total += 2.0 * _integrate_abs_linear_power(0.0, half_width, half_width, p_value)
    return float(total ** (1.0 / p_value))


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
