"""Secondary-tier persistence image vectorization.

Explicit fixed-grid implementation: finite positive bars ``(birth, death)``
map to coordinates ``(birth, death - birth)`` with weighting ``linear``
(weight = lifetime) or ``constant`` (weight = 1), then contribute isotropic
Gaussians evaluated on a fixed grid configured by ``x_range`` and
``y_range``. Bars outside the configured ranges are not rescaled or clipped;
they contribute only through their Gaussian tails evaluated on that grid.
Empty and zero-persistence diagrams return finite zero arrays.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tda_engine.topology.diagrams import PersistenceDiagram

PERSISTENCE_IMAGE_TIER = "secondary"


def _validate_resolution(resolution: object) -> int:
    if (
        isinstance(resolution, bool)
        or not isinstance(resolution, (int, np.integer))
        or resolution < 2
    ):
        raise ValueError("resolution must be an integer >= 2")
    return int(resolution)


def _validate_sigma(sigma: object) -> float:
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float, np.integer, np.floating)):
        raise ValueError("sigma must be positive and finite")
    value = float(sigma)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("sigma must be positive and finite")
    return value


def _validate_range(values: object, *, name: str) -> tuple[float, float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a (low, high) pair")
    if len(values) != 2:
        raise ValueError(f"{name} must be a (low, high) pair")
    try:
        low = float(values[0])
        high = float(values[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numbers") from exc
    if not (np.isfinite(low) and np.isfinite(high)) or high <= low:
        raise ValueError(f"{name} must satisfy low < high with finite bounds")
    return low, high


def persistence_image(
    diagram: PersistenceDiagram,
    *,
    resolution: int = 16,
    sigma: float = 0.1,
    weighting: str = "linear",
    x_range: tuple[float, float] = (0.0, 1.0),
    y_range: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Return a fixed-grid persistence image of shape ``(resolution, resolution)``.

    The grid is fixed by ``x_range`` and ``y_range``. Bars whose coordinates
    fall outside those ranges are not rescaled or clipped; they contribute
    only through their Gaussian tails evaluated at the grid points.
    """
    if not isinstance(diagram, PersistenceDiagram):
        raise TypeError("diagram must be a PersistenceDiagram")
    size = _validate_resolution(resolution)
    sigma_value = _validate_sigma(sigma)
    if weighting not in {"linear", "constant"}:
        raise ValueError("weighting must be 'linear' or 'constant'")
    x_low, x_high = _validate_range(x_range, name="x_range")
    y_low, y_high = _validate_range(y_range, name="y_range")

    positive = diagram.positive_bars()
    if positive.is_empty:
        return np.zeros((size, size), dtype=float)

    births = positive.birth.astype(float)
    persistences = (positive.death - positive.birth).astype(float)
    weights = persistences if weighting == "linear" else np.ones_like(persistences)

    x_coordinates = np.linspace(x_low, x_high, size)
    y_coordinates = np.linspace(y_low, y_high, size)
    grid_x, grid_y = np.meshgrid(x_coordinates, y_coordinates, indexing="xy")
    image = np.zeros((size, size), dtype=float)
    denominator = 2.0 * sigma_value * sigma_value
    for birth, persistence, weight in zip(births, persistences, weights, strict=True):
        squared_distance = (grid_x - birth) ** 2 + (grid_y - persistence) ** 2
        image += float(weight) * np.exp(-squared_distance / denominator)
    return image
