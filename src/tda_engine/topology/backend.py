"""Vietoris-Rips persistence backend wrapping ``ripser``."""

from __future__ import annotations

import warnings

import numpy as np
from ripser import ripser

from tda_engine.topology.diagrams import PersistenceDiagram


def _validate_points(points: np.ndarray | list[list[float]]) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.ndim != 2:
        raise ValueError("points must be a 2D array of shape (n, d)")
    if array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError("points must contain at least 2 points and 1 coordinate")
    if not np.all(np.isfinite(array)):
        raise ValueError("points must contain only finite coordinates")
    return array


def pairwise_diameter(points: np.ndarray | list[list[float]]) -> float:
    """Return the maximum Euclidean distance between pairs of points."""
    array = _validate_points(points)
    differences = array[:, None, :] - array[None, :, :]
    distances = np.linalg.norm(differences, axis=-1)
    return float(np.max(distances))


def _diagram_from_ripser(
    raw: np.ndarray,
    *,
    dimension: int,
    threshold: float,
) -> PersistenceDiagram:
    array = np.asarray(raw, dtype=float)
    if array.size == 0:
        return PersistenceDiagram.empty(threshold=threshold)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("ripser diagram must have shape (n, 2)")

    births = array[:, 0].astype(float)
    deaths = array[:, 1].astype(float)
    if dimension == 0:
        essential = np.isneginf(deaths) | np.isposinf(deaths)
        essential_count = int(np.sum(essential))
        finite_deaths = deaths[np.isfinite(deaths)]
        cap = float(np.max(finite_deaths)) if len(finite_deaths) else threshold
        deaths = np.where(essential, cap, deaths)
        truncated = False
    else:
        essential_count = 0
        truncated = bool(np.any(~np.isfinite(deaths)))

    return PersistenceDiagram(
        dim=np.full(len(births), dimension, dtype=int),
        birth=births,
        death=deaths,
        essential_h0_count=essential_count,
        truncated=truncated,
        threshold=threshold,
    )


def compute_persistence(
    points: np.ndarray | list[list[float]],
    *,
    maxdim: int = 1,
    thresh: float | None = None,
    metric: str = "euclidean",
) -> dict[int, PersistenceDiagram]:
    """Compute Vietoris-Rips persistence diagrams for homology dims ``0..maxdim``.

    The filtration threshold defaults to the point-cloud diameter, which is
    the full finite Euclidean Vietoris-Rips complex for H0/H1. Essential H0
    bars are capped at the largest finite H0 death (or the threshold when no
    finite bar exists) and counted in ``essential_h0_count``.
    """
    if not isinstance(maxdim, (int, np.integer)) or maxdim < 0:
        raise ValueError("maxdim must be a non-negative integer")
    array = _validate_points(points)
    threshold = pairwise_diameter(array) if thresh is None else float(thresh)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("thresh must be non-negative and finite")
    if not isinstance(metric, str) or not metric:
        raise ValueError("metric must be a non-empty string")

    with warnings.catch_warnings():
        # ripser emits this whenever n == d, even for an explicit point cloud.
        warnings.filterwarnings(
            "ignore",
            message="The input matrix is square, but the distance_matrix flag is off.",
            category=UserWarning,
        )
        result = ripser(array, maxdim=int(maxdim), thresh=threshold, metric=metric)
    raw_diagrams = result["dgms"]
    diagrams: dict[int, PersistenceDiagram] = {}
    for dimension in range(int(maxdim) + 1):
        raw = raw_diagrams[dimension] if dimension < len(raw_diagrams) else np.empty((0, 2))
        diagrams[dimension] = _diagram_from_ripser(
            raw,
            dimension=dimension,
            threshold=threshold,
        )
    return diagrams
