"""Deterministic synthetic point clouds with known topology."""

from __future__ import annotations

import numpy as np


def _validate_count(n: int, *, minimum: int, name: str = "n") -> None:
    if not isinstance(n, (int, np.integer)) or n < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _center_2d(center: tuple[float, float] | np.ndarray) -> np.ndarray:
    point = np.asarray(center, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError("center must be a finite 2D point")
    return point


def circle(
    n: int = 64,
    radius: float = 1.0,
    center: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Return ``n`` equally spaced points on a circle."""
    _validate_count(n, minimum=3)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be positive and finite")
    angles = 2.0 * np.pi * np.arange(n) / n
    coordinates = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    return coordinates + _center_2d(center)


def regular_polygon(
    sides: int = 5,
    radius: float = 1.0,
    center: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Return the vertices of a regular polygon inscribed in a circle."""
    return circle(n=sides, radius=radius, center=center)


def unit_square() -> np.ndarray:
    """Return the four corners of the unit square in cyclic order."""
    return np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        dtype=float,
    )


def two_circles(
    n: int = 32,
    separation: float = 6.0,
    radius: float = 1.0,
) -> np.ndarray:
    """Return two disjoint circles centered at ``(-sep/2, 0)`` and ``(sep/2, 0)``."""
    _validate_count(n, minimum=3)
    if not np.isfinite(separation) or separation <= 2.0 * radius:
        raise ValueError("separation must exceed twice the circle radius")
    left = circle(n=n, radius=radius, center=(-separation / 2.0, 0.0))
    right = circle(n=n, radius=radius, center=(separation / 2.0, 0.0))
    return np.vstack([left, right])


def annulus(
    n: int = 64,
    inner_radius: float = 0.8,
    outer_radius: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Sample points uniformly by area inside a circular annulus."""
    _validate_count(n, minimum=2)
    if not (np.isfinite(inner_radius) and np.isfinite(outer_radius)):
        raise ValueError("radii must be finite")
    if inner_radius < 0.0 or outer_radius <= inner_radius:
        raise ValueError("require 0 <= inner_radius < outer_radius")
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n)
    radii = np.sqrt(
        rng.uniform(inner_radius**2, outer_radius**2, size=n)
    )
    return np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])


def figure_eight(n: int = 80) -> np.ndarray:
    """Return a lemniscate-style figure-eight point cloud."""
    _validate_count(n, minimum=4)
    t = 2.0 * np.pi * np.arange(n) / n
    return np.column_stack([np.sin(t), np.sin(t) * np.cos(t)])


def gaussian_clusters(
    centers: np.ndarray | list[list[float]],
    n_per_cluster: int = 20,
    std: float = 0.1,
    seed: int = 0,
) -> np.ndarray:
    """Sample isotropic Gaussian clouds around each requested center."""
    center_array = np.asarray(centers, dtype=float)
    if (
        center_array.ndim != 2
        or center_array.shape[0] < 1
        or center_array.shape[1] < 1
        or not np.all(np.isfinite(center_array))
    ):
        raise ValueError("centers must be a non-empty finite 2D array")
    _validate_count(n_per_cluster, minimum=1, name="n_per_cluster")
    if not np.isfinite(std) or std <= 0.0:
        raise ValueError("std must be positive and finite")

    rng = np.random.default_rng(seed)
    clusters = [
        rng.normal(loc=center, scale=std, size=(n_per_cluster, center_array.shape[1]))
        for center in center_array
    ]
    return np.vstack(clusters)


def torus(
    n_major: int = 12,
    n_minor: int = 12,
    major_radius: float = 2.0,
    minor_radius: float = 0.5,
) -> np.ndarray:
    """Return a regular grid on a torus embedded in ``R^3``."""
    _validate_count(n_major, minimum=3, name="n_major")
    _validate_count(n_minor, minimum=3, name="n_minor")
    if not (np.isfinite(major_radius) and np.isfinite(minor_radius)):
        raise ValueError("torus radii must be finite")
    if major_radius <= minor_radius or minor_radius <= 0.0:
        raise ValueError("require major_radius > minor_radius > 0")

    u = 2.0 * np.pi * np.arange(n_major) / n_major
    v = 2.0 * np.pi * np.arange(n_minor) / n_minor
    uu, vv = np.meshgrid(u, v, indexing="ij")
    radial = major_radius + minor_radius * np.cos(vv)
    return np.column_stack(
        [
            (radial * np.cos(uu)).ravel(),
            (radial * np.sin(uu)).ravel(),
            (minor_radius * np.sin(vv)).ravel(),
        ]
    )


def sphere(n: int = 64, radius: float = 1.0) -> np.ndarray:
    """Return a Fibonacci-lattice point set on a sphere in ``R^3``."""
    _validate_count(n, minimum=2)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be positive and finite")
    indices = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n)
    theta = np.pi * (1.0 + np.sqrt(5.0)) * indices
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return radius * np.column_stack([x, y, z])


def uniform_square(n: int = 100, seed: int = 0) -> np.ndarray:
    """Sample ``n`` points uniformly from the unit square."""
    _validate_count(n, minimum=1)
    rng = np.random.default_rng(seed)
    return rng.random((n, 2))


def degenerate_cloud(
    n: int = 16,
    dimension: int = 2,
    value: float = 0.0,
) -> np.ndarray:
    """Return ``n`` copies of one finite point (zero-diameter cloud)."""
    _validate_count(n, minimum=2)
    _validate_count(dimension, minimum=1, name="dimension")
    if not np.isfinite(value):
        raise ValueError("value must be finite")
    return np.full((n, dimension), value, dtype=float)


def noisy_circle(
    n: int = 64,
    noise: float = 0.02,
    seed: int = 0,
) -> np.ndarray:
    """Return a unit circle perturbed by isotropic Gaussian noise."""
    _validate_count(n, minimum=3)
    if not np.isfinite(noise) or noise < 0.0:
        raise ValueError("noise must be non-negative and finite")
    rng = np.random.default_rng(seed)
    return circle(n=n) + rng.normal(scale=noise, size=(n, 2))
