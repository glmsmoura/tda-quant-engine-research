"""Feature: Synthetic manifold point cloud generators.

Oracle tests for synthetic manifolds.
"""

from __future__ import annotations

import numpy as np
import pytest

from tda_engine.synthetic.manifolds import (
    annulus,
    circle,
    degenerate_cloud,
    figure_eight,
    gaussian_clusters,
    noisy_circle,
    regular_polygon,
    sphere,
    torus,
    two_circles,
    uniform_square,
    unit_square,
)


def test_unit_square_has_exact_corner_coordinates() -> None:
    """Given unit_square().
    When the point cloud is generated.
    Then it has shape (4, 2) matching the four unit square corners exactly.
    """
    points = unit_square()

    expected = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert points.shape == (4, 2)
    np.testing.assert_allclose(points, expected)


def test_circle_is_unit_radius_and_equally_spaced() -> None:
    """Given circle with n=8, radius=2.5, and center=(1.0, -1.0).
    When the point cloud is generated.
    Then every point lies at radius 2.5 from the center and consecutive angular steps equal
    2*pi/8.
    """
    points = circle(n=8, radius=2.5, center=(1.0, -1.0))

    radii = np.linalg.norm(points - np.array([1.0, -1.0]), axis=1)
    np.testing.assert_allclose(radii, 2.5, atol=1e-12)
    steps = np.diff(np.arctan2(points[:, 1] + 1.0, points[:, 0] - 1.0))
    expected_step = 2.0 * np.pi / 8
    assert np.allclose(np.mod(steps, 2.0 * np.pi), expected_step)


def test_regular_polygon_vertices_lie_on_circle() -> None:
    """Given regular_polygon with sides=5 and radius=3.0.
    When the point cloud is generated.
    Then it has shape (5, 2) and all vertices have norm 3.0.
    """
    points = regular_polygon(sides=5, radius=3.0)

    assert points.shape == (5, 2)
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 3.0, atol=1e-12)


def test_two_circles_are_separated_by_requested_distance() -> None:
    """Given two_circles with n=10 and separation=6.0.
    When the point cloud is generated.
    Then it has shape (20, 2) with left points at negative x around center (-3, 0) and right
    points at positive x around center (3, 0), each on unit circles.
    """
    points = two_circles(n=10, separation=6.0)

    assert points.shape == (20, 2)
    left = points[:10]
    right = points[10:]
    assert np.all(left[:, 0] < 0.0)
    assert np.all(right[:, 0] > 0.0)
    left_centers = np.linalg.norm(left - np.array([-3.0, 0.0]), axis=1)
    right_centers = np.linalg.norm(right - np.array([3.0, 0.0]), axis=1)
    np.testing.assert_allclose(left_centers, 1.0, atol=1e-12)
    np.testing.assert_allclose(right_centers, 1.0, atol=1e-12)


def test_figure_eight_has_two_lobes_and_finite_points() -> None:
    """Given figure_eight with n=80.
    When the point cloud is generated.
    Then it has shape (80, 2), all points are finite and within the unit bounds, and the
    cloud spans both sides in x and y.
    """
    points = figure_eight(n=80)

    assert points.shape == (80, 2)
    assert np.all(np.isfinite(points))
    assert np.max(np.abs(points)) <= 1.0 + 1e-12
    # Lemniscate-style figure-eight crosses the origin and reaches both sides.
    assert points[:, 0].min() < -0.9
    assert points[:, 0].max() > 0.9
    assert points[:, 1].min() < -0.4
    assert points[:, 1].max() > 0.4


def test_gaussian_clusters_are_reproducible_and_centered() -> None:
    """Given centers (0, 0) and (10, 5) with 200 points per cluster and std 0.1 using seeds 7,
    7, and 8.
    When the clusters are generated.
    Then the output has shape (400, 2), matching seeds reproduce exactly, different seeds
    differ, and each cluster mean lies within 0.05 of its center.
    """
    centers = np.array([[0.0, 0.0], [10.0, 5.0]])
    first = gaussian_clusters(centers, n_per_cluster=200, std=0.1, seed=7)
    second = gaussian_clusters(centers, n_per_cluster=200, std=0.1, seed=7)
    other = gaussian_clusters(centers, n_per_cluster=200, std=0.1, seed=8)

    assert first.shape == (400, 2)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    assert np.linalg.norm(first[:200].mean(axis=0) - centers[0]) < 0.05
    assert np.linalg.norm(first[200:].mean(axis=0) - centers[1]) < 0.05


def test_annulus_radii_stay_inside_requested_band() -> None:
    """Given annulus with n=100, inner_radius=0.8, outer_radius=1.0, and seed=0.
    When the point cloud is generated twice with the same seed.
    Then shape is (100, 2), all radii lie within [0.8, 1.0], and repeated generation is
    identical.
    """
    points = annulus(n=100, inner_radius=0.8, outer_radius=1.0, seed=0)

    radii = np.linalg.norm(points, axis=1)
    assert points.shape == (100, 2)
    assert np.all(radii >= 0.8 - 1e-12)
    assert np.all(radii <= 1.0 + 1e-12)
    repeated = annulus(n=100, inner_radius=0.8, outer_radius=1.0, seed=0)
    np.testing.assert_array_equal(points, repeated)


def test_torus_satisfies_standard_parameterization() -> None:
    """Given torus with n_major=8, n_minor=6, major_radius=2.0, and minor_radius=0.5.
    When the point cloud is generated.
    Then it has shape (48, 3), radial distance lies within 1.5 to 2.5, and every point is at
    distance 0.5 from the generating circle.
    """
    points = torus(n_major=8, n_minor=6, major_radius=2.0, minor_radius=0.5)

    assert points.shape == (48, 3)
    radial = np.hypot(points[:, 0], points[:, 1])
    assert np.all(radial >= 2.0 - 0.5 - 1e-12)
    assert np.all(radial <= 2.0 + 0.5 + 1e-12)
    # Tube condition around the generating circle.
    distance_to_core = np.sqrt((radial - 2.0) ** 2 + points[:, 2] ** 2)
    np.testing.assert_allclose(distance_to_core, 0.5, atol=1e-12)


def test_sphere_points_have_requested_radius() -> None:
    """Given sphere with n=64 and radius=3.0.
    When the point cloud is generated.
    Then it has shape (64, 3) and every point has Euclidean norm 3.0.
    """
    points = sphere(n=64, radius=3.0)

    assert points.shape == (64, 3)
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 3.0, atol=1e-12)


def test_uniform_square_is_bounded_and_seeded() -> None:
    """Given uniform_square with n=300 and seeds 3, 3, and 4.
    When the point clouds are generated.
    Then shape is (300, 2), all coordinates lie in [0, 1], seed 3 is reproducible, and seed
    4 differs.
    """
    points = uniform_square(n=300, seed=3)

    assert points.shape == (300, 2)
    assert np.all(points >= 0.0)
    assert np.all(points <= 1.0)
    np.testing.assert_array_equal(points, uniform_square(n=300, seed=3))
    assert not np.array_equal(points, uniform_square(n=300, seed=4))


def test_noisy_circle_is_close_to_unit_circle() -> None:
    """Given noisy_circle with n=64, noise=0.02, and seed=0.
    When the point cloud is generated twice with the same seed.
    Then mean radius is approximately 1.0 within 0.01, maximum radial deviation is below
    0.1, and outputs are identical.
    """
    points = noisy_circle(n=64, noise=0.02, seed=0)

    radii = np.linalg.norm(points, axis=1)
    assert radii.mean() == pytest.approx(1.0, abs=0.01)
    assert np.max(np.abs(radii - 1.0)) < 0.1
    np.testing.assert_array_equal(points, noisy_circle(n=64, noise=0.02, seed=0))


def test_degenerate_cloud_repeats_one_finite_point() -> None:
    """Given degenerate_cloud with n=6, dimension=3, and value=1.5.
    When the point cloud is generated.
    Then it has shape (6, 3) with every coordinate equal to 1.5.
    """
    points = degenerate_cloud(n=6, dimension=3, value=1.5)

    assert points.shape == (6, 3)
    np.testing.assert_allclose(points, np.full((6, 3), 1.5))


def test_generator_input_validation() -> None:
    """Given invalid generator inputs such as too few points, sides, or an annulus with inner
    radius exceeding outer radius.
    When the generator is called.
    Then ValueError is raised for each invalid argument.
    """
    with pytest.raises(ValueError):
        circle(n=2)
    with pytest.raises(ValueError):
        regular_polygon(sides=2)
    with pytest.raises(ValueError):
        annulus(n=10, inner_radius=1.0, outer_radius=0.5)
    with pytest.raises(ValueError):
        sphere(n=1)
    with pytest.raises(ValueError):
        uniform_square(n=0)
    with pytest.raises(ValueError):
        noisy_circle(n=4, noise=-0.1)
