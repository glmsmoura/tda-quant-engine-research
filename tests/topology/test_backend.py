"""Feature: Vietoris-Rips persistence backend oracle behavior.

Oracle tests for the Vietoris-Rips persistence backend.
"""

from __future__ import annotations

import numpy as np
import pytest

from tda_engine.synthetic.manifolds import (
    circle,
    gaussian_clusters,
    regular_polygon,
    two_circles,
    unit_square,
)
from tda_engine.topology.backend import compute_persistence, pairwise_diameter


def _persistent_bars(diagram, min_lifetime: float = 1e-8):
    lifetimes = diagram.death - diagram.birth
    mask = (lifetimes > min_lifetime) & np.isfinite(diagram.death)
    return np.column_stack([diagram.birth[mask], diagram.death[mask]])


def test_square_h1_closed_form_oracle() -> None:
    """Given a unit square point cloud.
    When persistence is computed up to H1 with default thresholds.
    Then H1 has one bar born at 1.0 and dying at sqrt(2) with no essential H0 and no
    truncation.
    """
    diagrams = compute_persistence(unit_square(), maxdim=1)

    assert set(diagrams) == {0, 1}
    h1 = diagrams[1]
    assert h1.n_features == 1
    assert h1.dim.tolist() == [1]
    assert h1.birth[0] == pytest.approx(1.0)
    assert h1.death[0] == pytest.approx(np.sqrt(2.0))
    assert h1.essential_h0_count == 0
    assert h1.truncated is False
    assert h1.threshold == pytest.approx(np.sqrt(2.0))


def test_square_h0_essential_bar_is_capped() -> None:
    """Given a unit square point cloud.
    When persistence is computed up to H1.
    Then H0 reports one essential bar as capped finite death with four features dying at
    1.0.
    """
    diagrams = compute_persistence(unit_square(), maxdim=1)

    h0 = diagrams[0]
    assert h0.essential_h0_count == 1
    assert np.all(np.isfinite(h0.death))
    assert h0.death.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert h0.n_features == 4


def test_two_points_h0_bar_equals_distance() -> None:
    """Given two points at Euclidean distance 5.
    When persistence is computed up to H1.
    Then both H0 deaths equal 5.0 with one essential component and H1 is empty.
    """
    points = np.array([[0.0, 0.0], [3.0, 4.0]])

    diagrams = compute_persistence(points, maxdim=1)

    h0 = diagrams[0]
    assert h0.death.tolist() == pytest.approx([5.0, 5.0])
    assert h0.essential_h0_count == 1
    assert diagrams[1].is_empty


def test_equilateral_triangle_has_no_positive_h1_bar() -> None:
    """Given an equilateral triangle with side length 2.
    When persistence is computed up to H1.
    Then H1 contains no positive-lifetime bars.
    """
    side = 2.0
    triangle = np.array([[0.0, 0.0], [side, 0.0], [side / 2.0, side * np.sqrt(3.0) / 2.0]])

    diagrams = compute_persistence(triangle, maxdim=1)

    bars = _persistent_bars(diagrams[1])
    assert bars.shape[0] == 0


def test_pentagon_has_one_persistent_h1_loop() -> None:
    """Given a regular pentagon point cloud.
    When persistence is computed up to H1.
    Then H1 has exactly one positive bar with lifetime greater than 0.2.
    """
    diagrams = compute_persistence(regular_polygon(sides=5), maxdim=1)

    bars = _persistent_bars(diagrams[1])
    assert bars.shape == (1, 2)
    assert bars[0, 1] - bars[0, 0] > 0.2


def test_dense_circle_has_one_persistent_h1_loop() -> None:
    """Given a dense circle of 80 points.
    When persistence is computed up to H1.
    Then H1 has one finite bar with lifetime greater than 0.5 and H0 has one essential
    component.
    """
    diagrams = compute_persistence(circle(n=80), maxdim=1)

    bars = _persistent_bars(diagrams[1])
    assert bars.shape[0] == 1
    assert bars[0, 1] - bars[0, 0] > 0.5
    assert diagrams[0].essential_h0_count == 1


def test_two_separated_circles_have_two_persistent_h1_loops() -> None:
    """Given two separated circles with 32 points each and separation 8.0.
    When persistence is computed up to H1.
    Then H1 has two finite bars each with lifetime greater than 0.5.
    """
    diagrams = compute_persistence(two_circles(n=32, separation=8.0), maxdim=1)

    bars = _persistent_bars(diagrams[1])
    assert bars.shape[0] == 2
    assert np.all(bars[:, 1] - bars[:, 0] > 0.5)


def test_two_clusters_merge_at_cluster_separation_and_no_h1() -> None:
    """Given two Gaussian clusters centered 5.0 apart with small noise.
    When persistence is computed up to H1.
    Then the longest finite H0 lifetime is approximately 5.0 and H1 has no bar above 0.2.
    """
    centers = np.array([[0.0, 0.0], [5.0, 0.0]])
    points = gaussian_clusters(centers, n_per_cluster=20, std=0.05, seed=0)

    diagrams = compute_persistence(points, maxdim=1)

    finite_bars = diagrams[0].finite()
    longest_h0 = np.max(finite_bars.lifetimes())
    assert longest_h0 == pytest.approx(5.0, abs=0.35)
    assert _persistent_bars(diagrams[1], min_lifetime=0.2).shape[0] == 0


def test_translation_and_rotation_invariance() -> None:
    """Given a unit square rotated and translated in the plane.
    When persistence is computed for both clouds up to H1.
    Then H0 and H1 birth and death arrays match within 1e-6.
    """
    square = unit_square()
    theta = 0.37
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    transformed = square @ rotation.T + np.array([10.0, -4.0])

    original_diagrams = compute_persistence(square, maxdim=1)
    transformed_diagrams = compute_persistence(transformed, maxdim=1)

    for dim in (0, 1):
        np.testing.assert_allclose(
            original_diagrams[dim].birth, transformed_diagrams[dim].birth, atol=1e-6
        )
        np.testing.assert_allclose(
            original_diagrams[dim].death, transformed_diagrams[dim].death, atol=1e-6
        )


def test_scaling_multiplies_diagram_coordinates() -> None:
    """Given a unit square scaled by a factor of 3.5.
    When persistence is computed for both clouds up to H1.
    Then birth and death coordinates scale by 3.5 within 1e-6.
    """
    square = unit_square()
    scale = 3.5

    original = compute_persistence(square, maxdim=1)
    scaled = compute_persistence(square * scale, maxdim=1)

    for dim in (0, 1):
        np.testing.assert_allclose(original[dim].birth * scale, scaled[dim].birth, atol=1e-6)
        np.testing.assert_allclose(original[dim].death * scale, scaled[dim].death, atol=1e-6)


def test_output_is_deterministic() -> None:
    """Given a circle of 64 points.
    When persistence is computed twice up to H1.
    Then both runs produce identical dim, birth, and death arrays.
    """
    points = circle(n=64)

    first = compute_persistence(points, maxdim=1)
    second = compute_persistence(points, maxdim=1)

    for dim in (0, 1):
        np.testing.assert_array_equal(first[dim].dim, second[dim].dim)
        np.testing.assert_array_equal(first[dim].birth, second[dim].birth)
        np.testing.assert_array_equal(first[dim].death, second[dim].death)


def test_pairwise_diameter_known_values() -> None:
    """Given a unit square and the points (0,0) and (3,4).
    When pairwise_diameter is called on each cloud.
    Then it returns sqrt(2) and 5.0 respectively.
    """
    assert pairwise_diameter(unit_square()) == pytest.approx(np.sqrt(2.0))
    assert pairwise_diameter(np.array([[0.0, 0.0], [3.0, 4.0]])) == pytest.approx(5.0)


def test_identical_points_have_zero_diameter_and_no_h1() -> None:
    """Given four identical zero points.
    When diameter and persistence up to H1 are computed.
    Then diameter is 0, H0 bars have finite zero deaths with an essential component, and H1
    is empty.
    """
    points = np.zeros((4, 2))

    assert pairwise_diameter(points) == 0.0
    diagrams = compute_persistence(points, maxdim=1)

    h0 = diagrams[0]
    assert h0.n_features >= 1
    assert h0.essential_h0_count >= 1
    assert np.all(np.isfinite(h0.death))
    assert np.all(h0.death == 0.0)
    assert diagrams[1].is_empty


def test_invalid_point_clouds_raise() -> None:
    """Given malformed point clouds or invalid parameters such as NaN, inf, or negative maxdim.
    When compute_persistence or pairwise_diameter is called.
    Then ValueError is raised for each invalid input.
    """
    with pytest.raises(ValueError):
        compute_persistence(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        compute_persistence(np.array([[0.0, 0.0]]))
    with pytest.raises(ValueError):
        compute_persistence(np.array([[0.0, np.nan], [1.0, 1.0]]))
    with pytest.raises(ValueError):
        compute_persistence(np.array([[0.0, 0.0], [1.0, np.inf]]))
    with pytest.raises(ValueError):
        compute_persistence(unit_square(), maxdim=-1)
    with pytest.raises(ValueError):
        pairwise_diameter(np.empty((1, 2)))


def test_truncated_h1_caps_death_at_threshold_and_flags() -> None:
    """Given a circle of 80 points with persistence threshold 0.5.
    When persistence is computed up to H1.
    Then H1 is marked truncated at threshold 0.5 with all finite deaths capped at 0.5 while
    H0 is not truncated.
    """
    diagrams = compute_persistence(circle(n=80), maxdim=1, thresh=0.5)

    h1 = diagrams[1]
    assert h1.truncated is True
    assert h1.threshold == 0.5
    assert np.all(np.isfinite(h1.death))
    assert h1.death.tolist() == pytest.approx([0.5] * h1.n_features)
    assert np.all(np.isfinite(h1.lifetimes()))
    assert diagrams[0].truncated is False


def test_default_oracles_are_not_truncated() -> None:
    """Given unit square, circle, pentagon, and two-circle point clouds.
    When persistence is computed up to H1 with default thresholds.
    Then neither H0 nor H1 diagrams are flagged as truncated.
    """
    for points in (
        unit_square(),
        circle(n=24),
        regular_polygon(sides=5),
        two_circles(n=24, separation=8.0),
    ):
        diagrams = compute_persistence(points, maxdim=1)
        for dimension in (0, 1):
            assert diagrams[dimension].truncated is False


def test_sphere_and_torus_h2_oracles() -> None:
    """Given a sampled sphere and torus.
    When persistence is computed up to H2.
    Then the sphere has one persistent H2 bar and no significant H1, while the torus has at
    least two H1 and one H2 positive bars.
    """
    from tda_engine.synthetic.manifolds import sphere, torus

    sphere_diagrams = compute_persistence(sphere(n=64), maxdim=2)
    sphere_h2 = sphere_diagrams[2].positive_bars()
    assert sphere_h2.n_features == 1
    assert sphere_h2.lifetimes()[0] > 0.5
    assert sphere_diagrams[1].positive_bars(min_lifetime=0.2).n_features == 0

    torus_diagrams = compute_persistence(torus(n_major=12, n_minor=12), maxdim=2)
    assert torus_diagrams[1].positive_bars(min_lifetime=0.2).n_features >= 2
    assert torus_diagrams[2].positive_bars(min_lifetime=0.05).n_features >= 1


def test_metric_non_default_manhattan_square() -> None:
    """Given a unit square with the Manhattan metric.
    When persistence is computed up to H1.
    Then H1 has one bar born at 1.0 and dying at 2.0 with H0 threshold 2.0 and no
    truncation.
    """
    diagrams = compute_persistence(unit_square(), maxdim=1, metric="manhattan")

    h1 = diagrams[1].positive_bars()
    assert h1.n_features == 1
    assert h1.birth[0] == pytest.approx(1.0)
    assert h1.death[0] == pytest.approx(2.0)
    assert diagrams[0].threshold == pytest.approx(2.0)
    assert h1.truncated is False
