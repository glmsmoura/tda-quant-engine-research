"""Feature: Persistence-diagram vectorizations, norms, and descriptors.

Covers persistence landscapes and their exact norms, persistence entropy,
Betti curves and summaries, diagram descriptors, and their oracle/property
contracts.
"""

from __future__ import annotations

import numpy as np
import pytest

from tda_engine.synthetic.manifolds import unit_square
from tda_engine.topology._diagram_helpers import _integrate_abs_linear_power
from tda_engine.topology.backend import compute_persistence
from tda_engine.topology.diagrams import PersistenceDiagram
from tda_engine.topology.vectorize import (
    BettiSummary,
    LandscapeNorms,
    PersistenceDescriptors,
    betti_curve,
    betti_summary,
    diagram_descriptors,
    landscape_norm,
    landscape_norms,
    persistence_entropy,
    persistence_landscape,
)


def test_square_h1_single_bar_matches_closed_form_oracles() -> None:
    """Given the square H1 diagram with one bar (1, sqrt(2)).
    When all vectorizations and geometry descriptors are computed.
    Then landscape norms, persistence summaries, entropy, and Betti values
    match their closed forms.
    """
    diagram = compute_persistence(unit_square(), maxdim=1)[1]
    lifetime = np.sqrt(2.0) - 1.0

    norms = landscape_norms(diagram)
    descriptors = diagram_descriptors(diagram)
    grid = np.array([0.0, 1.0, np.sqrt(2.0), 2.0])

    assert isinstance(norms, LandscapeNorms)
    assert isinstance(descriptors, PersistenceDescriptors)
    assert norms.l1 == pytest.approx(lifetime**2 / 4.0)
    assert norms.l2 == pytest.approx(np.sqrt(lifetime**3 / 12.0))
    assert norms.linf == pytest.approx(lifetime / 2.0)
    assert landscape_norm(diagram, p=1) == pytest.approx(norms.l1)
    assert landscape_norm(diagram, p=2) == pytest.approx(norms.l2)
    assert landscape_norm(diagram, p=np.inf) == pytest.approx(norms.linf)

    assert descriptors.count == 1
    assert descriptors.total_persistence == pytest.approx(lifetime)
    assert descriptors.max_persistence == pytest.approx(lifetime)
    assert descriptors.mean_persistence == pytest.approx(lifetime)
    assert descriptors.median_persistence == pytest.approx(lifetime)
    assert descriptors.min_birth == pytest.approx(1.0)
    assert descriptors.max_birth == pytest.approx(1.0)
    assert descriptors.min_death == pytest.approx(np.sqrt(2.0))
    assert descriptors.max_death == pytest.approx(np.sqrt(2.0))
    assert descriptors.width == pytest.approx(0.0)
    assert descriptors.height == pytest.approx(lifetime)
    assert descriptors.inv == pytest.approx(0.0)
    assert persistence_entropy(diagram) == 0.0
    np.testing.assert_allclose(betti_curve(diagram, grid), [0.0, 1.0, 0.0, 0.0])


def test_empty_diagram_produces_zero_descriptors_and_shapes() -> None:
    """Given an empty persistence diagram.
    When every vectorization, norm, and descriptor is computed.
    Then all finite outputs are zero and landscape arrays retain the grid width
    with the requested number of layers.
    """
    diagram = PersistenceDiagram.empty()
    grid = np.array([0.0, 1.0, 2.0])

    descriptors = diagram_descriptors(diagram)
    summary = betti_summary(diagram, grid)
    norms = landscape_norms(diagram)

    assert norms == LandscapeNorms(l1=0.0, l2=0.0, linf=0.0)
    assert landscape_norm(diagram, p=1) == 0.0
    assert landscape_norm(diagram, p=2) == 0.0
    assert landscape_norm(diagram, p=np.inf) == 0.0
    assert landscape_norm(diagram, p=2, top_k=1) == 0.0
    assert persistence_entropy(diagram) == 0.0
    assert descriptors.count == 0
    assert descriptors.total_persistence == 0.0
    assert descriptors.max_persistence == 0.0
    assert descriptors.mean_persistence == 0.0
    assert descriptors.median_persistence == 0.0
    assert descriptors.min_birth == 0.0
    assert descriptors.max_birth == 0.0
    assert descriptors.mean_birth == 0.0
    assert descriptors.min_death == 0.0
    assert descriptors.max_death == 0.0
    assert descriptors.mean_death == 0.0
    assert descriptors.width == 0.0
    assert descriptors.height == 0.0
    assert descriptors.inv == 0.0
    np.testing.assert_array_equal(betti_curve(diagram, grid), np.zeros(3))
    assert isinstance(summary, BettiSummary)
    assert summary.integral == 0.0
    assert summary.mean == 0.0
    assert summary.max == 0.0
    assert persistence_landscape(diagram, grid).shape == (0, 3)
    padded = persistence_landscape(diagram, grid, max_layers=2)
    assert padded.shape == (2, 3)
    np.testing.assert_array_equal(padded, np.zeros((2, 3)))


def test_single_tent_landscape_evaluation_matches_grid_values() -> None:
    """Given a single H1 bar with lifetime 2 on [0, 2].
    When the persistence landscape is evaluated on a five-point grid.
    Then the tent values match [0, 0.5, 1.0, 0.5, 0.0] and requested extra
    layers are padded with zeros.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 2.0]])
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

    default = persistence_landscape(diagram, grid)
    single = persistence_landscape(diagram, grid, max_layers=1)
    padded = persistence_landscape(diagram, grid, max_layers=2)

    assert default.shape == (1, 5)
    np.testing.assert_allclose(single[0], [0.0, 0.5, 1.0, 0.5, 0.0])
    np.testing.assert_allclose(padded[0], single[0])
    np.testing.assert_array_equal(padded[1], np.zeros(5))


def test_multiple_tents_are_sorted_pointwise_across_layers() -> None:
    """Given two overlapping H1 bars with different tent heights.
    When landscape layers are evaluated at several grid points.
    Then each layer is the pointwise descending order statistic of the tents.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 4.0], [1, 1.0, 3.0]])
    grid = np.array([1.0, 2.0, 3.0])

    layers = persistence_landscape(diagram, grid)

    assert layers.shape == (2, 3)
    np.testing.assert_allclose(layers, [[1.0, 2.0, 1.0], [0.0, 1.0, 0.0]])
    assert np.all(np.diff(layers, axis=0) <= 0.0)


def test_multi_interval_landscape_norms_match_sum_of_closed_forms() -> None:
    """Given two overlapping H1 bars, each with lifetime 2.
    When landscape norms are computed.
    Then L1 and L2 add the squared/cubed tent contributions and Linf is the
    maximum tent height.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 2.0], [1, 1.0, 3.0]])

    norms = landscape_norms(diagram)

    assert norms.l1 == pytest.approx(2.0 * (2.0**2 / 4.0))
    assert norms.l2 == pytest.approx(np.sqrt(2.0 * (2.0**3 / 12.0)))
    assert norms.linf == pytest.approx(1.0)


def test_top_k_landscape_norms_restrict_to_requested_layers() -> None:
    """Given two identical H1 bars with lifetime 2.
    When norms are restricted to the top layer versus all layers.
    Then the top-1 norm equals one tent's closed form and all-layer norms equal
    the additive two-tent values.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 2.0], [1, 0.0, 2.0]])

    top_one = landscape_norms(diagram, top_k=1)
    all_layers = landscape_norms(diagram)

    assert top_one.l1 == pytest.approx(1.0)
    assert top_one.l2 == pytest.approx(np.sqrt(2.0**3 / 12.0))
    assert top_one.linf == pytest.approx(1.0)
    assert all_layers.l1 == pytest.approx(2.0)
    assert all_layers.l2 == pytest.approx(np.sqrt(2.0 * (2.0**3 / 12.0)))
    assert landscape_norm(diagram, p=1, top_k=1) == pytest.approx(top_one.l1)
    assert landscape_norms(diagram, top_k=5) == all_layers


def test_betti_curve_uses_left_closed_right_open_intervals() -> None:
    """Given a bar [1, 2) and a grid through 0, 1, 2, and 3.
    When the Betti curve is evaluated.
    Then the curve is 1 at birth, 0 at death, and 0 outside the half-open
    interval.
    """
    diagram = PersistenceDiagram.from_triples([[1, 1.0, 2.0]])
    grid = np.array([0.0, 1.0, 2.0, 3.0])

    curve = betti_curve(diagram, grid)

    np.testing.assert_array_equal(curve, [0.0, 1.0, 0.0, 0.0])


def test_betti_curve_counts_overlapping_bars_at_each_grid_point() -> None:
    """Given bars [0, 3) and [1, 2).
    When the Betti curve is evaluated inside each sub-interval.
    Then the counts are 1, 2, and 1 respectively.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 3.0], [1, 1.0, 2.0]])
    grid = np.array([0.5, 1.5, 2.5])

    assert betti_curve(diagram, grid).tolist() == [1.0, 2.0, 1.0]


def test_betti_summary_matches_trapezoidal_integral_mean_and_max() -> None:
    """Given a single bar [1, 2) and a unit-spaced grid [0, 3].
    When the Betti curve is summarized.
    Then the curve is [0, 1, 0, 0], the integral is 1, the mean is 0.25, and
    the maximum is 1.
    """
    diagram = PersistenceDiagram.from_triples([[1, 1.0, 2.0]])
    grid = np.array([0.0, 1.0, 2.0, 3.0])

    summary = betti_summary(diagram, grid)

    assert summary.integral == pytest.approx(1.0)
    assert summary.mean == pytest.approx(0.25)
    assert summary.max == pytest.approx(1.0)


def test_persistence_entropy_matches_normalized_lifetime_formula() -> None:
    """Given empty, single-bar, equal-lifetime, and unequal-lifetime diagrams.
    When persistence entropy is computed.
    Then it is zero for empty/single bars, log(2) for two equal bars, and the
    normalized-lifetime Shannon entropy otherwise within [0, log(n)].
    """
    equal = PersistenceDiagram.from_triples([[1, 0.0, 1.0], [1, 0.0, 1.0]])
    single = PersistenceDiagram.from_triples([[1, 0.0, 5.0]])
    unequal = PersistenceDiagram.from_triples([[1, 0.0, 1.0], [1, 0.0, 2.0], [1, 0.0, 3.0]])
    lifetimes = np.array([1.0, 2.0, 3.0])
    probabilities = lifetimes / lifetimes.sum()
    expected = float(-np.sum(probabilities * np.log(probabilities)))

    assert persistence_entropy(PersistenceDiagram.empty()) == 0.0
    assert persistence_entropy(single) == 0.0
    assert persistence_entropy(equal) == pytest.approx(np.log(2.0))
    assert persistence_entropy(unequal) == pytest.approx(expected)
    assert 0.0 <= persistence_entropy(unequal) <= np.log(3.0)


def test_persistence_entropy_is_scale_invariant() -> None:
    """Given a diagram with unequal lifetimes.
    When all birth and death coordinates are multiplied by 7.
    Then persistence entropy is unchanged.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 1.0], [1, 2.0, 6.0]])
    scaled = PersistenceDiagram.from_triples([[1, 0.0, 7.0], [1, 14.0, 42.0]])

    assert persistence_entropy(scaled) == pytest.approx(persistence_entropy(diagram))


def test_diagram_descriptors_match_closed_form_multi_bar_values() -> None:
    """Given positive bars (1, 3) and (2, 4) plus one zero-persistence bar.
    When diagram descriptors are computed.
    Then only positive bars count and total/max/mean/median persistence,
    birth/death statistics, width, height, and inv match closed forms.
    """
    diagram = PersistenceDiagram.from_triples([[1, 1.0, 3.0], [1, 2.0, 4.0], [1, 2.0, 2.0]])

    descriptors = diagram_descriptors(diagram)

    assert descriptors.count == 2
    assert descriptors.total_persistence == pytest.approx(4.0)
    assert descriptors.max_persistence == pytest.approx(2.0)
    assert descriptors.mean_persistence == pytest.approx(2.0)
    assert descriptors.median_persistence == pytest.approx(2.0)
    assert descriptors.min_birth == pytest.approx(1.0)
    assert descriptors.max_birth == pytest.approx(2.0)
    assert descriptors.mean_birth == pytest.approx(1.5)
    assert descriptors.min_death == pytest.approx(3.0)
    assert descriptors.max_death == pytest.approx(4.0)
    assert descriptors.mean_death == pytest.approx(3.5)
    assert descriptors.width == pytest.approx(1.0)
    assert descriptors.height == pytest.approx(2.0)
    assert descriptors.inv == pytest.approx(2.0)


def test_square_cloud_scaling_matches_documented_powers() -> None:
    """Given the unit-square H1 diagram and the same cloud scaled by 3.
    When landscape norms, persistence descriptors, and entropy are compared.
    Then L1 scales by c^2, L2 by c^(3/2), Linf/summaries by c, and entropy and
    count are invariant.
    """
    scale = 3.0
    base = compute_persistence(unit_square(), maxdim=1)[1]
    scaled = compute_persistence(unit_square() * scale, maxdim=1)[1]

    base_norms = landscape_norms(base)
    scaled_norms = landscape_norms(scaled)
    base_desc = diagram_descriptors(base)
    scaled_desc = diagram_descriptors(scaled)

    assert scaled_norms.l1 == pytest.approx(base_norms.l1 * scale**2)
    assert scaled_norms.l2 == pytest.approx(base_norms.l2 * scale**1.5)
    assert scaled_norms.linf == pytest.approx(base_norms.linf * scale)
    assert scaled_desc.total_persistence == pytest.approx(base_desc.total_persistence * scale)
    assert scaled_desc.max_persistence == pytest.approx(base_desc.max_persistence * scale)
    assert scaled_desc.mean_persistence == pytest.approx(base_desc.mean_persistence * scale)
    assert scaled_desc.median_persistence == pytest.approx(base_desc.median_persistence * scale)
    assert scaled_desc.height == pytest.approx(base_desc.height * scale)
    assert scaled_desc.count == base_desc.count
    assert persistence_entropy(scaled) == pytest.approx(persistence_entropy(base))


def test_descriptor_width_and_inv_scale_quadratically_with_coordinates() -> None:
    """Given bars (1, 3) and (2, 4).
    When diagram coordinates are scaled by 3.
    Then width and height scale by 3 and inv scales by 9 while count is
    invariant.
    """
    base = PersistenceDiagram.from_triples([[1, 1.0, 3.0], [1, 2.0, 4.0]])
    scaled = PersistenceDiagram.from_triples([[1, 3.0, 9.0], [1, 6.0, 12.0]])

    base_desc = diagram_descriptors(base)
    scaled_desc = diagram_descriptors(scaled)

    assert scaled_desc.width == pytest.approx(base_desc.width * 3.0)
    assert scaled_desc.height == pytest.approx(base_desc.height * 3.0)
    assert scaled_desc.inv == pytest.approx(base_desc.inv * 9.0)
    assert scaled_desc.count == base_desc.count


def test_square_rigid_motion_preserves_vectorizations_and_descriptors() -> None:
    """Given a unit square rigidly rotated and translated in the plane.
    When H1 vectorizations and descriptors are computed for both clouds.
    Then landscape norms, descriptors, and entropy are unchanged.
    """
    square = unit_square()
    theta = 0.61
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    transformed = square @ rotation.T + np.array([4.0, -2.5])

    original = compute_persistence(square, maxdim=1)[1]
    moved = compute_persistence(transformed, maxdim=1)[1]

    assert landscape_norms(moved).l1 == pytest.approx(landscape_norms(original).l1)
    assert landscape_norms(moved).l2 == pytest.approx(landscape_norms(original).l2)
    assert landscape_norms(moved).linf == pytest.approx(landscape_norms(original).linf)
    assert diagram_descriptors(moved) == pytest.approx(diagram_descriptors(original))
    assert persistence_entropy(moved) == pytest.approx(persistence_entropy(original))


def test_zero_persistence_bars_are_ignored_by_descriptors() -> None:
    """Given a diagram containing one positive bar and one zero-persistence bar.
    When descriptors, entropy, landscape norms, and Betti curves are computed.
    Then outputs match the diagram containing only the positive bar.
    """
    with_zero = PersistenceDiagram.from_triples([[1, 1.0, 1.0], [1, 0.0, 2.0]])
    positive_only = PersistenceDiagram.from_triples([[1, 0.0, 2.0]])
    grid = np.array([0.25, 1.0, 1.75])

    assert diagram_descriptors(with_zero) == diagram_descriptors(positive_only)
    assert landscape_norms(with_zero) == landscape_norms(positive_only)
    assert persistence_entropy(with_zero) == persistence_entropy(positive_only)
    np.testing.assert_array_equal(betti_curve(with_zero, grid), betti_curve(positive_only, grid))


@pytest.mark.parametrize("p", [0, -1, np.nan, 0.5])
def test_landscape_norm_rejects_invalid_p(p: float) -> None:
    """Given a valid diagram and an invalid norm exponent p < 1 or NaN.
    When landscape_norm is called.
    Then ValueError is raised.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 1.0]])

    with pytest.raises(ValueError, match="p"):
        landscape_norm(diagram, p=p)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_landscape_norm_rejects_invalid_top_k(top_k: object) -> None:
    """Given a valid diagram and an invalid top_k value.
    When landscape_norm or landscape_norms is called.
    Then ValueError is raised.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 1.0]])

    with pytest.raises(ValueError, match="top_k"):
        landscape_norm(diagram, p=2, top_k=top_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        landscape_norms(diagram, top_k=top_k)  # type: ignore[arg-type]


def test_landscape_and_betti_grids_are_validated() -> None:
    """Given malformed evaluation grids (2D, non-finite, too short, or
    non-increasing).
    When persistence_landscape, betti_curve, or betti_summary is called.
    Then ValueError is raised before evaluation.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 1.0]])

    with pytest.raises(ValueError, match="grid"):
        persistence_landscape(diagram, np.array([[0.0, 1.0]]))
    with pytest.raises(ValueError, match="grid"):
        persistence_landscape(diagram, np.array([0.0, np.nan]))
    with pytest.raises(ValueError, match="grid"):
        persistence_landscape(diagram, np.array([]))
    with pytest.raises(ValueError, match="grid"):
        betti_curve(diagram, np.array([0.0]))
    with pytest.raises(ValueError, match="grid"):
        betti_curve(diagram, np.array([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="grid"):
        betti_summary(diagram, np.array([0.0, np.inf]))


@pytest.mark.parametrize("max_layers", [0, -1, 1.5, True])
def test_persistence_landscape_rejects_invalid_max_layers(max_layers: object) -> None:
    """Given a valid diagram and an invalid max_layers value.
    When persistence_landscape is called.
    Then ValueError is raised.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 1.0]])

    with pytest.raises(ValueError, match="max_layers"):
        persistence_landscape(
            diagram,
            np.array([0.0, 1.0]),
            max_layers=max_layers,  # type: ignore[arg-type]
        )


def test_vectorization_functions_reject_non_diagram_inputs() -> None:
    """Given non-PersistenceDiagram objects.
    When each vectorization entry point is called.
    Then TypeError is raised.
    """
    grid = np.array([0.0, 1.0])

    with pytest.raises(TypeError, match="PersistenceDiagram"):
        landscape_norm(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        landscape_norms(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        persistence_entropy(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        betti_curve(object(), grid)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        betti_summary(object(), grid)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        diagram_descriptors(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        persistence_landscape(object(), grid)  # type: ignore[arg-type]


@pytest.mark.parametrize("p", [1.5, 2.5, 5.0])
def test_single_tent_arbitrary_p_norm_matches_closed_form(p: float) -> None:
    """Given a single H1 bar with lifetime 2.
    When the Lp landscape norm is computed for finite non-integer and
    integer p values.
    Then the norm matches the closed form of the exact tent integral.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 2.0]])
    lifetime = 2.0
    integral = lifetime ** (p + 1.0) / (2.0**p * (p + 1.0))

    assert landscape_norm(diagram, p=p) == pytest.approx(integral ** (1.0 / p))


@pytest.mark.parametrize("p", [1.5, 2.5, 5.0])
def test_all_layer_norm_equals_sum_of_tent_integrals_for_arbitrary_p(p: float) -> None:
    """Given two overlapping H1 tents with lifetimes 2 and 4.
    When the all-layer Lp norm is computed.
    Then its p-th power equals the sum of the exact per-tent integrals.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 2.0], [1, 1.0, 5.0]])
    lifetimes = np.array([2.0, 4.0])
    total_integral = float(np.sum(lifetimes ** (p + 1.0)) / (2.0**p * (p + 1.0)))

    assert landscape_norm(diagram, p=p) == pytest.approx(total_integral ** (1.0 / p))


@pytest.mark.parametrize("p", [1.5, 2.5, 5.0])
def test_top_k_norm_restricts_layers_with_exact_analytical_integration(p: float) -> None:
    """Given two identical H1 bars with lifetime 2.
    When the top-1 and top-2 Lp landscape norms are computed.
    Then the top-1 norm equals one tent's closed form and the top-2 norm
    equals the two-tent norm.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 2.0], [1, 0.0, 2.0]])
    lifetime = 2.0
    single_integral = lifetime ** (p + 1.0) / (2.0**p * (p + 1.0))

    assert landscape_norm(diagram, p=p, top_k=1) == pytest.approx(single_integral ** (1.0 / p))
    assert landscape_norm(diagram, p=p, top_k=2) == pytest.approx(
        (2.0 * single_integral) ** (1.0 / p)
    )
    assert landscape_norms(diagram, top_k=1).l2 == pytest.approx(
        landscape_norm(diagram, p=2.0, top_k=1)
    )


@pytest.mark.parametrize(
    ("value0", "value1", "width", "p"),
    [
        (2.0, 2.0, 0.5, 1.5),
        (0.0, 0.0, 0.5, 2.5),
        (0.0, 2.0, 0.5, 2.5),
        (2.0, 0.0, 0.5, 5.0),
        (-2.0, 2.0, 0.5, 1.5),
        (-1.0, 3.0, 0.25, 2.5),
        (0.5, 0.5, 0.5, 100.0),
        (0.0, 0.5, 0.5, 100.0),
    ],
)
def test_integrate_abs_linear_power_matches_closed_forms(
    value0: float, value1: float, width: float, p: float
) -> None:
    """Given endpoint values, width, and exponent p.
    When the internal absolute-linear-power integrator is called.
    Then equal values, zeros, opposite signs, and large p match their exact
    analytical integrals without overflow or instability.
    """
    x = abs(value0)
    y = abs(value1)
    if x == 0.0 and y == 0.0:
        expected = 0.0
    elif value0 * value1 < 0.0:
        expected = width * (x ** (p + 1.0) + y ** (p + 1.0)) / ((p + 1.0) * (x + y))
    elif x == y:
        expected = width * x**p
    else:
        low, high = sorted((x, y))
        expected = width * (high ** (p + 1.0) - low ** (p + 1.0)) / ((p + 1.0) * (high - low))

    assert _integrate_abs_linear_power(value0, value1, width, p) == pytest.approx(
        expected, rel=1e-12, abs=1e-15
    )
