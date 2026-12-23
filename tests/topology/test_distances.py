"""Feature: Distances between persistence diagrams and diagram-derived curves.

Covers Wasserstein-1/2, bottleneck, landscape, Betti, and entropy distances,
metric and scale properties, and the consecutive-window homological
derivative wrapper.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from tda_engine.topology.diagrams import PersistenceDiagram
from tda_engine.topology.distances import (
    betti_distance,
    bottleneck_distance,
    entropy_distance,
    homological_derivative,
    landscape_distance,
    wasserstein_distance,
)
from tda_engine.topology.vectorize import persistence_landscape


def _h1(*pairs: tuple[float, float]) -> PersistenceDiagram:
    return PersistenceDiagram.from_triples([[1, birth, death] for birth, death in pairs])


def test_single_bar_distances_to_empty_match_closed_forms() -> None:
    """Given one H1 bar (1, sqrt(2)) and an empty diagram.
    When Wasserstein, bottleneck, landscape, Betti, and entropy distances are
    computed.
    Then each distance matches its closed-form diagonal-matching value.
    """
    bar = _h1((1.0, np.sqrt(2.0)))
    empty = PersistenceDiagram.empty()
    lifetime = np.sqrt(2.0) - 1.0

    assert wasserstein_distance(bar, empty, p=1) == pytest.approx(lifetime / np.sqrt(2.0))
    assert wasserstein_distance(bar, empty, p=2) == pytest.approx(lifetime / np.sqrt(2.0))
    assert bottleneck_distance(bar, empty) == pytest.approx(lifetime / 2.0)
    assert landscape_distance(bar, empty, p=1) == pytest.approx(lifetime**2 / 4.0)
    assert landscape_distance(bar, empty, p=2) == pytest.approx(np.sqrt(lifetime**3 / 12.0))
    assert landscape_distance(bar, empty, p=np.inf) == pytest.approx(lifetime / 2.0)
    assert betti_distance(bar, empty, p=1) == pytest.approx(lifetime)
    assert betti_distance(bar, empty, p=2) == pytest.approx(np.sqrt(lifetime))
    assert betti_distance(bar, empty, p=np.inf) == pytest.approx(1.0)
    assert entropy_distance(bar, empty) == 0.0


def test_wasserstein_distinguishes_p1_and_p2_for_matched_bars() -> None:
    """Given two copies of bar (0, 2) versus two copies of bar (0, 1).
    When Wasserstein-1 and Wasserstein-2 distances are computed.
    Then the optimal point-to-point matching gives 2 and sqrt(2).
    """
    long_bars = _h1((0.0, 2.0), (0.0, 2.0))
    short_bars = _h1((0.0, 1.0), (0.0, 1.0))

    assert wasserstein_distance(long_bars, short_bars, p=1) == pytest.approx(2.0)
    assert wasserstein_distance(long_bars, short_bars, p=2) == pytest.approx(np.sqrt(2.0))


def test_wasserstein_matches_far_apart_bars_to_the_diagonal() -> None:
    """Given bars (0, 1) and (10, 11) separated by a large shift.
    When Wasserstein-1 and Wasserstein-2 distances are computed.
    Then matching each bar to the diagonal is cheaper than matching them to
    each other, yielding sqrt(2) and 1.
    """
    left = _h1((0.0, 1.0))
    right = _h1((10.0, 11.0))

    assert wasserstein_distance(left, right, p=1) == pytest.approx(np.sqrt(2.0))
    assert wasserstein_distance(left, right, p=2) == pytest.approx(1.0)


def test_wasserstein_is_a_metric_and_scales_linearly() -> None:
    """Given three small H1 diagrams and a coordinate scale factor of 3.
    When Wasserstein distances are computed for p=1 and p=2.
    Then non-negativity, symmetry, identity, triangle inequality, and linear
    scale covariance hold.
    """
    first = _h1((0.0, 1.0))
    second = _h1((0.0, 2.0))
    third = _h1((1.0, 2.0))
    scaled_first = _h1((0.0, 3.0))
    scaled_second = _h1((0.0, 6.0))
    scale = 3.0

    for p in (1, 2):
        d12 = wasserstein_distance(first, second, p=p)
        d23 = wasserstein_distance(second, third, p=p)
        d13 = wasserstein_distance(first, third, p=p)

        assert d12 >= 0.0
        assert d12 == pytest.approx(wasserstein_distance(second, first, p=p))
        assert wasserstein_distance(first, first, p=p) == 0.0
        assert d13 <= d12 + d23 + 1e-12
        assert wasserstein_distance(scaled_first, scaled_second, p=p) == pytest.approx(d12 * scale)


def test_wasserstein_rejects_invalid_parameters_and_dimension_mismatch() -> None:
    """Given mixed-dimensional, mismatched-dimensional, non-diagram, or
    invalid-p inputs.
    When wasserstein_distance is called.
    Then ValueError or TypeError is raised as appropriate.
    """
    h1 = _h1((0.0, 1.0))
    h0 = PersistenceDiagram.from_triples([[0, 0.0, 1.0]])
    mixed = PersistenceDiagram.from_triples([[0, 0.0, 1.0], [1, 0.0, 1.0]])

    with pytest.raises(ValueError, match="single homology dimension"):
        wasserstein_distance(mixed, h1)
    with pytest.raises(ValueError, match="same homology dimension"):
        wasserstein_distance(h0, h1)
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        wasserstein_distance(object(), h1)  # type: ignore[arg-type]
    for p in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="p"):
            wasserstein_distance(h1, h1, p=p)


def test_bottleneck_is_a_metric_and_scales_linearly() -> None:
    """Given small H1 diagrams and a coordinate scale factor of 3.
    When bottleneck distances are computed.
    Then non-negativity, symmetry, identity, triangle inequality, linear scale
    covariance, and diagonal matching for far bars hold.
    """
    first = _h1((0.0, 1.0))
    second = _h1((0.0, 2.0))
    third = _h1((1.0, 2.0))
    far = _h1((10.0, 11.0))
    scale = 3.0

    d12 = bottleneck_distance(first, second)
    d23 = bottleneck_distance(second, third)
    d13 = bottleneck_distance(first, third)

    assert bottleneck_distance(far, first) == pytest.approx(0.5)
    assert d12 >= 0.0
    assert bottleneck_distance(second, first) == pytest.approx(d12)
    assert bottleneck_distance(first, first) == 0.0
    assert d13 <= d12 + d23 + 1e-12
    assert bottleneck_distance(_h1((0.0, 3.0)), _h1((0.0, 6.0))) == pytest.approx(d12 * scale)
    with pytest.raises(ValueError, match="same homology dimension"):
        bottleneck_distance(PersistenceDiagram.from_triples([[0, 0.0, 1.0]]), first)


def test_landscape_distance_is_a_metric_on_small_diagrams() -> None:
    """Given three H1 diagrams with overlapping bars.
    When landscape distances are computed for p=1, 2, and infinity.
    Then the result is non-negative, symmetric, zero on identical diagrams,
    and satisfies the triangle inequality.
    """
    first = _h1((0.0, 2.0))
    second = _h1((1.0, 3.0))
    third = _h1((0.0, 3.0), (1.0, 2.0))

    for p in (1, 2, np.inf):
        d12 = landscape_distance(first, second, p=p)
        d23 = landscape_distance(second, third, p=p)
        d13 = landscape_distance(first, third, p=p)

        assert d12 >= 0.0
        assert d12 == pytest.approx(landscape_distance(second, first, p=p))
        assert landscape_distance(first, first, p=p) == pytest.approx(0.0)
        assert landscape_distance(third, third, p=p) == pytest.approx(0.0)
        assert d13 <= d12 + d23 + 1e-9


def test_landscape_distance_scale_covariance_uses_power_law() -> None:
    """Given two H1 diagrams scaled by 3 in birth and death.
    When landscape distances are computed for p=1, 2, and infinity.
    Then distances scale by c^2, c^(3/2), and c respectively.
    """
    base_first = _h1((0.0, 2.0))
    base_second = _h1((1.0, 3.0))
    scale = 3.0
    scaled_first = _h1((0.0, 2.0 * scale))
    scaled_second = _h1((1.0 * scale, 3.0 * scale))

    assert landscape_distance(scaled_first, scaled_second, p=1) == pytest.approx(
        landscape_distance(base_first, base_second, p=1) * scale**2
    )
    assert landscape_distance(scaled_first, scaled_second, p=2) == pytest.approx(
        landscape_distance(base_first, base_second, p=2) * scale**1.5
    )
    assert landscape_distance(scaled_first, scaled_second, p=np.inf) == pytest.approx(
        landscape_distance(base_first, base_second, p=np.inf) * scale
    )


def test_landscape_distance_validates_parameters_and_dimensions() -> None:
    """Given invalid p values, mismatched dimensions, or non-diagram input.
    When landscape_distance is called.
    Then ValueError or TypeError is raised.
    """
    h1 = _h1((0.0, 1.0))
    h0 = PersistenceDiagram.from_triples([[0, 0.0, 1.0]])

    with pytest.raises(ValueError, match="same homology dimension"):
        landscape_distance(h0, h1)
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        landscape_distance(object(), h1)  # type: ignore[arg-type]
    for p in (0, -1, np.nan):
        with pytest.raises(ValueError, match="p"):
            landscape_distance(h1, h1, p=p)


def test_betti_distance_matches_disjoint_and_overlapping_interval_oracles() -> None:
    """Given disjoint bars [0,1) versus [2,3), and overlapping bars [0,2)
    versus [1,3).
    When Betti distances are computed.
    Then the disjoint case matches 2/sqrt(2)/1 and overlapping case also
    integrates the symmetric difference of active intervals.
    """
    left = _h1((0.0, 1.0))
    right = _h1((2.0, 3.0))
    wide = _h1((0.0, 2.0))
    shifted = _h1((1.0, 3.0))

    assert betti_distance(left, right) == pytest.approx(2.0)
    assert betti_distance(left, right, p=2) == pytest.approx(np.sqrt(2.0))
    assert betti_distance(left, right, p=np.inf) == pytest.approx(1.0)
    assert betti_distance(wide, shifted, p=1) == pytest.approx(2.0)
    assert betti_distance(wide, shifted, p=2) == pytest.approx(np.sqrt(2.0))
    assert betti_distance(wide, shifted, p=np.inf) == pytest.approx(1.0)


def test_betti_distance_is_a_metric_with_scale_and_validation_rules() -> None:
    """Given three H1 diagrams and a coordinate scale factor of 3.
    When Betti distances are computed.
    Then metric properties hold, L1 scales by c, L2 by sqrt(c), Linf is
    invariant, and invalid inputs are rejected.
    """
    first = _h1((0.0, 1.0))
    second = _h1((0.5, 2.0))
    third = _h1((1.0, 3.0))
    scale = 3.0
    scaled_first = _h1((0.0, 1.0 * scale))
    scaled_second = _h1((0.5 * scale, 2.0 * scale))

    for p in (1, 2, np.inf):
        d12 = betti_distance(first, second, p=p)
        d23 = betti_distance(second, third, p=p)
        d13 = betti_distance(first, third, p=p)
        assert d12 >= 0.0
        assert d12 == pytest.approx(betti_distance(second, first, p=p))
        assert betti_distance(first, first, p=p) == 0.0
        assert d13 <= d12 + d23 + 1e-12

    assert betti_distance(scaled_first, scaled_second, p=1) == pytest.approx(
        betti_distance(first, second, p=1) * scale
    )
    assert betti_distance(scaled_first, scaled_second, p=2) == pytest.approx(
        betti_distance(first, second, p=2) * np.sqrt(scale)
    )
    assert betti_distance(scaled_first, scaled_second, p=np.inf) == pytest.approx(
        betti_distance(first, second, p=np.inf)
    )
    with pytest.raises(ValueError, match="same homology dimension"):
        betti_distance(PersistenceDiagram.from_triples([[0, 0.0, 1.0]]), first)
    with pytest.raises(ValueError, match="p"):
        betti_distance(first, second, p=0)
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        betti_distance(object(), first)  # type: ignore[arg-type]


def test_entropy_distance_is_symmetric_metric_and_scale_invariant() -> None:
    """Given equal-bar, single-bar, and scaled H1 diagrams.
    When entropy_distance is computed.
    Then it equals the absolute entropy difference, is symmetric, satisfies
    the triangle inequality, and is invariant under scaling.
    """
    equal = _h1((0.0, 1.0), (0.0, 1.0))
    single = _h1((0.0, 5.0))
    scaled_equal = _h1((0.0, 4.0), (0.0, 4.0))
    scaled_single = _h1((0.0, 20.0))

    distance = entropy_distance(equal, single)

    assert distance == pytest.approx(np.log(2.0))
    assert entropy_distance(single, equal) == pytest.approx(distance)
    assert entropy_distance(equal, equal) == 0.0
    assert entropy_distance(equal, single) <= (
        entropy_distance(equal, _h1((0.0, 1.0))) + entropy_distance(_h1((0.0, 1.0)), single)
    )
    assert entropy_distance(scaled_equal, scaled_single) == pytest.approx(distance)
    with pytest.raises(ValueError, match="same homology dimension"):
        entropy_distance(PersistenceDiagram.from_triples([[0, 0.0, 1.0]]), equal)


def test_homological_derivative_wraps_wasserstein_and_nan_for_first_window() -> None:
    """Given a previous diagram or None and a current diagram.
    When homological_derivative is called with p=1 or p=2.
    Then None yields NaN, identical windows yield 0, and differing windows
    equal the Wasserstein distance.
    """
    previous = _h1((0.0, 1.0))
    current = _h1((0.5, 2.0))

    assert math.isnan(homological_derivative(None, current))
    assert homological_derivative(previous, previous) == 0.0
    assert homological_derivative(previous, current, p=2) == pytest.approx(
        wasserstein_distance(previous, current, p=2)
    )
    assert homological_derivative(previous, current, p=1) == pytest.approx(
        wasserstein_distance(previous, current, p=1)
    )
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        homological_derivative(previous, object())  # type: ignore[arg-type]


@pytest.mark.parametrize("p", [1.5, 2.5, 5.0])
def test_landscape_distance_sign_changing_layers_matches_quad_oracle(p: float) -> None:
    """Given diagrams whose landscape layer differences change sign.
    When the Lp landscape distance is computed for finite non-integer p.
    Then the result matches an independent high-precision scipy quad oracle.
    """
    left = _h1((0.0, 2.0), (1.0, 4.0))
    right = _h1((0.5, 3.0))

    def integrand(t: float) -> float:
        left_layers = persistence_landscape(left, [t], max_layers=2)
        right_layers = persistence_landscape(right, [t], max_layers=2)
        difference = np.abs(left_layers - right_layers)
        return float(np.sum(difference**p))

    expected_integral, _ = quad(integrand, 0.0, 4.0, epsabs=1e-12, epsrel=1e-12, limit=500)
    expected = expected_integral ** (1.0 / p)

    assert landscape_distance(left, right, p=p) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("p", [1.5, 2.5, 5.0])
def test_landscape_distance_identical_and_large_p_are_stable(p: float) -> None:
    """Given identical diagrams and diagrams with large p.
    When the Lp landscape distance is computed.
    Then identical diagrams give zero and large p remains finite and symmetric.
    """
    left = _h1((0.0, 2.0), (1.0, 4.0))
    right = _h1((0.5, 3.0))

    assert landscape_distance(left, left, p=p) == pytest.approx(0.0)
    forward = landscape_distance(left, right, p=40.0)
    backward = landscape_distance(right, left, p=40.0)
    assert np.isfinite(forward)
    assert forward >= 0.0
    assert forward == pytest.approx(backward)


def test_homological_derivative_validates_p_even_for_first_window() -> None:
    """Given previous=None and invalid or infinite Wasserstein exponents p.
    When homological_derivative is called.
    Then ValueError is raised before the NaN early return, while valid p still
    returns NaN and valid previous windows match Wasserstein.
    """
    current = _h1((0.5, 2.0))
    previous = _h1((0.0, 1.0))

    assert math.isnan(homological_derivative(None, current, p=2.0))
    for p in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="p"):
            homological_derivative(None, current, p=p)
    for p in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="p"):
            homological_derivative(previous, current, p=p)
    assert homological_derivative(previous, current, p=2.0) == pytest.approx(
        wasserstein_distance(previous, current, p=2.0)
    )


def test_distances_handle_zero_persistence_and_duplicate_bars() -> None:
    """Given diagrams with zero-persistence or duplicate bars.
    When pairwise distances are computed.
    Then zero-persistence bars do not change distances, duplicate diagrams
    have zero distance, and duplicate versus single bars are positive.
    """
    positive = _h1((0.0, 2.0))
    with_zero = PersistenceDiagram.from_triples([[1, 0.0, 2.0], [1, 1.0, 1.0]])
    duplicate = _h1((0.0, 2.0), (0.0, 2.0))

    for metric in (
        lambda left, right: wasserstein_distance(left, right, p=1),
        lambda left, right: wasserstein_distance(left, right, p=2),
        bottleneck_distance,
        lambda left, right: landscape_distance(left, right, p=2),
        betti_distance,
    ):
        assert metric(with_zero, positive) == pytest.approx(0.0)
        assert metric(duplicate, duplicate) == pytest.approx(0.0)
        assert metric(duplicate, positive) >= 0.0
        assert metric(duplicate, positive) == pytest.approx(metric(positive, duplicate), abs=1e-12)
