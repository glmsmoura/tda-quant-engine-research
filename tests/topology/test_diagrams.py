"""Feature: Persistence diagram data contract and validation.

Tests for the persistence diagram data contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from tda_engine.topology.diagrams import PersistenceDiagram


def test_empty_diagram_is_valid_and_zero_sized() -> None:
    """Given PersistenceDiagram.empty().
    When its properties are inspected.
    Then it is empty with zero features, empty lifetimes, zero essential H0 count, and not
    truncated.
    """
    diagram = PersistenceDiagram.empty()

    assert diagram.is_empty
    assert diagram.n_features == 0
    np.testing.assert_array_equal(diagram.lifetimes(), np.array([]))
    assert diagram.essential_h0_count == 0
    assert diagram.truncated is False


def test_from_triples_sorts_and_validates() -> None:
    """Given unsorted persistence triples across dimensions 0 and 1.
    When converted with PersistenceDiagram.from_triples.
    Then four features are produced sorted by dimension then birth with matching arrays.
    """
    diagram = PersistenceDiagram.from_triples(
        [[1, 0.5, 1.2], [0, 0.0, 1.0], [1, 0.2, 0.7], [0, 0.0, 0.2]]
    )

    assert diagram.n_features == 4
    assert diagram.dim.tolist() == [0, 0, 1, 1]
    assert diagram.birth.tolist() == [0.0, 0.0, 0.2, 0.5]
    assert diagram.death.tolist() == [0.2, 1.0, 0.7, 1.2]


def test_for_dimension_selects_requested_homology() -> None:
    """Given a diagram containing one H0 bar and one H1 bar.
    When selecting dimensions 1, 0, and 2.
    Then each existing dimension returns its single bar with correct lifetime and dimension
    2 is empty.
    """
    diagram = PersistenceDiagram.from_triples([[0, 0.0, 1.0], [1, 0.5, 1.5]])

    h1 = diagram.for_dimension(1)
    h0 = diagram.for_dimension(0)
    h2 = diagram.for_dimension(2)

    assert h1.n_features == 1
    assert h1.dim.tolist() == [1]
    np.testing.assert_allclose(h1.lifetimes(), [1.0])
    assert h0.n_features == 1
    assert h2.is_empty


def test_finite_excludes_infinite_deaths() -> None:
    """Given a diagram with one finite H0 bar and one infinite H0 bar.
    When the finite() filter is applied.
    Then only the finite bar remains with essential H0 count reset to zero.
    """
    diagram = PersistenceDiagram(
        dim=np.array([0, 0], dtype=int),
        birth=np.array([0.0, 0.0]),
        death=np.array([1.0, np.inf]),
        essential_h0_count=1,
    )

    finite = diagram.finite()

    assert finite.n_features == 1
    assert finite.essential_h0_count == 0
    assert finite.death.tolist() == [1.0]


def test_invalid_diagrams_raise() -> None:
    """Given triples with wrong shape, negative birth, death below birth, NaN birth, infinite
    death, or negative dimension, or a negative essential count.
    When the diagram is constructed.
    Then ValueError is raised for each invalid case.
    """
    with pytest.raises(ValueError):
        PersistenceDiagram.from_triples([[0, 0.0]])  # wrong shape
    with pytest.raises(ValueError):
        PersistenceDiagram.from_triples([[0, -0.1, 1.0]])  # negative birth
    with pytest.raises(ValueError):
        PersistenceDiagram.from_triples([[1, 2.0, 1.0]])  # death < birth
    with pytest.raises(ValueError):
        PersistenceDiagram.from_triples([[0, np.nan, 1.0]])
    with pytest.raises(ValueError):
        PersistenceDiagram.from_triples([[0, 0.0, np.inf]])
    with pytest.raises(ValueError):
        PersistenceDiagram.from_triples([[-1, 0.0, 1.0]])
    with pytest.raises(ValueError):
        PersistenceDiagram(
            dim=np.array([0]),
            birth=np.array([0.0]),
            death=np.array([1.0]),
            essential_h0_count=-1,
        )


def test_mismatched_array_lengths_raise() -> None:
    """Given dim, birth, and death arrays with mismatched lengths.
    When PersistenceDiagram is constructed.
    Then ValueError is raised.
    """
    with pytest.raises(ValueError):
        PersistenceDiagram(
            dim=np.array([0, 1]),
            birth=np.array([0.0]),
            death=np.array([1.0, 2.0]),
        )


def test_from_triples_rejects_non_integer_dimension() -> None:
    """Given a triple with a non-integer dimension value.
    When PersistenceDiagram.from_triples is called.
    Then ValueError matching "integer" is raised.
    """
    with pytest.raises(ValueError, match="integer"):
        PersistenceDiagram.from_triples([[0.7, 0.0, 1.0]])


def test_essential_h0_count_invariants_on_backend_diagram() -> None:
    """Given an H0 diagram computed from the unit square by the backend.
    When checking essential counts across for_dimension(0), for_dimension(1), and finite().
    Then H0 has one essential component bounded by its H0 bars, dimension 0 preserves
    metadata and arrays, dimension 1 has zero essential H0, and finite() has zero essential
    H0 with the same feature count.
    """
    from tda_engine.synthetic.manifolds import unit_square
    from tda_engine.topology.backend import compute_persistence

    h0 = compute_persistence(unit_square(), maxdim=1)[0]
    assert h0.essential_h0_count == 1
    assert h0.essential_h0_count <= int(np.sum(h0.dim == 0))

    sub = h0.for_dimension(0)
    assert sub.essential_h0_count == 1
    assert sub.truncated == h0.truncated
    assert sub.threshold == h0.threshold
    np.testing.assert_array_equal(sub.birth, h0.birth)
    np.testing.assert_array_equal(sub.death, h0.death)
    assert h0.for_dimension(1).essential_h0_count == 0

    finite = h0.finite()
    assert finite.essential_h0_count == 0
    assert finite.n_features == h0.n_features


def test_essential_h0_count_cannot_exceed_h0_bars() -> None:
    """Given diagrams where essential_h0_count is one with no H0 bars or two with one H0 bar.
    When PersistenceDiagram is constructed.
    Then ValueError matching "essential_h0_count" is raised.
    """
    with pytest.raises(ValueError, match="essential_h0_count"):
        PersistenceDiagram(
            dim=np.array([1]),
            birth=np.array([0.0]),
            death=np.array([1.0]),
            essential_h0_count=1,
        )
    with pytest.raises(ValueError, match="essential_h0_count"):
        PersistenceDiagram(
            dim=np.array([0]),
            birth=np.array([0.0]),
            death=np.array([1.0]),
            essential_h0_count=2,
        )


def test_raw_infinite_bar_finite_and_for_dimension_metadata() -> None:
    """Given a raw diagram with one finite and one infinite H0 bar and essential count one.
    When for_dimension(0) and finite() are applied.
    Then dimension 0 keeps one essential component while finite() drops it and keeps one
    feature.
    """
    raw = PersistenceDiagram(
        dim=np.array([0, 0], dtype=int),
        birth=np.array([0.0, 0.0]),
        death=np.array([1.0, np.inf]),
        essential_h0_count=1,
    )
    assert raw.for_dimension(0).essential_h0_count == 1
    assert raw.finite().essential_h0_count == 0
    assert raw.finite().n_features == 1


def test_positive_bars_drop_zero_persistence_bars() -> None:
    """Given a diagram with zero-persistence bars and one bar of lifetime 0.5.
    When positive_bars is called with defaults, with min_lifetime 0.5, on an empty diagram,
    and with a negative threshold.
    Then only positive-lifetime bars remain, the 0.5 threshold yields empty, empty input
    yields empty, and a negative threshold raises ValueError matching "min_lifetime".
    """
    diagram = PersistenceDiagram.from_triples([[1, 1.0, 1.0], [1, 0.5, 1.0], [0, 0.0, 0.0]])

    positive = diagram.positive_bars()

    assert positive.n_features == 1
    assert positive.lifetimes().tolist() == pytest.approx([0.5])
    assert diagram.positive_bars(min_lifetime=0.5).is_empty
    assert PersistenceDiagram.empty().positive_bars().is_empty
    with pytest.raises(ValueError, match="min_lifetime"):
        diagram.positive_bars(min_lifetime=-0.1)


def test_zero_persistence_only_diagram_is_empty_after_convention() -> None:
    """Given a diagram containing only zero-persistence bars.
    When constructed and filtered with positive_bars.
    Then the diagram retains two features while positive_bars is empty.
    """
    diagram = PersistenceDiagram.from_triples([[0, 0.0, 0.0], [1, 0.2, 0.2]])

    assert diagram.n_features == 2
    assert diagram.positive_bars().is_empty
