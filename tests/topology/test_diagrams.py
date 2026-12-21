"""Tests for the persistence diagram data contract."""

from __future__ import annotations

import numpy as np
import pytest

from tda_engine.topology.diagrams import PersistenceDiagram


def test_empty_diagram_is_valid_and_zero_sized() -> None:
    diagram = PersistenceDiagram.empty()

    assert diagram.is_empty
    assert diagram.n_features == 0
    np.testing.assert_array_equal(diagram.lifetimes(), np.array([]))
    assert diagram.essential_h0_count == 0
    assert diagram.truncated is False


def test_from_triples_sorts_and_validates() -> None:
    diagram = PersistenceDiagram.from_triples(
        [[1, 0.5, 1.2], [0, 0.0, 1.0], [1, 0.2, 0.7], [0, 0.0, 0.2]]
    )

    assert diagram.n_features == 4
    assert diagram.dim.tolist() == [0, 0, 1, 1]
    assert diagram.birth.tolist() == [0.0, 0.0, 0.2, 0.5]
    assert diagram.death.tolist() == [0.2, 1.0, 0.7, 1.2]


def test_for_dimension_selects_requested_homology() -> None:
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
    with pytest.raises(ValueError):
        PersistenceDiagram(
            dim=np.array([0, 1]),
            birth=np.array([0.0]),
            death=np.array([1.0, 2.0]),
        )


def test_from_triples_rejects_non_integer_dimension() -> None:
    with pytest.raises(ValueError, match="integer"):
        PersistenceDiagram.from_triples([[0.7, 0.0, 1.0]])


def test_essential_h0_count_invariants_on_backend_diagram() -> None:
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
    diagram = PersistenceDiagram.from_triples([[1, 1.0, 1.0], [1, 0.5, 1.0], [0, 0.0, 0.0]])

    positive = diagram.positive_bars()

    assert positive.n_features == 1
    assert positive.lifetimes().tolist() == pytest.approx([0.5])
    assert diagram.positive_bars(min_lifetime=0.5).is_empty
    assert PersistenceDiagram.empty().positive_bars().is_empty
    with pytest.raises(ValueError, match="min_lifetime"):
        diagram.positive_bars(min_lifetime=-0.1)


def test_zero_persistence_only_diagram_is_empty_after_convention() -> None:
    diagram = PersistenceDiagram.from_triples([[0, 0.0, 0.0], [1, 0.2, 0.2]])

    assert diagram.n_features == 2
    assert diagram.positive_bars().is_empty
