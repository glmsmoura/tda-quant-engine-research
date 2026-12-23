"""Feature: Secondary-tier persistence image vectorization.

Validates fixed-grid persistence image shape, non-negativity, determinism,
weighting, empty/degenerate behavior, and parameter validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from tda_engine.synthetic.manifolds import unit_square
from tda_engine.topology.backend import compute_persistence
from tda_engine.topology.diagrams import PersistenceDiagram
from tda_engine.topology.persistence_images import (
    PERSISTENCE_IMAGE_TIER,
    persistence_image,
)


@pytest.mark.secondary
def test_persistence_image_is_finite_nonnegative_deterministic_and_fixed_shape() -> None:
    """Given a square H1 diagram and an explicit 8x8 image grid.
    When the persistence image is computed twice.
    Then the result has shape (8, 8), contains finite non-negative values with
    positive mass, and is bit-identical across runs.
    """
    diagram = compute_persistence(unit_square(), maxdim=1)[1]

    first = persistence_image(
        diagram,
        resolution=8,
        sigma=0.2,
        x_range=(0.0, 2.0),
        y_range=(0.0, 1.0),
    )
    second = persistence_image(
        diagram,
        resolution=8,
        sigma=0.2,
        x_range=(0.0, 2.0),
        y_range=(0.0, 1.0),
    )

    assert PERSISTENCE_IMAGE_TIER == "secondary"
    assert first.shape == (8, 8)
    assert np.all(np.isfinite(first))
    assert np.all(first >= 0.0)
    assert np.sum(first) > 0.0
    np.testing.assert_array_equal(first, second)


@pytest.mark.secondary
def test_persistence_image_returns_finite_zeros_for_empty_and_zero_bar_inputs() -> None:
    """Given an empty diagram and a zero-persistence-only diagram.
    When their persistence images are computed.
    Then both images are finite zero arrays of the configured shape.
    """
    zero_only = PersistenceDiagram.from_triples([[1, 0.5, 0.5]])
    empty = PersistenceDiagram.empty()

    for diagram in (empty, zero_only):
        image = persistence_image(diagram, resolution=6, sigma=0.1)
        assert image.shape == (6, 6)
        assert np.all(np.isfinite(image))
        np.testing.assert_array_equal(image, np.zeros((6, 6)))


@pytest.mark.secondary
def test_persistence_image_linear_weighting_scales_constant_weighting() -> None:
    """Given one H1 bar with lifetime 0.5 on an explicit grid.
    When linear and constant weighted persistence images are computed.
    Then the linear image equals 0.5 times the constant image.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 0.5]])
    kwargs = {
        "resolution": 7,
        "sigma": 0.1,
        "x_range": (0.0, 1.0),
        "y_range": (0.0, 1.0),
    }

    linear = persistence_image(diagram, weighting="linear", **kwargs)
    constant = persistence_image(diagram, weighting="constant", **kwargs)

    np.testing.assert_allclose(linear, 0.5 * constant, atol=1e-12)
    assert np.sum(constant) > 0.0


@pytest.mark.secondary
def test_persistence_image_out_of_range_bar_contributes_only_gaussian_tails() -> None:
    """Given a bar outside the configured fixed image ranges.
    When its persistence image is computed twice without rescaling the grid.
    Then the output has the configured shape, is finite, non-negative,
    deterministic, and keeps the Gaussian tail mass without raising.
    """
    diagram = PersistenceDiagram.from_triples([[1, 1.25, 2.5]])
    kwargs = {
        "resolution": 6,
        "sigma": 0.5,
        "weighting": "constant",
        "x_range": (0.0, 1.0),
        "y_range": (0.0, 1.0),
    }

    first = persistence_image(diagram, **kwargs)
    second = persistence_image(diagram, **kwargs)

    assert first.shape == (6, 6)
    assert np.all(np.isfinite(first))
    assert np.all(first >= 0.0)
    assert np.sum(first) > 0.0
    np.testing.assert_array_equal(first, second)


@pytest.mark.secondary
def test_persistence_image_rejects_invalid_parameters_and_input_types() -> None:
    """Given invalid resolution, sigma, weighting, ranges, or non-diagram
    input.
    When persistence_image is called.
    Then ValueError or TypeError is raised with a parameter-specific message.
    """
    diagram = PersistenceDiagram.from_triples([[1, 0.0, 1.0]])

    for resolution in (0, 1, 2.5, True):
        with pytest.raises(ValueError, match="resolution"):
            persistence_image(diagram, resolution=resolution)  # type: ignore[arg-type]
    for sigma in (0.0, -0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="sigma"):
            persistence_image(diagram, sigma=sigma)
    with pytest.raises(ValueError, match="weighting"):
        persistence_image(diagram, weighting="sqrt")
    with pytest.raises(ValueError, match="x_range"):
        persistence_image(diagram, x_range=(1.0, 1.0))
    with pytest.raises(ValueError, match="y_range"):
        persistence_image(diagram, y_range=(0.0, np.inf))
    with pytest.raises(TypeError, match="PersistenceDiagram"):
        persistence_image(object())  # type: ignore[arg-type]
