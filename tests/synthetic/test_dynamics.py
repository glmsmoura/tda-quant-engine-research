"""Feature: Synthetic dynamical system generators.

Tests for synthetic dynamical systems.
"""

from __future__ import annotations

import numpy as np
import pytest

from tda_engine.synthetic.dynamics import (
    ar1_series,
    lorenz_attractor,
    periodic_series,
    rossler_attractor,
    white_noise,
)


def test_periodic_series_matches_sine_definition() -> None:
    """Given periodic_series with n=12, period=4, amplitude=2.0, and phase pi/2.
    When the series is generated.
    Then it has shape (12,), matches the sine formula, and repeats with period 4.
    """
    values = periodic_series(n=12, period=4, amplitude=2.0, phase=np.pi / 2)

    assert values.shape == (12,)
    expected = 2.0 * np.sin(2.0 * np.pi * np.arange(12) / 4.0 + np.pi / 2)
    np.testing.assert_allclose(values, expected)
    np.testing.assert_allclose(values[:4], values[4:8], atol=1e-12)


def test_white_noise_is_seeded_and_calibrated() -> None:
    """Given white_noise calls with n=2000 and seeds 11, 11, and 12.
    When the series are generated.
    Then matching seeds are identical, different seeds differ, and the sample has near-zero
    mean and unit-scale standard deviation.
    """
    first = white_noise(n=2000, seed=11)
    second = white_noise(n=2000, seed=11)
    other = white_noise(n=2000, seed=12)

    assert first.shape == (2000,)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    assert abs(first.mean()) < 0.1
    assert 0.85 < first.std(ddof=1) < 1.15


def test_ar1_series_recovers_positive_autocorrelation() -> None:
    """Given ar1_series with n=5000, phi=0.8, sigma=1.0, and seed=4.
    When the series is generated twice.
    Then it has shape (5000,), is reproducible, shows lag-1 correlation near 0.8 within
    0.08, and has standard deviation above 1.0.
    """
    values = ar1_series(n=5000, phi=0.8, sigma=1.0, seed=4)

    assert values.shape == (5000,)
    np.testing.assert_array_equal(values, ar1_series(n=5000, phi=0.8, sigma=1.0, seed=4))
    lag1 = np.corrcoef(values[:-1], values[1:])[0, 1]
    assert lag1 == pytest.approx(0.8, abs=0.08)
    assert values.std(ddof=1) > 1.0


def test_ar1_rejects_nonstationary_parameter() -> None:
    """Given ar1_series with phi equal to 1.0 or -1.0.
    When the series is requested.
    Then ValueError is raised for each nonstationary parameter.
    """
    with pytest.raises(ValueError):
        ar1_series(n=100, phi=1.0)
    with pytest.raises(ValueError):
        ar1_series(n=100, phi=-1.0)


def test_lorenz_attractor_is_deterministic_and_bounded() -> None:
    """Given lorenz_attractor with n=300, dt=0.01, and burn_in=1000.
    When the attractor is generated twice.
    Then both runs are identical, shape (300, 3), finite, nonconstant per axis, nonnegative
    in z, and bounded in x and y.
    """
    first = lorenz_attractor(n=300, dt=0.01, burn_in=1000)
    second = lorenz_attractor(n=300, dt=0.01, burn_in=1000)

    assert first.shape == (300, 3)
    np.testing.assert_array_equal(first, second)
    assert np.all(np.isfinite(first))
    assert np.ptp(first, axis=0).min() > 1.0
    assert np.all(first[:, 2] >= 0.0)
    assert np.max(np.abs(first[:, 0])) < 30.0
    assert np.max(np.abs(first[:, 1])) < 40.0


def test_rossler_attractor_is_deterministic_and_nonconstant() -> None:
    """Given rossler_attractor with n=300, dt=0.02, and burn_in=1000.
    When the attractor is generated twice.
    Then both runs are identical, shape (300, 3), finite, nonconstant per axis, and
    nonnegative in z.
    """
    first = rossler_attractor(n=300, dt=0.02, burn_in=1000)
    second = rossler_attractor(n=300, dt=0.02, burn_in=1000)

    assert first.shape == (300, 3)
    np.testing.assert_array_equal(first, second)
    assert np.all(np.isfinite(first))
    assert np.ptp(first, axis=0).min() > 0.1
    assert first[:, 2].min() >= 0.0


def test_dynamics_input_validation() -> None:
    """Given invalid dynamics parameters such as zero period, zero sample count, negative
    sigma, zero dt, or negative burn_in.
    When the generator is called.
    Then ValueError is raised for each invalid argument.
    """
    with pytest.raises(ValueError):
        periodic_series(n=10, period=0)
    with pytest.raises(ValueError):
        white_noise(n=0)
    with pytest.raises(ValueError):
        white_noise(n=10, sigma=-1.0)
    with pytest.raises(ValueError):
        lorenz_attractor(n=10, dt=0.0)
    with pytest.raises(ValueError):
        rossler_attractor(n=10, burn_in=-1)
