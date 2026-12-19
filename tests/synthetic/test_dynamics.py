"""Tests for synthetic dynamical systems."""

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
    values = periodic_series(n=12, period=4, amplitude=2.0, phase=np.pi / 2)

    assert values.shape == (12,)
    expected = 2.0 * np.sin(2.0 * np.pi * np.arange(12) / 4.0 + np.pi / 2)
    np.testing.assert_allclose(values, expected)
    np.testing.assert_allclose(values[:4], values[4:8], atol=1e-12)


def test_white_noise_is_seeded_and_calibrated() -> None:
    first = white_noise(n=2000, seed=11)
    second = white_noise(n=2000, seed=11)
    other = white_noise(n=2000, seed=12)

    assert first.shape == (2000,)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    assert abs(first.mean()) < 0.1
    assert 0.85 < first.std(ddof=1) < 1.15


def test_ar1_series_recovers_positive_autocorrelation() -> None:
    values = ar1_series(n=5000, phi=0.8, sigma=1.0, seed=4)

    assert values.shape == (5000,)
    np.testing.assert_array_equal(values, ar1_series(n=5000, phi=0.8, sigma=1.0, seed=4))
    lag1 = np.corrcoef(values[:-1], values[1:])[0, 1]
    assert lag1 == pytest.approx(0.8, abs=0.08)
    assert values.std(ddof=1) > 1.0


def test_ar1_rejects_nonstationary_parameter() -> None:
    with pytest.raises(ValueError):
        ar1_series(n=100, phi=1.0)
    with pytest.raises(ValueError):
        ar1_series(n=100, phi=-1.0)


def test_lorenz_attractor_is_deterministic_and_bounded() -> None:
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
    first = rossler_attractor(n=300, dt=0.02, burn_in=1000)
    second = rossler_attractor(n=300, dt=0.02, burn_in=1000)

    assert first.shape == (300, 3)
    np.testing.assert_array_equal(first, second)
    assert np.all(np.isfinite(first))
    assert np.ptp(first, axis=0).min() > 0.1
    assert first[:, 2].min() >= 0.0


def test_dynamics_input_validation() -> None:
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
