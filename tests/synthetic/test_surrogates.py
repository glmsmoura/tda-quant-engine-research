"""Tests for synthetic surrogates and bootstrap helpers."""

from __future__ import annotations

import numpy as np
import pytest

from tda_engine.synthetic.surrogates import (
    IAAFTResult,
    garch_t_returns,
    iaaft_surrogate,
    moving_block_bootstrap,
    phase_randomized_surrogate,
)

GARCH_CALIBRATION_N = 20000
GARCH_CALIBRATION_SEED = 2
GARCH_CALIBRATION_OMEGA = 1e-6
GARCH_CALIBRATION_ALPHA = 0.10
GARCH_CALIBRATION_BETA = 0.75
GARCH_CALIBRATION_EXPECTED_VARIANCE = GARCH_CALIBRATION_OMEGA / (
    1.0 - GARCH_CALIBRATION_ALPHA - GARCH_CALIBRATION_BETA
)
# Effective-sample bound for phi = alpha + beta = 0.85 and standardized t5:
# relative variance SE ~sqrt(8 / (n * (1 - phi) / (1 + phi))) ~ 0.07, so 0.30
# is roughly a 4-SE band for the fixed calibration seeds.
GARCH_VARIANCE_REL_BOUND = 0.30
GARCH_MEAN_BOUND = 4.0 * np.sqrt(GARCH_CALIBRATION_EXPECTED_VARIANCE / GARCH_CALIBRATION_N)


def _ar1_values(n: int = 600, phi: float = 0.75, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    innovations = rng.normal(size=n)
    values = np.empty(n, dtype=float)
    values[0] = innovations[0]
    for index in range(1, n):
        values[index] = phi * values[index - 1] + innovations[index]
    return values


def _acf(values: np.ndarray, max_lag: int = 10) -> np.ndarray:
    centered = values - values.mean()
    variance = float(np.dot(centered, centered))
    return np.array(
        [float(np.dot(centered[:-lag], centered[lag:]) / variance) for lag in range(1, max_lag + 1)]
    )


def _circular_acf(values: np.ndarray, max_lag: int = 5) -> np.ndarray:
    centered = values - values.mean()
    variance = float(np.dot(centered, centered))
    return np.array(
        [
            float(np.dot(centered, np.roll(centered, -lag)) / variance)
            for lag in range(1, max_lag + 1)
        ]
    )


def test_phase_randomized_surrogate_preserves_power_spectrum_and_is_seeded() -> None:
    series = _ar1_values()
    first = phase_randomized_surrogate(series, seed=21)
    second = phase_randomized_surrogate(series, seed=21)
    other = phase_randomized_surrogate(series, seed=22)

    assert first.shape == series.shape
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    np.testing.assert_allclose(np.abs(np.fft.rfft(first)), np.abs(np.fft.rfft(series)), atol=1e-10)
    assert first.mean() == pytest.approx(series.mean(), abs=1e-10)
    assert not np.array_equal(first, series)


@pytest.mark.parametrize("n", [101, 120])
def test_phase_randomized_surrogate_preserves_autocorrelation_for_odd_and_even_lengths(
    n: int,
) -> None:
    series = _ar1_values(n=n)
    result = phase_randomized_surrogate(series, seed=21)

    assert result.shape == series.shape
    assert np.isfinite(result).all()
    np.testing.assert_allclose(np.abs(np.fft.rfft(result)), np.abs(np.fft.rfft(series)), atol=1e-10)
    np.testing.assert_allclose(_circular_acf(result), _circular_acf(series), atol=1e-10)
    np.testing.assert_allclose(_acf(result), _acf(series), atol=0.08)
    assert result.mean() == pytest.approx(series.mean(), abs=1e-10)
    assert not np.array_equal(result, series)


def test_phase_randomized_surrogate_handles_short_odd_series() -> None:
    series = np.array([1.0, 2.0, 4.0])
    result = phase_randomized_surrogate(series, seed=4)

    assert result.shape == series.shape
    assert np.isfinite(result).all()
    np.testing.assert_allclose(np.abs(np.fft.rfft(result)), np.abs(np.fft.rfft(series)), atol=1e-10)
    assert result.mean() == pytest.approx(series.mean(), abs=1e-10)


def test_phase_randomized_surrogate_keeps_constant_series_unchanged() -> None:
    constant = np.full(16, 0.25)
    result = phase_randomized_surrogate(constant, seed=1)

    np.testing.assert_allclose(result, constant, atol=1e-12)


def test_phase_randomized_surrogate_validates_input() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        phase_randomized_surrogate(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="at least 3"):
        phase_randomized_surrogate(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        phase_randomized_surrogate(np.array([1.0, np.nan, 2.0]))


def test_iaaft_surrogate_preserves_marginal_and_converges_with_both_criteria() -> None:
    series = _ar1_values()
    result = iaaft_surrogate(series, seed=17, max_iter=200, tol=1e-6, spectrum_tol=0.02)
    repeated = iaaft_surrogate(series, seed=17, max_iter=200, tol=1e-6, spectrum_tol=0.02)

    assert isinstance(result, IAAFTResult)
    assert result.values.shape == series.shape
    assert np.isfinite(result.values).all()
    assert 1 <= result.iterations <= 200
    assert np.isfinite(result.spectrum_error)
    assert np.isfinite(result.final_change)
    assert result.final_change <= 1e-6
    assert result.spectrum_error <= 0.02
    assert result.converged is True
    assert result.converged == (result.final_change <= 1e-6 and result.spectrum_error <= 0.02)
    np.testing.assert_array_equal(result.values, repeated.values)
    np.testing.assert_allclose(np.sort(result.values), np.sort(series), atol=0.0)
    np.testing.assert_allclose(_acf(result.values), _acf(series), atol=0.08)
    assert not np.array_equal(result.values, series)


def test_iaaft_surrogate_reports_non_convergence_when_max_iter_is_insufficient() -> None:
    series = _ar1_values(n=120)
    result = iaaft_surrogate(series, seed=3, max_iter=1, tol=0.0)

    assert result.iterations == 1
    assert result.converged is False
    assert result.final_change > 0.0
    assert np.isfinite(result.spectrum_error)
    assert result.converged == (result.final_change <= 0.0 and result.spectrum_error <= 0.02)
    np.testing.assert_allclose(np.sort(result.values), np.sort(series), atol=0.0)


def test_iaaft_surrogate_requires_spectral_tolerance_after_rank_stabilizes() -> None:
    series = _ar1_values()
    result = iaaft_surrogate(series, seed=17, max_iter=200, tol=1e-6, spectrum_tol=1e-4)

    assert 1 <= result.iterations <= 200
    assert result.final_change <= 1e-6
    assert result.spectrum_error > 1e-4
    assert result.converged is False
    assert result.converged == (result.final_change <= 1e-6 and result.spectrum_error <= 1e-4)


def test_iaaft_surrogate_handles_constant_zero_and_tied_series() -> None:
    constant = np.full(12, 0.5)
    constant_result = iaaft_surrogate(constant, seed=5)
    assert constant_result.iterations == 0
    assert constant_result.converged is True
    assert constant_result.spectrum_error == 0.0
    assert constant_result.final_change == 0.0
    np.testing.assert_array_equal(constant_result.values, constant)

    zeros = np.zeros(8)
    zero_result = iaaft_surrogate(zeros, seed=5)
    assert zero_result.converged is True
    assert zero_result.spectrum_error == 0.0
    np.testing.assert_array_equal(zero_result.values, zeros)

    ties = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0])
    tied_result = iaaft_surrogate(ties, seed=7, max_iter=50, tol=1e-6, spectrum_tol=0.02)
    assert 0 <= tied_result.iterations <= 50
    assert np.isfinite(tied_result.spectrum_error)
    assert np.isfinite(tied_result.final_change)
    assert tied_result.converged == (
        tied_result.final_change <= 1e-6 and tied_result.spectrum_error <= 0.02
    )
    np.testing.assert_array_equal(np.sort(tied_result.values), np.sort(ties))
    assert np.isfinite(tied_result.values).all()


def test_iaaft_surrogate_validates_input() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        iaaft_surrogate(np.zeros((3, 4)))
    with pytest.raises(ValueError, match="at least 4"):
        iaaft_surrogate(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="finite"):
        iaaft_surrogate(np.array([1.0, 2.0, np.inf, 3.0]))
    with pytest.raises(ValueError, match="max_iter"):
        iaaft_surrogate(np.arange(10.0), max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        iaaft_surrogate(np.arange(10.0), tol=-1.0)
    with pytest.raises(ValueError, match="spectrum_tol"):
        iaaft_surrogate(np.arange(10.0), spectrum_tol=-0.01)
    with pytest.raises(ValueError, match="spectrum_tol"):
        iaaft_surrogate(np.arange(10.0), spectrum_tol=np.nan)


def test_moving_block_bootstrap_preserves_length_and_values() -> None:
    series = np.arange(50, dtype=float)
    for block_length in (20, 41):
        first = moving_block_bootstrap(series, block_length=block_length, seed=31)
        second = moving_block_bootstrap(series, block_length=block_length, seed=31)
        other = moving_block_bootstrap(series, block_length=block_length, seed=32)

        assert first.shape == series.shape
        np.testing.assert_array_equal(first, second)
        assert not np.array_equal(first, other)
        assert set(np.unique(first)).issubset(set(series))

    fixed = moving_block_bootstrap(series, block_length=50, seed=31)
    np.testing.assert_array_equal(fixed, series)
    single_block = moving_block_bootstrap(series, block_length=50, n_samples=100, seed=5)
    np.testing.assert_array_equal(single_block, np.tile(series, 2))
    for lag_block in (20, 60):
        sample = moving_block_bootstrap(np.arange(200.0), block_length=lag_block, seed=2)
        assert sample.shape == (200,)


def test_moving_block_bootstrap_preserves_short_range_dependence() -> None:
    series = _ar1_values(n=4000, phi=0.8, seed=8)
    original_lag1 = _lag_one_autocorrelation(series)
    for block_length in (20, 60):
        sample = moving_block_bootstrap(series, block_length=block_length, seed=5)
        sample_lag1 = _lag_one_autocorrelation(sample)
        assert sample.shape == series.shape
        assert not np.array_equal(sample, series)
        assert sample_lag1 > 0.6
        assert abs(sample_lag1 - original_lag1) < 0.15


def _lag_one_autocorrelation(values: np.ndarray) -> float:
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


def test_moving_block_bootstrap_handles_constant_series_and_long_samples() -> None:
    constant = np.full(10, 3.0)
    result = moving_block_bootstrap(constant, block_length=4, seed=1)
    np.testing.assert_array_equal(result, constant)

    long_sample = moving_block_bootstrap(np.arange(5.0), block_length=2, n_samples=13, seed=2)
    assert long_sample.shape == (13,)
    assert set(np.unique(long_sample)).issubset(set(np.arange(5.0)))


def test_moving_block_bootstrap_validates_input() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        moving_block_bootstrap(np.zeros((2, 3)), block_length=1)
    with pytest.raises(ValueError, match="at least 2"):
        moving_block_bootstrap(np.array([1.0]), block_length=1)
    with pytest.raises(ValueError, match="finite"):
        moving_block_bootstrap(np.array([1.0, np.nan]), block_length=1)
    with pytest.raises(ValueError, match="block_length"):
        moving_block_bootstrap(np.arange(10.0), block_length=0)
    with pytest.raises(ValueError, match="block_length"):
        moving_block_bootstrap(np.arange(10.0), block_length=11)
    with pytest.raises(ValueError, match="n_samples"):
        moving_block_bootstrap(np.arange(10.0), block_length=2, n_samples=0)
    with pytest.raises(ValueError, match="n_samples"):
        moving_block_bootstrap(np.arange(10.0), block_length=2, n_samples=-1)


def test_garch_t_returns_is_seeded_finite_and_volatility_clustered() -> None:
    first = garch_t_returns(n=3000, seed=4)
    second = garch_t_returns(n=3000, seed=4)

    assert first.shape == (3000,)
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    squared = first**2
    corr = float(np.corrcoef(squared[:-1], squared[1:])[0, 1])
    assert corr > 0.1
    assert np.std(first) > 0.0


def test_garch_t_returns_matches_unconditional_variance_for_zero_burn_in() -> None:
    n = GARCH_CALIBRATION_N
    omega = GARCH_CALIBRATION_OMEGA
    alpha = GARCH_CALIBRATION_ALPHA
    beta = GARCH_CALIBRATION_BETA
    seed = GARCH_CALIBRATION_SEED
    expected_variance = GARCH_CALIBRATION_EXPECTED_VARIANCE
    returns = garch_t_returns(
        n,
        omega=omega,
        alpha=alpha,
        beta=beta,
        seed=seed,
        burn_in=0,
    )
    repeated = garch_t_returns(
        n,
        omega=omega,
        alpha=alpha,
        beta=beta,
        seed=seed,
        burn_in=0,
    )
    burned = garch_t_returns(
        n,
        omega=omega,
        alpha=alpha,
        beta=beta,
        seed=seed,
        burn_in=50,
    )

    assert returns.shape == (n,)
    assert np.isfinite(returns).all()
    np.testing.assert_array_equal(returns, repeated)
    assert burned.shape == (n,)
    assert np.isfinite(burned).all()
    assert not np.array_equal(returns, burned)

    sample_variance = float(np.var(returns, ddof=1))
    variance_ratio = sample_variance / expected_variance
    assert abs(variance_ratio - 1.0) <= GARCH_VARIANCE_REL_BOUND, (
        f"variance ratio={variance_ratio:.4f}, bound={GARCH_VARIANCE_REL_BOUND:.4f}"
    )
    mean_bound = GARCH_MEAN_BOUND
    assert abs(returns.mean()) <= mean_bound, (
        f"GARCH mean={float(returns.mean()):.6f}, bound={mean_bound:.6f}"
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 0}, "n must be"),
        ({"n": 10, "omega": 0.0}, "omega"),
        ({"n": 10, "alpha": -0.1}, "alpha"),
        ({"n": 10, "beta": -0.1}, "beta"),
        ({"n": 10, "alpha": 0.4, "beta": 0.7}, "alpha \\+ beta"),
        ({"n": 10, "nu": 2.0}, "nu"),
        ({"n": 10, "mu": np.inf}, "mu"),
        ({"n": 10, "burn_in": -1}, "burn_in"),
    ],
)
def test_garch_t_returns_validates_parameters(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        garch_t_returns(**kwargs)  # type: ignore[arg-type]
