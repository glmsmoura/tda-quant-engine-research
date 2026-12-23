"""Surrogate-data generators and GARCH(1,1)-t return simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _validate_series(
    values: np.ndarray | list[float],
    *,
    min_length: int,
    name: str = "series",
) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if len(array) < min_length:
        raise ValueError(f"{name} must contain at least {min_length} observations")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def phase_randomized_surrogate(
    values: np.ndarray | list[float],
    *,
    seed: int = 0,
) -> np.ndarray:
    """Return a phase-randomized surrogate preserving the power spectrum.

    Fourier amplitudes are preserved while phases of non-zero interior
    frequencies are replaced with independent uniform draws in ``[0, 2*pi)``.
    The DC and Nyquist bins remain real, so the mean is preserved and the
    inverse transform is real. At least three observations are required so an
    interior frequency exists for non-constant series; constant series are
    returned unchanged because they have no non-zero interior frequencies.
    """
    series = _validate_series(values, min_length=3)
    spectrum = np.fft.rfft(series)
    magnitudes = np.abs(spectrum)
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(spectrum))
    randomized = magnitudes * np.exp(1j * phases)
    randomized[0] = spectrum[0]
    if len(series) % 2 == 0:
        randomized[-1] = spectrum[-1]
    return np.asarray(np.fft.irfft(randomized, n=len(series)), dtype=float)


@dataclass(frozen=True)
class IAAFTResult:
    """Outcome of an iterated amplitude-adjusted Fourier transform run.

    Attributes:
        values: Rank-mapped surrogate with the exact target sorted marginal.
        iterations: Refinement iterations performed (0 for constant inputs).
        converged: True only when both ``final_change <= tol`` and
            ``spectrum_error <= spectrum_tol`` at termination.
        spectrum_error: Relative L2 error between the amplitude spectra of
            ``values`` and the input over all ``n // 2 + 1`` real-FFT bins,
            ``|| |rfft(values)| - |rfft(input)| ||_2 /
            || |rfft(input)| ||_2``. It is ``0.0`` when the target amplitude
            spectrum has zero norm (the all-zero series).
        final_change: Maximum absolute change between successive rank-mapped
            iterates at termination, or ``0.0`` for constant inputs.
    """

    values: np.ndarray
    iterations: int
    converged: bool
    spectrum_error: float
    final_change: float


def _relative_spectrum_error(values: np.ndarray, target_magnitude: np.ndarray) -> float:
    magnitudes = np.abs(np.fft.rfft(values))
    denominator = float(np.linalg.norm(target_magnitude))
    difference = float(np.linalg.norm(magnitudes - target_magnitude))
    if denominator == 0.0:
        return 0.0
    return difference / denominator


def iaaft_surrogate(
    values: np.ndarray | list[float],
    *,
    seed: int = 0,
    max_iter: int = 200,
    tol: float = 1e-6,
    spectrum_tol: float = 0.02,
) -> IAAFTResult:
    """Return an IAAFT surrogate preserving marginal and approximately ACF.

    Each iteration imposes the target Fourier amplitudes, then rank-maps the
    result back to the target sorted values so the marginal distribution is
    exact. Convergence requires *both* the rank-map iterate to change by at
    most ``tol`` in maximum absolute value and the returned rank-mapped
    surrogate to have relative amplitude-spectrum error at most
    ``spectrum_tol`` (see :class:`IAAFTResult`). A run stops when both hold, at
    ``max_iter``, or when an exact rank-map fixed point is reached before the
    spectral tolerance is met; the latter reports ``converged=False``.
    Constant inputs return immediately with zero iterations.
    """
    series = _validate_series(values, min_length=4)
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be an integer >= 1")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tol must be non-negative and finite")
    if not np.isfinite(spectrum_tol) or spectrum_tol < 0.0:
        raise ValueError("spectrum_tol must be non-negative and finite")

    target_spectrum = np.fft.rfft(series)
    target_magnitude = np.abs(target_spectrum)
    target_sorted = np.sort(series)
    if float(np.ptp(series)) == 0.0:
        return IAAFTResult(
            values=series.copy(),
            iterations=0,
            converged=True,
            spectrum_error=0.0,
            final_change=0.0,
        )

    rng = np.random.default_rng(seed)
    current = rng.permutation(series)
    converged = False
    iterations = 0
    final_change = float("inf")

    for iteration in range(1, int(max_iter) + 1):
        iterations = iteration
        spectrum = np.fft.rfft(current)
        candidate_spectrum = np.zeros_like(spectrum)
        nonzero = np.abs(spectrum) > 0.0
        candidate_spectrum[nonzero] = (
            target_magnitude[nonzero] * spectrum[nonzero] / np.abs(spectrum[nonzero])
        )
        candidate_spectrum[0] = target_spectrum[0]
        if len(series) % 2 == 0:
            candidate_spectrum[-1] = target_spectrum[-1]
        candidate = np.asarray(np.fft.irfft(candidate_spectrum, n=len(series)), dtype=float)
        order = np.argsort(candidate, kind="mergesort")
        next_values = np.empty_like(candidate)
        next_values[order] = target_sorted
        final_change = float(np.max(np.abs(next_values - current)))
        current = next_values
        spectrum_error = _relative_spectrum_error(current, target_magnitude)
        if final_change <= tol and spectrum_error <= spectrum_tol:
            converged = True
            break
        if final_change == 0.0:
            break

    final_spectrum_error = _relative_spectrum_error(current, target_magnitude)
    return IAAFTResult(
        values=current,
        iterations=iterations,
        converged=converged,
        spectrum_error=final_spectrum_error,
        final_change=final_change,
    )


def moving_block_bootstrap(
    values: np.ndarray | list[float],
    *,
    block_length: int = 20,
    n_samples: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Resample a series with overlapping moving blocks of fixed length.

    Starting positions are drawn uniformly from ``0..n - block_length`` with
    replacement and concatenated until ``n_samples`` (default ``len(values)``)
    observations are produced. No circular wrapping is used.
    """
    series = _validate_series(values, min_length=2)
    if not isinstance(block_length, (int, np.integer)) or block_length < 1:
        raise ValueError("block_length must be an integer >= 1")
    if block_length > len(series):
        raise ValueError("block_length must not exceed the series length")
    length = len(series) if n_samples is None else n_samples
    if not isinstance(length, (int, np.integer)) or length < 1:
        raise ValueError("n_samples must be an integer >= 1")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(length / int(block_length)))
    max_start = len(series) - int(block_length)
    starts = rng.integers(0, max_start + 1, size=n_blocks)
    blocks = [series[start : start + int(block_length)] for start in starts]
    return np.concatenate(blocks)[: int(length)]


def garch_t_returns(
    n: int,
    *,
    omega: float = 2e-6,
    alpha: float = 0.08,
    beta: float = 0.90,
    nu: float = 5.0,
    mu: float = 0.0,
    seed: int = 0,
    burn_in: int = 500,
) -> np.ndarray:
    """Simulate GARCH(1,1) log returns with standardized Student-t shocks.

    The variance recursion starts at the stationary value
    ``omega / (1 - alpha - beta)`` and runs for ``burn_in`` discarded
    observations before returning ``n`` returns. The default parameters match
    :func:`tda_engine.synthetic.market.garch_t_market`. Standardized
    Student-t innovations have unit variance for ``nu > 2``.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be an integer >= 1")
    if not np.isfinite(omega) or omega <= 0.0:
        raise ValueError("omega must be positive and finite")
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be non-negative and finite")
    if not np.isfinite(beta) or beta < 0.0:
        raise ValueError("beta must be non-negative and finite")
    if alpha + beta >= 1.0:
        raise ValueError("alpha + beta must be strictly less than 1")
    if not np.isfinite(nu) or nu <= 2.0:
        raise ValueError("nu must be greater than 2 and finite")
    if not np.isfinite(mu):
        raise ValueError("mu must be finite")
    if not isinstance(burn_in, (int, np.integer)) or burn_in < 0:
        raise ValueError("burn_in must be an integer >= 0")

    rng = np.random.default_rng(seed)
    total = int(n) + int(burn_in)
    innovations = rng.standard_t(df=nu, size=total) * np.sqrt((nu - 2.0) / nu)
    unconditional_variance = omega / (1.0 - alpha - beta)
    variance = unconditional_variance
    returns = np.empty(total, dtype=float)
    for index in range(total):
        returns[index] = mu + np.sqrt(variance) * innovations[index]
        variance = omega + alpha * (returns[index] - mu) ** 2 + beta * variance
    return returns[int(burn_in) :]
