"""Deterministic synthetic dynamical systems and noise processes."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def periodic_series(
    n: int = 1000,
    period: float = 50.0,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Return a sampled sine wave with the requested period in samples."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be an integer >= 1")
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError("period must be positive and finite")
    if not (np.isfinite(amplitude) and np.isfinite(phase)):
        raise ValueError("amplitude and phase must be finite")
    t = np.arange(n, dtype=float)
    return amplitude * np.sin(2.0 * np.pi * t / period + phase)


def white_noise(
    n: int = 1000,
    seed: int = 0,
    mean: float = 0.0,
    sigma: float = 1.0,
) -> np.ndarray:
    """Return i.i.d. Gaussian noise."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be an integer >= 1")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be non-negative and finite")
    if not np.isfinite(mean):
        raise ValueError("mean must be finite")
    rng = np.random.default_rng(seed)
    return rng.normal(loc=mean, scale=sigma, size=n)


def ar1_series(
    n: int = 1000,
    phi: float = 0.8,
    sigma: float = 1.0,
    seed: int = 0,
    burn_in: int = 100,
) -> np.ndarray:
    """Simulate a stationary AR(1): ``x_t = phi * x_{t-1} + eps_t``."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be an integer >= 1")
    if not np.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError("phi must satisfy |phi| < 1 for stationarity")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be non-negative and finite")
    if not isinstance(burn_in, (int, np.integer)) or burn_in < 0:
        raise ValueError("burn_in must be an integer >= 0")

    rng = np.random.default_rng(seed)
    innovations = rng.normal(scale=sigma, size=n + burn_in)
    values = np.empty(n + burn_in, dtype=float)
    values[0] = innovations[0]
    for index in range(1, len(values)):
        values[index] = phi * values[index - 1] + innovations[index]
    return values[burn_in:]


def _rk4_integrate(
    derivative: Callable[[np.ndarray], np.ndarray],
    initial_state: tuple[float, float, float],
    *,
    n: int,
    dt: float,
    burn_in: int,
) -> np.ndarray:
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be an integer >= 1")
    if not isinstance(burn_in, (int, np.integer)) or burn_in < 0:
        raise ValueError("burn_in must be an integer >= 0")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive and finite")
    state = np.asarray(initial_state, dtype=float)
    if state.shape != (3,) or not np.all(np.isfinite(state)):
        raise ValueError("initial_state must be a finite 3D point")

    def step(point: np.ndarray) -> np.ndarray:
        k1 = derivative(point)
        k2 = derivative(point + 0.5 * dt * k1)
        k3 = derivative(point + 0.5 * dt * k2)
        k4 = derivative(point + dt * k3)
        return point + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    for _ in range(burn_in):
        state = step(state)
    trajectory = np.empty((n, 3), dtype=float)
    for index in range(n):
        state = step(state)
        trajectory[index] = state
    return trajectory


def lorenz_attractor(
    n: int = 1000,
    dt: float = 0.01,
    burn_in: int = 1000,
    initial_state: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> np.ndarray:
    """Integrate the Lorenz system with fixed-step RK4."""
    if not (np.isfinite(sigma) and np.isfinite(rho) and np.isfinite(beta)):
        raise ValueError("Lorenz parameters must be finite")

    def derivative(point: np.ndarray) -> np.ndarray:
        x, y, z = point
        return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

    return _rk4_integrate(
        derivative,
        initial_state,
        n=n,
        dt=dt,
        burn_in=burn_in,
    )


def rossler_attractor(
    n: int = 1000,
    dt: float = 0.02,
    burn_in: int = 1000,
    initial_state: tuple[float, float, float] = (1.0, 1.0, 0.0),
    a: float = 0.2,
    b: float = 0.2,
    c: float = 5.7,
) -> np.ndarray:
    """Integrate the Rossler system with fixed-step RK4."""
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
        raise ValueError("Rossler parameters must be finite")

    def derivative(point: np.ndarray) -> np.ndarray:
        x, y, z = point
        return np.array([-y - z, x + a * y, b + z * (x - c)])

    return _rk4_integrate(
        derivative,
        initial_state,
        n=n,
        dt=dt,
        burn_in=burn_in,
    )
