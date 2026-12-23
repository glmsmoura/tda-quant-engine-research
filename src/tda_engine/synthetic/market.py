"""Synthetic market-like return generators with forward-drawdown labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tda_engine.data.labels import make_drawdown_labels
from tda_engine.synthetic.surrogates import garch_t_returns


@dataclass(frozen=True)
class MarketSimulation:
    """Deterministic synthetic price, return, label and optional regime series.

    ``regime`` exposes generator-specific latent states where applicable;
    ``crash_mask`` marks scheduled crash sessions for the topology-planted
    generator and is ``None`` for generators without a crash schedule.
    """

    prices: pd.Series
    returns: pd.Series
    labels: pd.Series
    regime: pd.Series | None = None
    crash_mask: pd.Series | None = None


def _validate_market_args(
    n: int,
    *,
    start_price: float,
    horizon: int,
    threshold: float,
) -> None:
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be an integer >= 1")
    if not np.isfinite(start_price) or start_price <= 0.0:
        raise ValueError("start_price must be positive and finite")
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not np.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("threshold must lie in (0, 1)")


def _build_simulation(
    log_returns: np.ndarray,
    *,
    start_price: float,
    horizon: int,
    threshold: float,
    regime: np.ndarray | None = None,
    crash_mask: np.ndarray | None = None,
) -> MarketSimulation:
    dates = pd.bdate_range("2000-01-03", periods=len(log_returns))
    returns = pd.Series(log_returns, index=dates, name="return")
    prices = pd.Series(
        start_price * np.exp(np.cumsum(log_returns)),
        index=dates,
        name="price",
    )
    labels = make_drawdown_labels(prices, horizon=horizon, threshold=threshold)
    labels.name = "label"
    regime_series = (
        None if regime is None else pd.Series(regime.astype("int8"), index=dates, name="regime")
    )
    crash_series = (
        None
        if crash_mask is None
        else pd.Series(crash_mask.astype(bool), index=dates, name="crash_mask")
    )
    return MarketSimulation(
        prices=prices,
        returns=returns,
        labels=labels,
        regime=regime_series,
        crash_mask=crash_series,
    )


def iid_market(
    n: int = 1000,
    *,
    distribution: str = "gaussian",
    sigma: float = 0.01,
    df: float = 5.0,
    seed: int = 0,
    start_price: float = 100.0,
    horizon: int = 20,
    threshold: float = 0.07,
) -> MarketSimulation:
    """Simulate an iid Gaussian or standardized Student-t market null (N0).

    ``df`` is only used and validated when ``distribution='student_t'``; it is
    ignored for the Gaussian null.
    """
    _validate_market_args(n, start_price=start_price, horizon=horizon, threshold=threshold)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be positive and finite")
    if distribution not in {"gaussian", "student_t"}:
        raise ValueError("distribution must be 'gaussian' or 'student_t'")
    if distribution == "student_t" and (not np.isfinite(df) or df <= 2.0):
        raise ValueError("df must be greater than 2 and finite")

    rng = np.random.default_rng(seed)
    if distribution == "gaussian":
        innovations = rng.standard_normal(int(n))
    else:
        innovations = rng.standard_t(df=df, size=int(n)) * np.sqrt((df - 2.0) / df)
    return _build_simulation(
        sigma * innovations,
        start_price=start_price,
        horizon=horizon,
        threshold=threshold,
    )


def garch_t_market(
    n: int = 1000,
    *,
    omega: float = 2e-6,
    alpha: float = 0.08,
    beta: float = 0.90,
    df: float = 5.0,
    seed: int = 0,
    start_price: float = 100.0,
    horizon: int = 20,
    threshold: float = 0.07,
) -> MarketSimulation:
    """Simulate a GARCH(1,1)-Student-t market with volatility clustering (N1).

    Defaults match :func:`tda_engine.synthetic.surrogates.garch_t_returns`
    (``omega=2e-6``, ``alpha=0.08``, ``beta=0.90``, Student-t ``df=5``), with
    ``df`` forwarded as the innovation degrees of freedom.
    """
    _validate_market_args(n, start_price=start_price, horizon=horizon, threshold=threshold)
    if not np.isfinite(df) or df <= 2.0:
        raise ValueError("df must be greater than 2 and finite")
    log_returns = garch_t_returns(
        n,
        omega=omega,
        alpha=alpha,
        beta=beta,
        nu=df,
        seed=seed,
    )
    return _build_simulation(
        log_returns,
        start_price=start_price,
        horizon=horizon,
        threshold=threshold,
    )


def volatility_planted_market(
    n: int = 1800,
    *,
    calm_sigma: float = 0.006,
    crash_sigma: float = 0.028,
    crash_drift: float = -0.012,
    calm_persistence: float = 0.99,
    crash_persistence: float = 0.85,
    seed: int = 0,
    start_price: float = 100.0,
    horizon: int = 20,
    threshold: float = 0.07,
) -> MarketSimulation:
    """Simulate a volatility-planted stress process with predictable drawdowns (P2).

    A two-state Markov chain alternates calm and stressed regimes. The stressed
    regime combines higher volatility with a negative drift (``crash_drift``),
    so trailing volatility separates drawdown events without any cyclic or
    topology-specific structure planted in the series. The drift can be set to
    zero for a pure volatility-change stress regime.
    """
    _validate_market_args(n, start_price=start_price, horizon=horizon, threshold=threshold)
    if not np.isfinite(calm_sigma) or calm_sigma <= 0.0:
        raise ValueError("calm_sigma must be positive and finite")
    if not np.isfinite(crash_sigma) or crash_sigma <= 0.0:
        raise ValueError("crash_sigma must be positive and finite")
    if not np.isfinite(crash_drift):
        raise ValueError("crash_drift must be finite")
    if not np.isfinite(calm_persistence) or not 0.0 < calm_persistence < 1.0:
        raise ValueError("calm_persistence must lie strictly between 0 and 1")
    if not np.isfinite(crash_persistence) or not 0.0 < crash_persistence < 1.0:
        raise ValueError("crash_persistence must lie strictly between 0 and 1")

    rng = np.random.default_rng(seed)
    regime = np.zeros(int(n), dtype=np.int8)
    state = 0
    for index in range(1, int(n)):
        draw = rng.random()
        if state == 0:
            state = 1 if draw > calm_persistence else 0
        else:
            state = 0 if draw > crash_persistence else 1
        regime[index] = state
    innovations = rng.standard_normal(int(n))
    stressed = regime == 1
    log_returns = (
        np.where(stressed, crash_drift, 0.0)
        + np.where(stressed, crash_sigma, calm_sigma) * innovations
    )
    return _build_simulation(
        log_returns,
        start_price=start_price,
        horizon=horizon,
        threshold=threshold,
        regime=regime,
    )


def topology_planted_market(
    n: int = 1400,
    *,
    noise_sigma: float = 0.006,
    cycle_amplitude: float = 0.006,
    cycle_period: float = 4.0,
    lead_days: int = 60,
    crash_days: int = 1,
    crash_size: float = 0.12,
    first_crash: int = 120,
    spacing: int = 300,
    seed: int = 0,
    start_price: float = 100.0,
    horizon: int = 20,
    threshold: float = 0.07,
) -> MarketSimulation:
    """Simulate a topology-only planted signal with a lagged crash schedule (P1).

    Before each scheduled crash, a cyclic component is activated for
    ``lead_days`` sessions. The cycle phase restarts at zero at the start of
    each lead window, so phase alignment does not depend on ``lead_days`` or
    ``spacing`` being multiples of the period. Its variance displaces an equal
    amount of noise variance, so total volatility is matched across regimes;
    the default period of four sessions makes lag-1 autocorrelation zero and
    keeps AR(1) comparable. ``regime == 1`` marks the pre-crash topology-active
    windows and ``crash_mask`` marks the scheduled crash sessions.
    """
    _validate_market_args(n, start_price=start_price, horizon=horizon, threshold=threshold)
    if not np.isfinite(noise_sigma) or noise_sigma <= 0.0:
        raise ValueError("noise_sigma must be positive and finite")
    if not np.isfinite(cycle_amplitude) or cycle_amplitude < 0.0:
        raise ValueError("cycle_amplitude must be non-negative and finite")
    if cycle_amplitude**2 / 2.0 > noise_sigma**2 + 1e-15:
        raise ValueError("cycle_amplitude must satisfy cycle_amplitude**2 / 2 <= noise_sigma**2")
    if not np.isfinite(cycle_period) or cycle_period <= 0.0:
        raise ValueError("cycle_period must be positive and finite")
    if not isinstance(lead_days, (int, np.integer)) or lead_days < 1:
        raise ValueError("lead_days must be an integer >= 1")
    if not isinstance(crash_days, (int, np.integer)) or crash_days < 1:
        raise ValueError("crash_days must be an integer >= 1")
    if not np.isfinite(crash_size) or crash_size <= 0.0:
        raise ValueError("crash_size must be positive and finite")
    if not isinstance(first_crash, (int, np.integer)) or first_crash < 0 or first_crash >= int(n):
        raise ValueError("first_crash must be an integer in [0, n)")
    if int(first_crash) + int(crash_days) > int(n):
        raise ValueError("first_crash window must fit within n")
    if lead_days > first_crash:
        raise ValueError("lead_days must not exceed first_crash")
    if not isinstance(spacing, (int, np.integer)) or spacing < 1:
        raise ValueError("spacing must be an integer >= 1")
    if spacing < lead_days + crash_days:
        raise ValueError("spacing must be >= lead_days + crash_days")

    residual_sigma = float(np.sqrt(noise_sigma**2 - 0.5 * cycle_amplitude**2))
    rng = np.random.default_rng(seed)
    innovations = rng.standard_normal(int(n))
    regime = np.zeros(int(n), dtype=np.int8)
    crash_mask = np.zeros(int(n), dtype=bool)
    cycle = np.zeros(int(n), dtype=float)
    crash_starts = list(range(int(first_crash), int(n) - int(crash_days) + 1, int(spacing)))
    lead_t = np.arange(int(lead_days), dtype=float)
    lead_cycle = cycle_amplitude * np.sin(2.0 * np.pi * lead_t / cycle_period)
    for crash_start in crash_starts:
        lead_start = crash_start - int(lead_days)
        regime[lead_start:crash_start] = 1
        cycle[lead_start:crash_start] = lead_cycle
        crash_mask[crash_start : crash_start + int(crash_days)] = True

    log_returns = np.where(
        regime == 1,
        residual_sigma * innovations + cycle,
        noise_sigma * innovations,
    )
    for crash_start in crash_starts:
        log_returns[crash_start : crash_start + int(crash_days)] -= crash_size / int(crash_days)
    return _build_simulation(
        log_returns,
        start_price=start_price,
        horizon=horizon,
        threshold=threshold,
        regime=regime,
        crash_mask=crash_mask,
    )
