"""Feature: Synthetic market-like return generators provide reproducible, calibrated market
paths with controllable regimes, crashes, and planted topology.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tda_engine.synthetic.market import (
    MarketSimulation,
    garch_t_market,
    iid_market,
    topology_planted_market,
    volatility_planted_market,
)
from tda_engine.synthetic.surrogates import garch_t_returns

CALIBRATION_N = 12000
CALIBRATION_SEEDS = range(6)
CALIBRATION_MEAN_BOUND = 4.0 / np.sqrt(CALIBRATION_N)
GAUSSIAN_VARIANCE_BOUND = 4.0 * np.sqrt(2.0 / CALIBRATION_N)
STUDENT_T_VARIANCE_BOUND = 5.0 * np.sqrt(8.0 / CALIBRATION_N)
IID_GAUSSIAN_EVENT_RATE_BOUNDS = (0.04, 0.14)
IID_GAUSSIAN_MEAN_EVENT_RATE_BOUNDS = (0.05, 0.12)
IID_STUDENT_T_EVENT_RATE_BOUNDS = (0.04, 0.14)
IID_STUDENT_T_MEAN_EVENT_RATE_BOUNDS = (0.05, 0.12)
GARCH_EVENT_RATE_BOUNDS = (0.03, 0.15)
GARCH_MEAN_EVENT_RATE_BOUNDS = (0.04, 0.12)

GARCH_CALIBRATION_N = 20000
GARCH_CALIBRATION_SEED = 2
GARCH_CALIBRATION_OMEGA = 1e-6
GARCH_CALIBRATION_ALPHA = 0.10
GARCH_CALIBRATION_BETA = 0.75
GARCH_CALIBRATION_EXPECTED_VARIANCE = GARCH_CALIBRATION_OMEGA / (
    1.0 - GARCH_CALIBRATION_ALPHA - GARCH_CALIBRATION_BETA
)
# For phi = alpha + beta = 0.85 and standardized t5, the effective-sample
# relative SE of the variance is ~sqrt(8 / (n * (1 - phi) / (1 + phi))) ~ 0.07;
# 0.30 is roughly a 4-SE band.
GARCH_VARIANCE_REL_BOUND = 0.30
GARCH_MEAN_BOUND = 4.0 * np.sqrt(GARCH_CALIBRATION_EXPECTED_VARIANCE / GARCH_CALIBRATION_N)

PLANTED_SEEDS = range(8)
P1_N = 1400
P2_N = 1800
P1_EVENT_RATE_BOUNDS = (0.04, 0.15)
P1_MEAN_EVENT_RATE_BOUNDS = (0.06, 0.11)
P2_EVENT_RATE_BOUNDS = (0.04, 0.20)
P2_MEAN_EVENT_RATE_BOUNDS = (0.06, 0.14)
P2_REGIME_SHARE_BOUNDS = (0.02, 0.20)
PURE_VOLATILITY_SEEDS = range(5)
PURE_VOLATILITY_EVENT_VOL_RATIO_MIN = 1.25


def _assert_abs_within(value: float, bound: float, label: str) -> None:
    assert abs(value) <= bound, f"{label}: observed={value:.6f}, bound={bound:.6f}"


def _assert_between(value: float, bounds: tuple[float, float], label: str) -> None:
    low, high = bounds
    assert low <= value <= high, f"{label}: observed={value:.6f}, bounds=({low:.6f}, {high:.6f})"


def _assert_all_between(values: np.ndarray, bounds: tuple[float, float], label: str) -> None:
    low, high = bounds
    assert np.all((values >= low) & (values <= high)), (
        f"{label}: observed={values.tolist()}, bounds=({low:.4f}, {high:.4f})"
    )


def _assert_simulation_contract(
    simulation: MarketSimulation,
    *,
    n: int,
    horizon: int = 20,
    expect_regime: bool = False,
    expect_crash: bool = False,
) -> None:
    assert isinstance(simulation, MarketSimulation)
    assert len(simulation.prices) == n
    assert len(simulation.returns) == n
    assert len(simulation.labels) == n
    assert isinstance(simulation.prices.index, pd.DatetimeIndex)
    assert simulation.prices.index.is_monotonic_increasing
    assert simulation.prices.index.is_unique
    assert simulation.returns.index.equals(simulation.prices.index)
    assert simulation.labels.index.equals(simulation.prices.index)
    assert simulation.prices.gt(0.0).all()
    assert np.isfinite(simulation.prices.to_numpy()).all()
    assert simulation.returns.notna().all()
    assert np.isfinite(simulation.returns.to_numpy()).all()
    assert simulation.labels.iloc[-horizon:].isna().all()
    if n > horizon:
        assert simulation.labels.iloc[:-horizon].notna().all()
    assert simulation.labels.dropna().isin([0.0, 1.0]).all()
    if expect_regime:
        assert simulation.regime is not None
        assert simulation.regime.index.equals(simulation.prices.index)
        assert set(np.unique(simulation.regime.to_numpy())).issubset({0, 1})
    else:
        assert simulation.regime is None
    if expect_crash:
        assert simulation.crash_mask is not None
        assert simulation.crash_mask.index.equals(simulation.prices.index)
        assert simulation.crash_mask.dtype == bool
    else:
        assert simulation.crash_mask is None


def _event_rate(simulation: MarketSimulation) -> float:
    labels = simulation.labels.dropna()
    assert len(labels) > 0
    return float(labels.mean())


def _lag_autocorrelation(values: np.ndarray, lag: int) -> float:
    left = values[:-lag]
    right = values[lag:]
    return float(np.corrcoef(left, right)[0, 1])


def _runs(mask: np.ndarray) -> list[slice]:
    runs: list[slice] = []
    start: int | None = None
    for index, active in enumerate(mask):
        if active and start is None:
            start = index
        elif not active and start is not None:
            runs.append(slice(start, index))
            start = None
    if start is not None:
        runs.append(slice(start, len(mask)))
    return runs


def _cycle_amplitude(values: np.ndarray, period: float) -> float:
    t = np.arange(len(values), dtype=float)
    basis = np.column_stack([np.sin(2.0 * np.pi * t / period), np.cos(2.0 * np.pi * t / period)])
    coefficients, *_ = np.linalg.lstsq(basis, values, rcond=None)
    return float(np.hypot(coefficients[0], coefficients[1]))


def _window_cycle_coefficients(
    values: np.ndarray,
    mask: np.ndarray,
    *,
    period: float,
) -> tuple[np.ndarray, np.ndarray]:
    runs = _runs(mask)
    assert runs
    sin_coefficients: list[float] = []
    cos_coefficients: list[float] = []
    for run in runs:
        segment = values[run]
        t = np.arange(len(segment), dtype=float)
        basis = np.column_stack(
            [np.sin(2.0 * np.pi * t / period), np.cos(2.0 * np.pi * t / period)]
        )
        coefficients, *_ = np.linalg.lstsq(basis, segment, rcond=None)
        sin_coefficients.append(float(coefficients[0]))
        cos_coefficients.append(float(coefficients[1]))
    return np.asarray(sin_coefficients), np.asarray(cos_coefficients)


def _event_vol_samples(
    simulation: MarketSimulation, *, window: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    returns = simulation.returns.to_numpy()
    trailing_vol = pd.Series(returns).rolling(window=window, min_periods=window).std().to_numpy()
    labels = simulation.labels.to_numpy()
    valid = np.isfinite(trailing_vol) & np.isfinite(labels)
    event_vol = trailing_vol[valid & (labels == 1.0)]
    non_event_vol = trailing_vol[valid & (labels == 0.0)]
    assert len(event_vol) > 0
    assert len(non_event_vol) > 0
    return event_vol, non_event_vol


def _event_vol_ratio(simulation: MarketSimulation, *, window: int = 5) -> float:
    event_vol, non_event_vol = _event_vol_samples(simulation, window=window)
    return float(event_vol.mean() / non_event_vol.mean())


def _pooled_event_vol_ratio(simulations: list[MarketSimulation], *, window: int = 5) -> float:
    event_arrays: list[np.ndarray] = []
    non_event_arrays: list[np.ndarray] = []
    for simulation in simulations:
        event_vol, non_event_vol = _event_vol_samples(simulation, window=window)
        event_arrays.append(event_vol)
        non_event_arrays.append(non_event_vol)
    pooled_events = np.concatenate(event_arrays)
    pooled_non_events = np.concatenate(non_event_arrays)
    return float(pooled_events.mean() / pooled_non_events.mean())


def _expected_event_mask(crash_mask: np.ndarray, *, horizon: int) -> np.ndarray:
    expected = np.zeros(len(crash_mask), dtype=bool)
    for crash_index in np.flatnonzero(crash_mask):
        expected[max(0, int(crash_index) - horizon) : int(crash_index)] = True
    return expected


def test_iid_gaussian_market_matches_moments_event_rate_and_is_seeded() -> None:
    """Given seeded Gaussian iid_market simulations (n=12000, sigma=0.01) including a repeated
    seed and a different seed.
    When generating the paths and inspecting returns, labels, and moments.
    Then the simulation contract holds, seed 0 is reproducible, another seed differs, means
    and variance match Gaussian bounds, event rates stay within bounds, and lag-1
    autocorrelation is below 0.05.
    """
    n = CALIBRATION_N
    sigma = 0.01
    simulations = [
        iid_market(n=n, sigma=sigma, distribution="gaussian", seed=seed)
        for seed in CALIBRATION_SEEDS
    ]
    repeated = iid_market(n=n, sigma=sigma, distribution="gaussian", seed=0)
    other = iid_market(n=n, sigma=sigma, distribution="gaussian", seed=7)

    for simulation in simulations:
        _assert_simulation_contract(simulation, n=n)

    first = simulations[0]
    np.testing.assert_array_equal(first.returns.to_numpy(), repeated.returns.to_numpy())
    np.testing.assert_array_equal(first.prices.to_numpy(), repeated.prices.to_numpy())
    np.testing.assert_array_equal(first.labels.to_numpy(), repeated.labels.to_numpy())
    assert not np.array_equal(first.returns.to_numpy(), other.returns.to_numpy())

    for simulation in simulations:
        returns = simulation.returns.to_numpy()
        mean_bound = CALIBRATION_MEAN_BOUND * sigma
        _assert_abs_within(float(returns.mean()), mean_bound, "Gaussian mean")
        variance = float(np.var(returns, ddof=1))
        _assert_abs_within(
            variance / sigma**2 - 1.0,
            GAUSSIAN_VARIANCE_BOUND,
            "Gaussian variance ratio minus 1",
        )

    rates = np.array([_event_rate(simulation) for simulation in simulations])
    _assert_all_between(rates, IID_GAUSSIAN_EVENT_RATE_BOUNDS, "Gaussian event rates")
    _assert_between(float(rates.mean()), IID_GAUSSIAN_MEAN_EVENT_RATE_BOUNDS, "mean Gaussian rate")
    lag1 = abs(_lag_autocorrelation(first.returns.to_numpy(), 1))
    assert lag1 < 0.05, f"Gaussian lag-1 autocorrelation={lag1:.4f}, bound=0.0500"


def test_iid_student_t_market_is_heavier_tailed_and_reproducible() -> None:
    """Given iid_market with distribution='student_t', df=4.0, n=2000, seed=11 called twice.
    When generating the paths.
    Then the simulation contract holds, returns are reproducible and finite, excess kurtosis
    exceeds 1.0, and the event rate lies between 0.02 and 0.25.
    """
    simulation = iid_market(n=2000, sigma=0.01, distribution="student_t", df=4.0, seed=11)
    repeated = iid_market(n=2000, sigma=0.01, distribution="student_t", df=4.0, seed=11)
    _assert_simulation_contract(simulation, n=2000)

    np.testing.assert_array_equal(simulation.returns.to_numpy(), repeated.returns.to_numpy())
    returns = simulation.returns.to_numpy()
    assert np.isfinite(returns).all()
    assert pd.Series(returns).kurtosis() > 1.0
    assert 0.02 <= _event_rate(simulation) <= 0.25


def test_iid_student_t_market_matches_standardized_moments_and_event_rates() -> None:
    """Given six seeded student-t iid_market runs (n=12000, sigma=0.01, df=5.0) plus a repeated
    seed-0 run.
    When checking contracts, moments, kurtosis, reproducibility, and event rates.
    Then each run satisfies the contract, mean and variance fall within standardized bounds,
    excess kurtosis exceeds 3.0, event rates and their mean stay within bounds, and seeded
    outputs are reproducible.
    """
    n = CALIBRATION_N
    sigma = 0.01
    df = 5.0
    simulations = [
        iid_market(n=n, sigma=sigma, distribution="student_t", df=df, seed=seed)
        for seed in CALIBRATION_SEEDS
    ]
    repeated = iid_market(n=n, sigma=sigma, distribution="student_t", df=df, seed=0)

    for simulation in simulations:
        _assert_simulation_contract(simulation, n=n)
        returns = simulation.returns.to_numpy()
        mean_bound = CALIBRATION_MEAN_BOUND * sigma
        _assert_abs_within(float(returns.mean()), mean_bound, "Student-t mean")
        sample_variance = float(np.var(returns, ddof=1))
        # Standardized t5 has excess kurtosis 6, so relative variance SE is
        # sqrt(8 / n) ~ 2.6%; use a 5-SE band.
        _assert_abs_within(
            sample_variance / sigma**2 - 1.0,
            STUDENT_T_VARIANCE_BOUND,
            "Student-t variance ratio minus 1",
        )
        kurtosis = float(pd.Series(returns).kurtosis())
        assert kurtosis > 3.0, f"Student-t excess kurtosis={kurtosis:.4f}, bound=>3.0"

    first = simulations[0]
    np.testing.assert_array_equal(first.returns.to_numpy(), repeated.returns.to_numpy())
    np.testing.assert_array_equal(first.prices.to_numpy(), repeated.prices.to_numpy())
    np.testing.assert_array_equal(first.labels.to_numpy(), repeated.labels.to_numpy())

    rates = np.array([_event_rate(simulation) for simulation in simulations])
    _assert_all_between(rates, IID_STUDENT_T_EVENT_RATE_BOUNDS, "Student-t event rates")
    _assert_between(
        float(rates.mean()), IID_STUDENT_T_MEAN_EVENT_RATE_BOUNDS, "mean Student-t rate"
    )


def test_garch_t_market_shows_volatility_clustering() -> None:
    """Given two garch_t_market(n=2500, seed=5) calls.
    When generating returns and inspecting squared-return and return autocorrelations.
    Then the contract holds, seeded returns are reproducible and finite, squared lag-1
    autocorrelation exceeds 0.12, absolute return lag-1 autocorrelation is below 0.15, and
    the event rate lies between 0.02 and 0.25.
    """
    first = garch_t_market(n=2500, seed=5)
    second = garch_t_market(n=2500, seed=5)
    _assert_simulation_contract(first, n=2500)

    np.testing.assert_array_equal(first.returns.to_numpy(), second.returns.to_numpy())
    returns = first.returns.to_numpy()
    squared = returns**2
    assert np.isfinite(returns).all()
    assert _lag_autocorrelation(squared, 1) > 0.12
    assert abs(_lag_autocorrelation(returns, 1)) < 0.15
    assert 0.02 <= _event_rate(first) <= 0.25


def test_garch_t_market_shares_garch_t_returns_defaults_and_calibration() -> None:
    """Given garch_t_market calibrated at n=20000 with explicit omega/alpha/beta and df=5.0, a
    default n=500 seed=4 run, and direct garch_t_returns calls.
    When comparing generated returns against garch_t_returns and checking calibration
    moments.
    Then the contract holds, returns exactly match garch_t_returns with matching parameters
    and defaults, and unconditional variance and mean remain within their bounds.
    """
    n = GARCH_CALIBRATION_N
    omega = GARCH_CALIBRATION_OMEGA
    alpha = GARCH_CALIBRATION_ALPHA
    beta = GARCH_CALIBRATION_BETA
    seed = GARCH_CALIBRATION_SEED
    simulation = garch_t_market(
        n=n,
        omega=omega,
        alpha=alpha,
        beta=beta,
        df=5.0,
        seed=seed,
    )
    expected_returns = garch_t_returns(
        n,
        omega=omega,
        alpha=alpha,
        beta=beta,
        nu=5.0,
        seed=seed,
    )
    default_market = garch_t_market(n=500, seed=4)
    default_returns = garch_t_returns(500, seed=4)

    _assert_simulation_contract(simulation, n=n)
    np.testing.assert_array_equal(simulation.returns.to_numpy(), expected_returns)
    np.testing.assert_array_equal(default_market.returns.to_numpy(), default_returns)

    expected_variance = GARCH_CALIBRATION_EXPECTED_VARIANCE
    sample_variance = float(np.var(simulation.returns.to_numpy(), ddof=1))
    _assert_abs_within(
        sample_variance / expected_variance - 1.0,
        GARCH_VARIANCE_REL_BOUND,
        "GARCH unconditional variance ratio minus 1",
    )
    _assert_abs_within(
        float(simulation.returns.mean()),
        GARCH_MEAN_BOUND,
        "GARCH mean",
    )


def test_garch_t_market_event_rates_are_bounded_across_seeds() -> None:
    """Given six seeded garch_t_market(n=12000) simulations.
    When computing event rates across seeds.
    Then each simulation satisfies the contract, every per-seed event rate lies in the GARCH
    bounds, and the mean event rate lies in the mean bounds.
    """
    n = CALIBRATION_N
    simulations = [garch_t_market(n=n, seed=seed) for seed in CALIBRATION_SEEDS]
    for simulation in simulations:
        _assert_simulation_contract(simulation, n=n)
    rates = np.array([_event_rate(simulation) for simulation in simulations])
    _assert_all_between(rates, GARCH_EVENT_RATE_BOUNDS, "GARCH event rates")
    _assert_between(float(rates.mean()), GARCH_MEAN_EVENT_RATE_BOUNDS, "mean GARCH rate")


def test_volatility_planted_market_has_observable_regimes_and_predictable_crashes() -> None:
    """Given two volatility_planted_market(n=1800, seed=13) calls.
    When inspecting regimes, returns, labels, and repeated outputs.
    Then the contract with regime holds, results are reproducible, regime share is between
    0.03 and 0.45, stressed volatility exceeds 1.5x calm, stressed mean is below calm mean,
    event rate is within 0.03-0.30, and event/non-event trailing volatility ratio exceeds
    1.25.
    """
    simulation = volatility_planted_market(n=P2_N, seed=13)
    repeated = volatility_planted_market(n=P2_N, seed=13)
    _assert_simulation_contract(simulation, n=P2_N, expect_regime=True)

    assert repeated.regime is not None
    regime = simulation.regime.to_numpy()
    assert regime.mean() > 0.03
    assert regime.mean() < 0.45
    assert set(np.unique(repeated.regime.to_numpy())) == set(np.unique(regime))
    np.testing.assert_array_equal(simulation.returns.to_numpy(), repeated.returns.to_numpy())
    np.testing.assert_array_equal(simulation.labels.to_numpy(), repeated.labels.to_numpy())

    returns = simulation.returns.to_numpy()
    calm = returns[regime == 0]
    stressed = returns[regime == 1]
    assert stressed.std() > 1.5 * calm.std()
    assert float(stressed.mean()) < float(calm.mean())
    assert 0.03 <= _event_rate(simulation) <= 0.30
    assert _event_vol_ratio(simulation) > 1.25


def test_volatility_planted_market_supports_pure_volatility_regime() -> None:
    """Given five seeded volatility_planted_market(n=1800, crash_drift=0.0) runs.
    When pooling regime, return, and event statistics across runs.
    Then each run satisfies the contract with regime, stressed volatility exceeds 1.5x calm,
    stressed mean is compatible with zero within four standard errors, at least one event
    occurs, and the pooled event/non-event trailing volatility ratio exceeds 1.25.
    """
    simulations = [
        volatility_planted_market(n=P2_N, crash_drift=0.0, seed=seed)
        for seed in PURE_VOLATILITY_SEEDS
    ]
    total_events = 0
    for simulation in simulations:
        _assert_simulation_contract(simulation, n=P2_N, expect_regime=True)
        assert simulation.regime is not None
        regime = simulation.regime.to_numpy()
        returns = simulation.returns.to_numpy()
        calm = returns[regime == 0]
        stressed = returns[regime == 1]
        assert stressed.std() > 1.5 * calm.std(), (
            f"pure-vol stress/calm std ratio={stressed.std() / calm.std():.4f}, bound=>1.5"
        )
        # Without planted drift, the stressed-regime mean should be compatible
        # with zero; a 4-SE bound is used because innovations are iid conditional
        # on the regime.
        mean_bound = 4.0 * float(stressed.std()) / np.sqrt(len(stressed))
        _assert_abs_within(
            float(stressed.mean()),
            mean_bound,
            "pure-vol stressed mean",
        )
        total_events += int((simulation.labels == 1.0).sum())
    assert total_events > 0, "pure-volatility simulations produced no events"
    pooled_ratio = _pooled_event_vol_ratio(simulations)
    assert pooled_ratio > PURE_VOLATILITY_EVENT_VOL_RATIO_MIN, (
        f"pooled pure-vol trailing-vol ratio={pooled_ratio:.4f}, "
        f"bound={PURE_VOLATILITY_EVENT_VOL_RATIO_MIN:.4f}"
    )


def test_volatility_planted_market_event_rates_are_bounded_across_seeds() -> None:
    """Given eight seeded volatility_planted_market(n=1800) runs.
    When collecting event rates and regime shares across seeds.
    Then every run satisfies the contract with regime, all event rates and regime shares lie
    within P2 bounds, and the mean event rate lies within its mean bounds.
    """
    n = P2_N
    rates: list[float] = []
    shares: list[float] = []
    for seed in PLANTED_SEEDS:
        simulation = volatility_planted_market(n=n, seed=seed)
        _assert_simulation_contract(simulation, n=n, expect_regime=True)
        assert simulation.regime is not None
        rates.append(_event_rate(simulation))
        shares.append(float(simulation.regime.to_numpy().mean()))
    array_rates = np.asarray(rates)
    array_shares = np.asarray(shares)
    _assert_all_between(array_rates, P2_EVENT_RATE_BOUNDS, "P2 event rates")
    _assert_between(float(array_rates.mean()), P2_MEAN_EVENT_RATE_BOUNDS, "mean P2 rate")
    _assert_all_between(array_shares, P2_REGIME_SHARE_BOUNDS, "P2 regime shares")


def test_topology_planted_market_matches_baseline_moments_and_places_cycles_before_crashes() -> (
    None
):
    """Given two topology_planted_market(n=1400, seed=9) calls.
    When examining regimes, crash mask, returns, labels, cycle coefficients, and event
    timing.
    Then the contract with regime and crash holds, outputs are reproducible, five 60-day
    lead regimes end at five 1-day crashes with no overlap, event rate is within 0.04-0.15,
    high-regime std and lag-1 autocorrelation are within 0.15 of calm non-crash values, the
    4-day cycle appears in high regime but not calm, at least 90% of events fall within 20
    days before a crash, and event volatility ratio is below 1.15.
    """
    simulation = topology_planted_market(n=1400, seed=9)
    repeated = topology_planted_market(n=1400, seed=9)
    _assert_simulation_contract(simulation, n=1400, expect_regime=True, expect_crash=True)

    assert simulation.regime is not None
    assert simulation.crash_mask is not None
    assert repeated.regime is not None
    assert repeated.crash_mask is not None
    regime = simulation.regime.to_numpy()
    crash = simulation.crash_mask.to_numpy()
    returns = simulation.returns.to_numpy()
    labels = simulation.labels.to_numpy()
    assert regime.mean() > 0.05
    assert not np.any((regime == 1) & crash)

    lead_runs = _runs(regime == 1)
    crash_runs = _runs(crash)
    assert len(lead_runs) == 5
    assert len(crash_runs) == 5
    assert all(run.stop - run.start == 60 for run in lead_runs)
    assert all(run.stop - run.start == 1 for run in crash_runs)
    assert all(
        lead.stop == crash_run.start for lead, crash_run in zip(lead_runs, crash_runs, strict=True)
    )

    np.testing.assert_array_equal(returns, repeated.returns.to_numpy())
    np.testing.assert_array_equal(labels, repeated.labels.to_numpy())
    assert 0.04 <= _event_rate(simulation) <= 0.15

    high = returns[regime == 1]
    calm_without_crashes = returns[(regime == 0) & ~crash]
    assert abs(high.std() / calm_without_crashes.std() - 1.0) < 0.15
    assert abs(_lag_autocorrelation(high, 1) - _lag_autocorrelation(calm_without_crashes, 1)) < 0.15

    sin_coefficients, cos_coefficients = _window_cycle_coefficients(
        returns, regime == 1, period=4.0
    )
    assert float(sin_coefficients.mean()) > 0.5 * 0.006
    assert abs(float(cos_coefficients.mean())) < 0.35 * 0.006
    assert _cycle_amplitude(calm_without_crashes, period=4.0) < 0.25 * float(
        sin_coefficients.mean()
    )

    expected = _expected_event_mask(crash, horizon=20)
    event_mask = np.isfinite(labels) & (labels == 1.0)
    assert int(event_mask.sum()) > 0
    assert float(expected[event_mask].mean()) >= 0.9
    assert _event_vol_ratio(simulation) < 1.15


def test_p1_lacks_volatility_baseline_separation_where_p2_has_it() -> None:
    """Given one topology_planted_market(n=1400, seed=9) and one
    volatility_planted_market(n=1800, seed=13).
    When comparing their event/non-event trailing volatility ratios.
    Then P1's ratio is below 1.15, P2's ratio exceeds 1.25, and P2 exceeds P1 by more than
    0.5.
    """
    p1 = topology_planted_market(n=P1_N, seed=9)
    p2 = volatility_planted_market(n=P2_N, seed=13)
    p1_ratio = _event_vol_ratio(p1)
    p2_ratio = _event_vol_ratio(p2)

    assert p1_ratio < 1.15
    assert p2_ratio > 1.25
    assert p2_ratio > p1_ratio + 0.5


def test_topology_planted_market_restarts_cycle_phase_for_non_multiple_windows() -> None:
    """Given topology_planted_market(n=900) with lead_days=35, crash_days=2, and spacing=150,
    all non-multiples of the 4-day cycle.
    When generating and inspecting lead/crash runs, per-window cycle fits, labels, and event
    rates.
    Then the contract with regime and crash holds, six lead and six crash runs match their
    lengths and adjacency without overlap, each lead window shows the 4-day sine cycle with
    near-zero cosine component, at least 85% of events occur within 20 days before a crash,
    and event rate is within 0.02-0.25.
    """
    n = 900
    lead_days = 35
    spacing = 150
    crash_days = 2
    assert lead_days % 4 != 0
    assert spacing % 4 != 0
    simulation = topology_planted_market(
        n=n,
        noise_sigma=0.006,
        cycle_amplitude=0.006,
        cycle_period=4.0,
        lead_days=lead_days,
        crash_days=crash_days,
        crash_size=0.12,
        first_crash=100,
        spacing=spacing,
        seed=3,
    )
    _assert_simulation_contract(simulation, n=n, expect_regime=True, expect_crash=True)
    assert simulation.regime is not None
    assert simulation.crash_mask is not None
    regime = simulation.regime.to_numpy()
    crash = simulation.crash_mask.to_numpy()
    returns = simulation.returns.to_numpy()
    labels = simulation.labels.to_numpy()

    lead_runs = _runs(regime == 1)
    crash_runs = _runs(crash)
    assert len(lead_runs) == 6
    assert len(crash_runs) == 6
    assert all(run.stop - run.start == lead_days for run in lead_runs)
    assert all(run.stop - run.start == crash_days for run in crash_runs)
    assert all(
        lead.stop == crash_run.start for lead, crash_run in zip(lead_runs, crash_runs, strict=True)
    )
    assert not np.any((regime == 1) & crash)

    sin_coefficients, cos_coefficients = _window_cycle_coefficients(
        returns, regime == 1, period=4.0
    )
    assert float(sin_coefficients.mean()) > 0.5 * 0.006
    assert abs(float(cos_coefficients.mean())) < 0.35 * 0.006

    expected = _expected_event_mask(crash, horizon=20)
    event_mask = np.isfinite(labels) & (labels == 1.0)
    assert int(event_mask.sum()) > 0
    assert float(expected[event_mask].mean()) >= 0.85
    assert 0.02 <= _event_rate(simulation) <= 0.25


def test_topology_planted_market_event_rates_are_bounded_across_seeds() -> None:
    """Given eight seeded topology_planted_market(n=1400) runs.
    When checking regime and crash counts and event rates across seeds.
    Then each run satisfies the contract with regime and crash, has exactly 300 regime days
    and 5 crash days, every event rate lies within P1 bounds, and the mean rate lies within
    its bounds.
    """
    n = P1_N
    rates: list[float] = []
    for seed in PLANTED_SEEDS:
        simulation = topology_planted_market(n=n, seed=seed)
        _assert_simulation_contract(simulation, n=n, expect_regime=True, expect_crash=True)
        assert simulation.regime is not None
        assert simulation.crash_mask is not None
        assert int(simulation.regime.to_numpy().sum()) == 5 * 60
        assert int(simulation.crash_mask.to_numpy().sum()) == 5
        rates.append(_event_rate(simulation))
    array_rates = np.asarray(rates)
    _assert_all_between(array_rates, P1_EVENT_RATE_BOUNDS, "P1 event rates")
    _assert_between(float(array_rates.mean()), P1_MEAN_EVENT_RATE_BOUNDS, "mean P1 rate")


def test_iid_market_validates_df_only_for_student_t() -> None:
    """Given iid_market called as Gaussian with df=1.5, and as student_t with df=2.0 or NaN.
    When generating the Gaussian path and requesting the invalid student-t paths.
    Then the Gaussian simulation satisfies the contract with n=100, while invalid student-t
    df values raise ValueError mentioning df.
    """
    simulation = iid_market(n=100, distribution="gaussian", df=1.5, seed=1)
    _assert_simulation_contract(simulation, n=100)

    with pytest.raises(ValueError, match="df"):
        iid_market(n=100, distribution="student_t", df=2.0)
    with pytest.raises(ValueError, match="df"):
        iid_market(n=100, distribution="student_t", df=np.nan)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 0}, "n must be"),
        ({"n": 100, "sigma": 0.0}, "sigma"),
        ({"n": 100, "distribution": "cauchy"}, "distribution"),
        ({"n": 100, "distribution": "cauchy", "df": 2.0}, "distribution"),
        ({"n": 100, "start_price": 0.0}, "start_price"),
        ({"n": 100, "horizon": 0}, "horizon"),
        ({"n": 100, "threshold": 0.0}, "threshold"),
    ],
)
def test_iid_market_validates_inputs(kwargs: dict[str, object], message: str) -> None:
    """Given invalid iid_market arguments among n=0, sigma=0, unknown distribution,
    start_price=0, horizon=0, or threshold=0.
    When calling iid_market with those arguments.
    Then a ValueError matching the offending parameter name is raised.
    """
    with pytest.raises(ValueError, match=message):
        iid_market(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"omega": 0.0}, "omega"),
        ({"alpha": -0.1}, "alpha"),
        ({"beta": -0.1}, "beta"),
        ({"alpha": 0.4, "beta": 0.7}, "alpha \\+ beta"),
        ({"df": 2.0}, "df"),
        ({"df": np.inf}, "df"),
    ],
)
def test_garch_t_market_validates_parameters(kwargs: dict[str, object], message: str) -> None:
    """Given invalid garch_t_market parameters among omega, alpha, beta, alpha+beta>=1, or df
    outside valid bounds.
    When constructing garch_t_market with those arguments.
    Then a ValueError matching the offending parameter name or constraint is raised.
    """
    with pytest.raises(ValueError, match=message):
        garch_t_market(n=100, **kwargs)  # type: ignore[arg-type]


def test_planted_market_generators_validate_parameters() -> None:
    """Given invalid volatility_planted_market or topology_planted_market parameters such as
    calm_sigma, crash_sigma, crash_drift, persistences, noise_sigma, cycle_amplitude,
    cycle_period, lead_days, crash_days, crash_size, first_crash, or spacing.
    When calling the planted generators with each invalid argument.
    Then a ValueError naming the offending parameter is raised in every case.
    """
    with pytest.raises(ValueError, match="calm_sigma"):
        volatility_planted_market(n=100, calm_sigma=-0.01)
    with pytest.raises(ValueError, match="crash_sigma"):
        volatility_planted_market(n=100, crash_sigma=0.0)
    with pytest.raises(ValueError, match="crash_drift"):
        volatility_planted_market(n=100, crash_drift=np.nan)
    with pytest.raises(ValueError, match="calm_persistence"):
        volatility_planted_market(n=100, calm_persistence=1.0)
    with pytest.raises(ValueError, match="crash_persistence"):
        volatility_planted_market(n=100, crash_persistence=0.0)
    with pytest.raises(ValueError, match="noise_sigma"):
        topology_planted_market(n=200, noise_sigma=0.0)
    with pytest.raises(ValueError, match="cycle_amplitude"):
        topology_planted_market(
            n=200, noise_sigma=0.01, cycle_amplitude=np.sqrt(2.0) * 0.01 + 0.001
        )
    with pytest.raises(ValueError, match="cycle_amplitude"):
        topology_planted_market(n=200, cycle_amplitude=-0.01)
    with pytest.raises(ValueError, match="cycle_period"):
        topology_planted_market(n=200, cycle_period=0.0)
    with pytest.raises(ValueError, match="lead_days"):
        topology_planted_market(n=200, lead_days=0)
    with pytest.raises(ValueError, match="crash_days"):
        topology_planted_market(n=200, crash_days=0)
    with pytest.raises(ValueError, match="crash_size"):
        topology_planted_market(n=200, crash_size=0.0)
    with pytest.raises(ValueError, match="first_crash"):
        topology_planted_market(n=200, first_crash=200)
    with pytest.raises(ValueError, match="first_crash"):
        topology_planted_market(n=200, first_crash=199, crash_days=2)
    with pytest.raises(ValueError, match="first_crash"):
        topology_planted_market(n=200, lead_days=30, first_crash=20)
    with pytest.raises(ValueError, match="spacing"):
        topology_planted_market(n=200, lead_days=30, spacing=20)
    with pytest.raises(ValueError, match="spacing"):
        topology_planted_market(n=200, lead_days=30, crash_days=2, spacing=30)
