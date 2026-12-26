"""Feature: Causal baseline and critical-slowing-down feature contract.

Covers the frozen baseline columns, exact realized-volatility/CSD oracles,
missingness and eligibility rules for correlation features, causal VIX forward
fill, truncation/future-poisoning causality for every feature, row-mask
alignment, validation, determinism, non-mutation and the synthetic panel
runtime budget.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

import tda_engine.features as features_pkg
from tda_engine.features.baseline import (
    BASELINE_FEATURE_COLUMNS,
    BaselineFeatureBuilder,
    BaselineFeatureConfig,
    BaselineFeatureResult,
    build_baseline_features,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLUMNS = (
    "rv20",
    "rv60",
    "vix_log",
    "corr_mean_60",
    "corr_eig1_60",
    "csd_ar1_60",
    "csd_var_60",
)

# Direct NumPy formulas and the vectorized builder differ only by binary64
# rounding (~1e-16 relative) for return magnitudes around 1e-2.
EXACT_ORACLE_ABS_TOL = 1e-12

# AR(1) phi=0.8: a 60-observation sample ACF has finite-sample bias roughly
# -(1 + 3*phi)/60 ~ -0.057 and Bartlett standard deviation sqrt((1-phi^2)/60)
# ~ 0.077. Averaging ~20 independent-length windows keeps the standard error
# near 0.02, so a 0.12 bound covers bias plus ~3 standard errors.
AR1_PHI = 0.8
AR1_SEED = 20261224
AR1_SERIES_LENGTH = 1200
AR1_MEAN_TOL = 0.12

# Common-factor panel (K=30, rho=0.5, 60-session window): pilot Monte Carlo
# standard errors across independent panels are ~0.051 for corr_mean_60 and
# ~1.45 for corr_eig1_60. Averaging 10 disjoint windows reduces the standard
# errors by sqrt(10) to ~0.016 and ~0.46; 4-sigma bounds are ~0.065 and ~1.84,
# rounded up here to 0.10 and 2.0.
COMMON_FACTOR_K = 30
COMMON_FACTOR_RHO = 0.5
COMMON_FACTOR_SEED = 20261224
COMMON_FACTOR_WINDOWS = 10
COMMON_FACTOR_MEAN_TOL = 0.10
COMMON_FACTOR_EIG_TOL = 2.0

# Independent returns (K=2, n=60): sample correlation standard error
# sqrt(1/(n-3)) ~ 0.132 and leading eigenvalue 1+|r| has standard deviation
# ~0.08 with mean bias ~0.11. Averaging 10 disjoint windows reduces the
# standard error of the mean to ~0.042 (correlation) and ~0.025 (eigenvalue);
# 4-sigma bounds plus the eigenvalue bias are ~0.17 and ~0.21, rounded to 0.20
# and 0.22 respectively.
INDEPENDENT_K = 2
INDEPENDENT_SEED = 20261224
INDEPENDENT_WINDOWS = 10
INDEPENDENT_MEAN_TOL = 0.20
INDEPENDENT_EIG_TOL = 0.22


def _dates(length: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-02", periods=length)


def _direct_sample_std(window: np.ndarray) -> float:
    values = np.asarray(window, dtype=float)
    if not np.isfinite(values).all():
        return float("nan")
    return float(np.sqrt(252.0) * np.std(values, ddof=1))


def _direct_sample_var(window: np.ndarray) -> float:
    values = np.asarray(window, dtype=float)
    if not np.isfinite(values).all():
        return float("nan")
    return float(np.var(values, ddof=1))


def _direct_ar1(window: np.ndarray) -> float:
    values = np.asarray(window, dtype=float)
    if not np.isfinite(values).all():
        return float("nan")
    centred = values - values.mean()
    denominator = float(np.sum(centred**2))
    if denominator == 0.0:
        return float("nan")
    numerator = float(np.sum(centred[:-1] * centred[1:]))
    return numerator / denominator


def _valid_inputs(length: int) -> tuple[pd.Series, pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    dates = _dates(length)
    index_weights = np.arange(length, dtype=float)
    index_returns = pd.Series(
        0.004 * np.sin(index_weights / 5.0) + 0.002 * np.cos(index_weights / 11.0),
        index=dates,
        name="index_return",
    )
    panel_values = np.column_stack(
        [
            0.01 * np.sin(index_weights / (3.0 + column))
            + 0.003 * np.cos(index_weights / (7.0 + column))
            + 0.001 * column
            for column in range(3)
        ]
    )
    panel_returns = pd.DataFrame(panel_values, index=dates, columns=["A", "B", "C"])
    vix_close = pd.Series(18.0 + 2.0 * np.sin(index_weights / 9.0), index=dates, name="vix")
    return index_returns, panel_returns, vix_close, dates


def test_contract_columns_config_and_public_exports() -> None:
    """Given the frozen baseline contract and package namespace.
    When the default configuration, builder and public exports are inspected.
    Then columns match the frozen order exactly, config defaults/validation match the
    contract, constants are frozen, and the package exports every baseline symbol.
    """
    assert BASELINE_FEATURE_COLUMNS == DEFAULT_COLUMNS
    config = BaselineFeatureConfig()
    assert config.vix_ffill_limit == 5
    assert config.corr_min_obs == 30
    assert BaselineFeatureConfig(vix_ffill_limit=0, corr_min_obs=2).corr_min_obs == 2
    assert BaselineFeatureConfig(vix_ffill_limit=0, corr_min_obs=60).corr_min_obs == 60
    builder = BaselineFeatureBuilder(config=config)
    assert builder.config is config
    assert builder.config == BaselineFeatureConfig()

    for name in (
        "BASELINE_FEATURE_COLUMNS",
        "BaselineFeatureConfig",
        "BaselineFeatureBuilder",
        "BaselineFeatureResult",
        "build_baseline_features",
    ):
        assert name in features_pkg.__all__
        assert hasattr(features_pkg, name)


def test_exact_volatility_csd_oracles_and_warmup() -> None:
    """Given a deterministic return series and a fixed business-day calendar.
    When baseline features are built for the calendar.
    Then rv20/rv60, csd_var_60 and csd_ar1_60 match their direct formulas including
    warm-up NaNs, rv60**2 == 252*csd_var_60 when defined, and NaN windows propagate NaN.
    """
    length = 130
    index_returns, panel_returns, vix_close, dates = _valid_inputs(length)
    result = BaselineFeatureBuilder().build(index_returns, panel_returns, vix_close)
    frame = result.features

    assert frame.index.equals(dates)
    assert tuple(frame.columns) == BASELINE_FEATURE_COLUMNS
    for end in (0, 18, 19, 45, 58, 59, 100, 129):
        window20 = index_returns.to_numpy()[max(0, end - 19) : end + 1]
        window60 = index_returns.to_numpy()[max(0, end - 59) : end + 1]
        row = frame.iloc[end]
        if end < 19:
            assert np.isnan(row["rv20"])
        else:
            assert row["rv20"] == pytest.approx(
                _direct_sample_std(window20), rel=0.0, abs=EXACT_ORACLE_ABS_TOL
            )
        if end < 59:
            assert np.isnan(row["rv60"])
            assert np.isnan(row["csd_var_60"])
            assert np.isnan(row["csd_ar1_60"])
        else:
            assert row["rv60"] == pytest.approx(
                _direct_sample_std(window60), rel=0.0, abs=EXACT_ORACLE_ABS_TOL
            )
            assert row["csd_var_60"] == pytest.approx(
                _direct_sample_var(window60), rel=0.0, abs=EXACT_ORACLE_ABS_TOL
            )
            assert row["csd_ar1_60"] == pytest.approx(
                _direct_ar1(window60), rel=0.0, abs=EXACT_ORACLE_ABS_TOL
            )
            assert row["rv60"] ** 2 == pytest.approx(
                252.0 * row["csd_var_60"], rel=0.0, abs=EXACT_ORACLE_ABS_TOL
            )

    with_nan = index_returns.copy()
    with_nan.iloc[70] = np.nan
    nan_frame = BaselineFeatureBuilder().build(with_nan, panel_returns, vix_close).features
    for end in (70, 75, 89):
        assert np.isnan(nan_frame.iloc[end]["rv20"])
    assert np.isfinite(nan_frame.iloc[90]["rv20"])
    for end in (70, 100, 129):
        assert np.isnan(nan_frame.iloc[end]["rv60"])
        assert np.isnan(nan_frame.iloc[end]["csd_var_60"])
        assert np.isnan(nan_frame.iloc[end]["csd_ar1_60"])


def test_constant_returns_csd_variance_zero_and_ar1_nan() -> None:
    """Given constant index returns with a full 60-session history.
    When baseline features are built.
    Then realized volatility and CSD variance are exactly zero while CSD AR(1) is NaN
    because its denominator is zero.
    """
    length = 70
    dates = _dates(length)
    index_returns = pd.Series(0.005, index=dates)
    panel_returns = pd.DataFrame(
        {"A": np.sin(np.arange(length) / 3.0), "B": np.cos(np.arange(length) / 5.0)},
        index=dates,
    )
    vix_close = pd.Series(20.0, index=dates)

    frame = BaselineFeatureBuilder().build(index_returns, panel_returns, vix_close).features

    row = frame.iloc[-1]
    assert row["rv20"] == 0.0
    assert row["rv60"] == 0.0
    assert row["csd_var_60"] == 0.0
    assert np.isnan(row["csd_ar1_60"])


def test_ar1_series_trailing_autocorrelation_recovers_phi() -> None:
    """Given a deterministic stationary AR(1) process with phi=0.8 and local RNG seed.
    When csd_ar1_60 is computed over trailing 60-session windows after burn-in.
    Then the first 59 rows are NaN and the average trailing autocorrelation is close
    to phi within the derived finite-sample tolerance.
    """
    rng = np.random.default_rng(AR1_SEED)
    burn_in = 500
    innovations = rng.normal(size=AR1_SERIES_LENGTH + burn_in)
    series = np.empty(AR1_SERIES_LENGTH + burn_in, dtype=float)
    series[0] = innovations[0]
    for position in range(1, len(series)):
        series[position] = AR1_PHI * series[position - 1] + innovations[position]
    values = series[burn_in:]
    dates = _dates(len(values))
    index_returns = pd.Series(values, index=dates)
    panel_returns = pd.DataFrame(rng.normal(size=(len(values), 2)), index=dates, columns=["A", "B"])
    vix_close = pd.Series(18.0, index=dates)

    frame = BaselineFeatureBuilder().build(index_returns, panel_returns, vix_close).features
    ar1 = frame["csd_ar1_60"].to_numpy(dtype=float)

    assert np.isnan(ar1[:59]).all()
    assert np.isfinite(ar1[59:]).all()
    mean_ar1 = float(np.mean(ar1[59:]))
    assert abs(mean_ar1 - AR1_PHI) <= AR1_MEAN_TOL, (
        f"mean trailing AR(1)={mean_ar1:.4f}, phi={AR1_PHI}, tol={AR1_MEAN_TOL}"
    )


def test_common_factor_panel_recovers_known_correlation_and_eigenvalue() -> None:
    """Given a seeded common-factor Gaussian panel with K=30 and rho=0.5 over ten
    disjoint 60-session windows.
    When baseline correlation features are computed.
    Then the average corr_mean_60 is near rho, the average corr_eig1_60 is near
    1+(K-1)rho, and every leading eigenvalue exceeds 1.
    """
    rng = np.random.default_rng(COMMON_FACTOR_SEED)
    length = COMMON_FACTOR_WINDOWS * 60
    dates = _dates(length)
    factors = rng.normal(size=(length, 1))
    noise = rng.normal(size=(length, COMMON_FACTOR_K))
    panel_values = np.sqrt(COMMON_FACTOR_RHO) * factors + np.sqrt(1.0 - COMMON_FACTOR_RHO) * noise
    panel_returns = pd.DataFrame(
        panel_values, index=dates, columns=[f"T{index}" for index in range(COMMON_FACTOR_K)]
    )
    index_returns = pd.Series(rng.normal(size=length), index=dates)
    vix_close = pd.Series(18.0, index=dates)

    frame = BaselineFeatureBuilder().build(index_returns, panel_returns, vix_close).features
    endpoints = [60 * (window + 1) - 1 for window in range(COMMON_FACTOR_WINDOWS)]
    mean_correlations = frame["corr_mean_60"].iloc[endpoints].to_numpy(dtype=float)
    leading_eigenvalues = frame["corr_eig1_60"].iloc[endpoints].to_numpy(dtype=float)

    assert np.isfinite(mean_correlations).all()
    assert np.isfinite(leading_eigenvalues).all()
    observed_mean = float(np.mean(mean_correlations))
    observed_eig = float(np.mean(leading_eigenvalues))
    expected_eig = 1.0 + (COMMON_FACTOR_K - 1) * COMMON_FACTOR_RHO
    assert abs(observed_mean - COMMON_FACTOR_RHO) <= COMMON_FACTOR_MEAN_TOL, (
        f"corr_mean_60 mean={observed_mean:.4f}, rho={COMMON_FACTOR_RHO}"
    )
    assert abs(observed_eig - expected_eig) <= COMMON_FACTOR_EIG_TOL, (
        f"corr_eig1_60 mean={observed_eig:.4f}, expected={expected_eig:.4f}"
    )
    assert (leading_eigenvalues > 1.0).all()


def test_independent_returns_have_near_zero_mean_correlation_and_unit_eigenvalue() -> None:
    """Given a seeded panel of two independent Gaussian return streams over ten
    disjoint 60-session windows.
    When baseline correlation features are computed.
    Then the average corr_mean_60 is near zero and the average corr_eig1_60 is near
    one within the documented Monte Carlo tolerances.
    """
    rng = np.random.default_rng(INDEPENDENT_SEED)
    length = INDEPENDENT_WINDOWS * 60
    dates = _dates(length)
    panel_returns = pd.DataFrame(
        rng.normal(size=(length, INDEPENDENT_K)),
        index=dates,
        columns=[f"T{index}" for index in range(INDEPENDENT_K)],
    )
    index_returns = pd.Series(rng.normal(size=length), index=dates)
    vix_close = pd.Series(18.0, index=dates)

    frame = BaselineFeatureBuilder().build(index_returns, panel_returns, vix_close).features
    endpoints = [60 * (window + 1) - 1 for window in range(INDEPENDENT_WINDOWS)]
    mean_correlations = frame["corr_mean_60"].iloc[endpoints].to_numpy(dtype=float)
    leading_eigenvalues = frame["corr_eig1_60"].iloc[endpoints].to_numpy(dtype=float)

    assert np.isfinite(mean_correlations).all()
    assert np.isfinite(leading_eigenvalues).all()
    observed_mean = float(np.mean(mean_correlations))
    observed_eig = float(np.mean(leading_eigenvalues))
    assert abs(observed_mean) <= INDEPENDENT_MEAN_TOL, (
        f"corr_mean_60 mean={observed_mean:.4f}, tol={INDEPENDENT_MEAN_TOL}"
    )
    assert abs(observed_eig - 1.0) <= INDEPENDENT_EIG_TOL, (
        f"corr_eig1_60 mean={observed_eig:.4f}, tol={INDEPENDENT_EIG_TOL}"
    )


def test_complete_panel_correlation_features_match_direct_numpy_oracle() -> None:
    """Given a complete four-ticker panel with deterministic returns.
    When baseline correlation features are computed at a full 60-session window.
    Then corr_mean_60 equals the mean upper-triangle Pearson correlation and
    corr_eig1_60 equals the largest eigenvalue of the direct correlation matrix.
    """
    length = 70
    index_returns, _, vix_close, dates = _valid_inputs(length)
    index = np.arange(length, dtype=float)
    panel_values = np.column_stack(
        [
            0.02 * np.sin(index / (2.0 + column))
            + 0.01 * np.cos(index / (4.0 + column))
            + 0.001 * column
            for column in range(4)
        ]
    )
    panel_returns = pd.DataFrame(panel_values, index=dates, columns=list("ABCD"))

    frame = BaselineFeatureBuilder().build(index_returns, panel_returns, vix_close).features
    window = panel_values[-60:]
    correlation = np.corrcoef(window, rowvar=False)
    upper = correlation[np.triu_indices(4, 1)]
    row = frame.iloc[-1]

    assert row["corr_mean_60"] == pytest.approx(
        float(np.mean(upper)), rel=0.0, abs=EXACT_ORACLE_ABS_TOL
    )
    assert row["corr_eig1_60"] == pytest.approx(
        float(np.linalg.eigvalsh(correlation)[-1]),
        rel=0.0,
        abs=EXACT_ORACLE_ABS_TOL,
    )


def test_missing_panel_points_and_constant_ticker_exclusion() -> None:
    """Given a 60-session panel with missing returns and a constant ticker.
    When baseline correlation features are built.
    Then the constant ticker is excluded, finite values use pairwise-complete Pearson
    correlation on the overlap, and adding the constant ticker does not change them.
    """
    length = 60
    dates = _dates(length)
    index = np.arange(length, dtype=float)
    ticker_a = 0.02 * np.sin(index / 3.0) + 0.01
    ticker_b = 0.03 * np.cos(index / 5.0) + 0.02
    ticker_a[[2, 17, 41]] = np.nan
    ticker_b[[0, 17, 30, 55]] = np.nan
    panel_with_constant = pd.DataFrame(
        {"A": ticker_a, "B": ticker_b, "CONST": np.full(length, 0.01)},
        index=dates,
    )
    panel_without_constant = panel_with_constant[["A", "B"]]
    index_returns = pd.Series(0.01 * np.sin(index / 4.0) + 0.002 * np.cos(index / 9.0), index=dates)
    vix_close = pd.Series(20.0, index=dates)

    with_constant = (
        BaselineFeatureBuilder().build(index_returns, panel_with_constant, vix_close).features
    )
    without_constant = (
        BaselineFeatureBuilder().build(index_returns, panel_without_constant, vix_close).features
    )

    overlap = np.isfinite(ticker_a) & np.isfinite(ticker_b)
    assert int(overlap.sum()) >= 30
    direct_r = float(np.corrcoef(ticker_a[overlap], ticker_b[overlap])[0, 1])
    row = with_constant.iloc[-1]
    assert row["corr_mean_60"] == pytest.approx(direct_r, rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    assert row["corr_eig1_60"] == pytest.approx(
        1.0 + abs(direct_r), rel=0.0, abs=EXACT_ORACLE_ABS_TOL
    )
    assert np.array_equal(with_constant.to_numpy(), without_constant.to_numpy(), equal_nan=True)


def test_minimum_overlap_boundary_and_undefined_pair_zero_fill() -> None:
    """Given small fixtures with corr_min_obs=3 and corr_min_obs=4 where ticker
    eligibilities and pair overlaps sit exactly at or one below the threshold.
    When correlation features are computed.
    Then overlap equal to corr_min_obs defines a pair, overlap corr_min_obs-1 leaves
    it undefined with matrix off-diagonal zero (mean uses defined pairs only), and no
    defined pair yields NaN for both correlation features.
    """
    length = 60
    dates = _dates(length)
    index_returns = pd.Series(np.linspace(-0.01, 0.02, length), index=dates)
    vix_close = pd.Series(20.0, index=dates)

    a_values = np.full(length, np.nan)
    b_values = np.full(length, np.nan)
    c_values = np.full(length, np.nan)
    a_values[20:25] = [0.01, 0.02, 0.03, 0.04, 0.05]
    b_values[20:23] = [0.02, 0.01, 0.04]
    b_values[[25, 26]] = [0.03, 0.05]
    c_values[5:10] = [0.03, 0.01, 0.02, 0.05, 0.04]
    panel = pd.DataFrame({"A": a_values, "B": b_values, "C": c_values}, index=dates)

    frame3 = (
        BaselineFeatureBuilder(config=BaselineFeatureConfig(corr_min_obs=3))
        .build(index_returns, panel, vix_close)
        .features
    )
    direct_r = float(np.corrcoef(a_values[20:23], b_values[20:23])[0, 1])
    row3 = frame3.iloc[-1]
    assert row3["corr_mean_60"] == pytest.approx(direct_r, rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    # C has no defined pair, so it contributes an isolated diagonal 1 and zero
    # off-diagonal entries; the leading eigenvalue remains that of the A-B block.
    expected_eig = 1.0 + abs(direct_r)
    assert row3["corr_eig1_60"] == pytest.approx(expected_eig, rel=0.0, abs=EXACT_ORACLE_ABS_TOL)

    frame4 = (
        BaselineFeatureBuilder(config=BaselineFeatureConfig(corr_min_obs=4))
        .build(index_returns, panel, vix_close)
        .features
    )
    row4 = frame4.iloc[-1]
    assert np.isnan(row4["corr_mean_60"])
    assert np.isnan(row4["corr_eig1_60"])

    # B now overlaps A on only 2 dates, below the minimum of 3, while both
    # tickers still have at least 3 finite observations in the window.
    b_below = np.full(length, np.nan)
    b_below[20:22] = [0.02, 0.01]
    b_below[[25, 26, 27]] = [0.03, 0.05, 0.01]
    below_panel = pd.DataFrame({"A": a_values, "B": b_below}, index=dates)
    frame_below = (
        BaselineFeatureBuilder(config=BaselineFeatureConfig(corr_min_obs=3))
        .build(index_returns, below_panel, vix_close)
        .features
    )
    below_row = frame_below.iloc[-1]
    assert np.isfinite(a_values).sum() >= 3
    assert np.isfinite(b_below).sum() >= 3
    assert np.isnan(below_row["corr_mean_60"])
    assert np.isnan(below_row["corr_eig1_60"])


def test_tiny_panel_with_zero_or_one_ticker_yields_nan_correlation_features() -> None:
    """Given panels with zero tickers and with one varying ticker.
    When baseline features are built.
    Then both correlation features are NaN on every full-window row while volatility
    and VIX remain finite, and row_mask is false wherever correlation is required.
    """
    length = 70
    index_returns, _, vix_close, dates = _valid_inputs(length)
    empty_panel = pd.DataFrame(index=dates)
    one_ticker_panel = pd.DataFrame({"A": np.sin(np.arange(length) / 3.0)}, index=dates)

    for panel in (empty_panel, one_ticker_panel):
        result = BaselineFeatureBuilder().build(index_returns, panel, vix_close)
        frame = result.features
        assert tuple(frame.columns) == BASELINE_FEATURE_COLUMNS
        assert frame["corr_mean_60"].isna().all()
        assert frame["corr_eig1_60"].isna().all()
        assert np.isfinite(frame.iloc[-1]["rv20"])
        assert np.isfinite(frame.iloc[-1]["rv60"])
        assert np.isfinite(frame.iloc[-1]["vix_log"])
        assert not bool(result.row_mask.iloc[-1])


def test_vix_forward_fill_limit_no_backfill_and_zero_limit() -> None:
    """Given a VIX series observed only on two calendar dates with gaps before and
    after them.
    When vix_log is built with forward-fill limits 2 and 0.
    Then missing sessions fill only from past observations for at most the limit,
    rows beyond the limit and before the first observation are NaN, no future value
    is backfilled, and limit zero performs no filling.
    """
    length = 15
    dates = _dates(length)
    index_returns, panel_returns, _, _ = _valid_inputs(length)
    vix_close = pd.Series([20.0, 25.0], index=[dates[3], dates[8]])

    frame_limit_2 = (
        BaselineFeatureBuilder(config=BaselineFeatureConfig(vix_ffill_limit=2))
        .build(index_returns, panel_returns, vix_close)
        .features
    )
    vix2 = frame_limit_2["vix_log"]

    assert np.isnan(vix2.iloc[:3]).all()
    assert vix2.iloc[3] == pytest.approx(np.log(20.0), rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    assert vix2.iloc[4] == pytest.approx(np.log(20.0), rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    assert vix2.iloc[5] == pytest.approx(np.log(20.0), rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    assert np.isnan(vix2.iloc[6])
    assert np.isnan(vix2.iloc[7])
    assert vix2.iloc[8] == pytest.approx(np.log(25.0), rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    assert vix2.iloc[9] == pytest.approx(np.log(25.0), rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    assert vix2.iloc[10] == pytest.approx(np.log(25.0), rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    assert np.isnan(vix2.iloc[11:]).all()

    frame_limit_0 = (
        BaselineFeatureBuilder(config=BaselineFeatureConfig(vix_ffill_limit=0))
        .build(index_returns, panel_returns, vix_close)
        .features
    )
    vix0 = frame_limit_0["vix_log"]
    assert np.isnan(vix0.iloc[:3]).all()
    assert vix0.iloc[3] == pytest.approx(np.log(20.0), rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    assert np.isnan(vix0.iloc[4])
    assert vix0.iloc[8] == pytest.approx(np.log(25.0), rel=0.0, abs=EXACT_ORACLE_ABS_TOL)
    assert np.isnan(vix0.iloc[9])
    assert np.isnan(vix0.iloc[:3]).all()


def test_invalid_config_and_inputs_raise_clear_value_errors() -> None:
    """Given invalid baseline configs, duplicate/non-datetime/NaT/unsorted calendars,
    infinite values and non-positive VIX observations.
    When configs are constructed or features are built.
    Then each invalid case raises ValueError with a clear field or condition message.
    """
    invalid_configs = (
        {"vix_ffill_limit": -1},
        {"vix_ffill_limit": True},
        {"vix_ffill_limit": False},
        {"vix_ffill_limit": 1.5},
        {"corr_min_obs": 1},
        {"corr_min_obs": 61},
        {"corr_min_obs": True},
        {"corr_min_obs": False},
        {"corr_min_obs": 2.5},
    )
    for overrides in invalid_configs:
        with pytest.raises(ValueError):
            BaselineFeatureConfig(**overrides)  # type: ignore[arg-type]

    length = 70
    index_returns, panel_returns, vix_close, dates = _valid_inputs(length)
    builder = BaselineFeatureBuilder()

    duplicate_dates = dates[:10].append(dates[9:69])
    assert len(duplicate_dates) == length
    assert duplicate_dates.has_duplicates
    duplicate_index = pd.Series(index_returns.to_numpy(), index=duplicate_dates)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        builder.build(duplicate_index, panel_returns, vix_close)
    duplicate_panel_index = pd.DataFrame(
        panel_returns.to_numpy(), index=duplicate_dates, columns=panel_returns.columns
    )
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        builder.build(index_returns, duplicate_panel_index, vix_close)
    duplicate_vix_index = pd.Series(vix_close.to_numpy(), index=duplicate_dates)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        builder.build(index_returns, panel_returns, duplicate_vix_index)

    with pytest.raises(ValueError, match="DatetimeIndex"):
        builder.build(index_returns.reset_index(drop=True), panel_returns, vix_close)
    with pytest.raises(ValueError, match="DatetimeIndex|timestamp"):
        builder.build(
            index_returns,
            panel_returns,
            vix_close,
            timestamps=pd.Index(["not-a-timestamp"]),
        )
    nat_timestamps = dates.copy()
    nat_timestamps = nat_timestamps[:10].insert(3, pd.NaT)
    with pytest.raises(ValueError, match="[Nn]a[Tt]|null|invalid|timestamp"):
        builder.build(index_returns, panel_returns, vix_close, timestamps=nat_timestamps)
    with pytest.raises(ValueError, match="increas"):
        builder.build(index_returns, panel_returns, vix_close, timestamps=dates[::-1])

    inf_returns = index_returns.copy()
    inf_returns.iloc[25] = np.inf
    with pytest.raises(ValueError, match="infinite|inf"):
        builder.build(inf_returns, panel_returns, vix_close)

    inf_panel = panel_returns.copy()
    inf_panel.iloc[25, 1] = -np.inf
    with pytest.raises(ValueError, match="infinite|inf"):
        builder.build(index_returns, inf_panel, vix_close)

    inf_vix = vix_close.copy()
    inf_vix.iloc[25] = np.inf
    with pytest.raises(ValueError, match="infinite|inf"):
        builder.build(index_returns, panel_returns, inf_vix)

    zero_vix = vix_close.copy()
    zero_vix.iloc[25] = 0.0
    with pytest.raises(ValueError, match="positive"):
        builder.build(index_returns, panel_returns, zero_vix)
    negative_vix = vix_close.copy()
    negative_vix.iloc[25] = -3.0
    with pytest.raises(ValueError, match="positive"):
        builder.build(index_returns, panel_returns, negative_vix)


def test_non_mutation_determinism_and_output_copy() -> None:
    """Given deterministic input series, panel and VIX with the shortcut wrapper.
    When the builder runs twice and the returned output is mutated.
    Then inputs are unchanged, repeated results are bit-identical, the shortcut
    agrees with the builder, and mutating one result does not affect other results.
    """
    length = 90
    index_returns, panel_returns, vix_close, dates = _valid_inputs(length)
    index_returns.iloc[67] = np.nan
    vix_close.iloc[60:70] = np.nan
    index_original = index_returns.copy()
    panel_original = panel_returns.copy()
    vix_original = vix_close.copy()

    builder = BaselineFeatureBuilder()
    first = builder.build(index_returns, panel_returns, vix_close)
    second = builder.build(index_returns, panel_returns, vix_close)
    shortcut = build_baseline_features(
        index_returns,
        panel_returns,
        vix_close,
        config=BaselineFeatureConfig(),
    )

    assert isinstance(first, BaselineFeatureResult)
    assert first.features.equals(second.features)
    assert first.features.to_numpy(dtype=float).tobytes() == (
        second.features.to_numpy(dtype=float).tobytes()
    )
    assert first.row_mask.equals(second.row_mask)
    assert first.features.equals(shortcut.features)
    assert first.row_mask.equals(shortcut.row_mask)
    assert first.features.index.equals(dates)
    assert index_returns.equals(index_original)
    assert panel_returns.equals(panel_original)
    assert vix_close.equals(vix_original)
    assert first.features is not second.features
    assert first.row_mask is not second.row_mask

    first.features.iloc[-1, 0] = 12345.0
    first.row_mask.iloc[-1] = not bool(first.row_mask.iloc[-1])
    fresh = builder.build(index_returns, panel_returns, vix_close)
    assert np.array_equal(
        fresh.features.to_numpy(dtype=float),
        second.features.to_numpy(dtype=float),
        equal_nan=True,
    )
    assert fresh.row_mask.equals(second.row_mask)


def test_truncation_and_future_poisoning_causality_for_all_features() -> None:
    """Given seeded baseline inputs with all seven features finite after warm-up.
    When future rows are removed from all inputs or from the panel alone, or when
    future index, panel and VIX values are poisoned with NaN or finite extremes.
    Then every feature column and row_mask at dates <= each cutoff is bit-identical
    to the baseline, while a future poisoned row changes the later output.
    """
    length = 140
    rng = np.random.default_rng(20261224)
    dates = _dates(length)
    index_returns = pd.Series(rng.normal(scale=0.01, size=length), index=dates)
    panel_values = rng.normal(scale=0.01, size=(length, 6))
    panel_returns = pd.DataFrame(
        panel_values, index=dates, columns=[f"T{index}" for index in range(6)]
    )
    vix_values = 18.0 + rng.uniform(0.0, 3.0, size=length)
    vix_values[[62, 105]] = np.nan
    vix_close = pd.Series(vix_values, index=dates)
    config = BaselineFeatureConfig(vix_ffill_limit=3, corr_min_obs=30)
    baseline = BaselineFeatureBuilder(config=config).build(index_returns, panel_returns, vix_close)
    baseline_values = baseline.features.to_numpy(dtype=float)

    for cutoff in (75, 110):
        assert np.isfinite(baseline_values[cutoff]).all()
        expected_values = baseline_values[: cutoff + 1]
        expected_mask = baseline.row_mask.to_numpy()[: cutoff + 1]

        truncated = BaselineFeatureBuilder(config=config).build(
            index_returns.iloc[: cutoff + 1],
            panel_returns.iloc[: cutoff + 1],
            vix_close.iloc[: cutoff + 1],
            timestamps=dates[: cutoff + 1],
        )
        assert truncated.features.index.equals(dates[: cutoff + 1])
        assert truncated.features.to_numpy(dtype=float).tobytes() == expected_values.tobytes()
        assert truncated.row_mask.to_numpy().tolist() == expected_mask.tolist()

        panel_truncated = BaselineFeatureBuilder(config=config).build(
            index_returns,
            panel_returns.iloc[: cutoff + 1],
            vix_close,
            timestamps=dates,
        )
        assert panel_truncated.features.index.equals(dates)
        prefix = panel_truncated.features.to_numpy(dtype=float)[: cutoff + 1]
        assert prefix.tobytes() == expected_values.tobytes()
        assert panel_truncated.row_mask.to_numpy()[: cutoff + 1].tolist() == expected_mask.tolist()

        for poisoned_name in ("index", "panel", "vix"):
            for poison in ("nan", "extreme"):
                poisoned_index = index_returns.copy()
                poisoned_panel = panel_returns.copy()
                poisoned_vix = vix_close.copy()
                future = np.arange(length) > cutoff
                if poisoned_name == "index":
                    if poison == "nan":
                        poisoned_index.iloc[future] = np.nan
                    else:
                        alternating = np.where(np.arange(int(future.sum())) % 2 == 0, 1e6, -1e6)
                        poisoned_index.iloc[future] = alternating
                elif poisoned_name == "panel":
                    if poison == "nan":
                        poisoned_panel.iloc[future, :] = np.nan
                    else:
                        alternating = np.where(
                            np.arange(int(future.sum() * 6)) % 2 == 0, 1e6, -1e6
                        ).reshape(int(future.sum()), 6)
                        poisoned_panel.iloc[future, :] = alternating
                else:
                    if poison == "nan":
                        poisoned_vix.iloc[future] = np.nan
                    else:
                        poisoned_vix.iloc[future] = 1e6

                result = BaselineFeatureBuilder(config=config).build(
                    poisoned_index,
                    poisoned_panel,
                    poisoned_vix,
                    timestamps=dates,
                )
                prefix = result.features.to_numpy(dtype=float)[: cutoff + 1]
                assert prefix.tobytes() == expected_values.tobytes(), (
                    poisoned_name,
                    poison,
                    cutoff,
                )
                assert result.row_mask.to_numpy()[: cutoff + 1].tolist() == expected_mask.tolist()
                future_slice = result.features.to_numpy(dtype=float)[cutoff + 1 :]
                baseline_future = baseline_values[cutoff + 1 :]
                assert not np.array_equal(future_slice, baseline_future, equal_nan=True)

    # A single change at t+1 cannot alter the row ending at t.
    cutoff = 80
    altered_index = index_returns.copy()
    altered_panel = panel_returns.copy()
    altered_vix = vix_close.copy()
    altered_index.iloc[cutoff + 1] = 1e6
    altered_panel.iloc[cutoff + 1, :] = 1e6
    altered_vix.iloc[cutoff + 1] = 1e6
    altered = BaselineFeatureBuilder(config=config).build(altered_index, altered_panel, altered_vix)
    assert (
        altered.features.to_numpy(dtype=float)[cutoff].tobytes()
        == baseline_values[cutoff].tobytes()
    )


def test_row_mask_true_iff_all_seven_features_finite_and_exact_columns() -> None:
    """Given inputs that produce both valid and incomplete-feature rows.
    When baseline features are built.
    Then the frame has exactly the seven frozen columns in order, the bool row_mask
    is aligned to the dates, and it is true exactly where all seven features are finite.
    """
    length = 110
    index_returns, panel_returns, vix_close, dates = _valid_inputs(length)
    index_returns.iloc[85] = np.nan
    vix_close.iloc[95:110] = np.nan
    result = BaselineFeatureBuilder(
        config=BaselineFeatureConfig(vix_ffill_limit=2, corr_min_obs=30)
    ).build(index_returns, panel_returns, vix_close)

    frame = result.features
    mask = result.row_mask
    assert list(frame.columns) == list(BASELINE_FEATURE_COLUMNS)
    assert len(frame) == length
    assert frame.index.equals(dates)
    assert mask.index.equals(frame.index)
    assert mask.dtype == bool
    expected = np.isfinite(frame.to_numpy(dtype=float)).all(axis=1)
    assert mask.to_numpy().tolist() == expected.tolist()
    assert bool(mask.iloc[60])
    assert not bool(mask.iloc[0])
    assert not bool(mask.iloc[-1])


def test_realistic_panel_runtime_within_benchmark_budget() -> None:
    """Given a deterministic realistic synthetic panel of 583 tickers by 120 sessions.
    When the default baseline builder computes all seven features with BLAS pools
    capped at one thread to avoid host-contention oversubscription.
    Then the build completes within budget_seconds_per_case from the recorded
    Phase 1 benchmark report and emits finite final-row features.
    """
    benchmark = json.loads((ROOT / "reports" / "phase1_benchmark.json").read_text(encoding="utf-8"))
    budget = float(benchmark["budget_seconds_per_case"])
    assert budget > 0.0

    rng = np.random.default_rng(20261224)
    ticker_count = 583
    session_count = 120
    dates = _dates(session_count)
    factors = rng.normal(size=(session_count, 1))
    panel_values = 0.3 * factors + 0.95 * rng.normal(size=(session_count, ticker_count))
    panel_returns = pd.DataFrame(
        panel_values,
        index=dates,
        columns=[f"T{index}" for index in range(ticker_count)],
    )
    index_returns = pd.Series(rng.normal(scale=0.01, size=session_count), index=dates)
    vix_close = pd.Series(rng.uniform(12.0, 30.0, size=session_count), index=dates)

    with threadpool_limits(limits=1):
        start = time.perf_counter()
        result = BaselineFeatureBuilder().build(index_returns, panel_returns, vix_close)
        elapsed = time.perf_counter() - start

    assert elapsed < budget, f"baseline build took {elapsed:.3f}s, budget={budget:.3f}s"
    assert result.features.shape == (session_count, len(BASELINE_FEATURE_COLUMNS))
    assert bool(result.row_mask.iloc[-1])
