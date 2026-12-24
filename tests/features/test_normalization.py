"""Feature: Causal trailing robust normalization for Phase 1 features.

Covers exact median/IQR z-scores, mean/std fallback when IQR is zero, exact
min_periods/warm-up behavior, input validation, non-mutation and strict
causal (trailing-only) behavior.
"""

from __future__ import annotations

import numpy as np
import pytest

from tda_engine.features.normalization import trailing_robust_z

# Exact rational oracles differ only by a few binary64 ULPs (~2e-16).
EXACT_ORACLE_ABS_TOL = 1e-15


def test_robust_z_exact_median_iqr_oracle() -> None:
    """Given a five-point sequence 0, 1, 2, 3, 4 and a lookback of five.
    When trailing_robust_z is computed with default full-lookback min_periods.
    Then the first four rows are NaN and row four equals (4 - median 2) / IQR 2 = 1.
    """
    result = trailing_robust_z(np.arange(5, dtype=float), lookback=5)

    assert np.all(np.isnan(result[:4]))
    assert result[4] == 1.0
    assert result.flags.writeable is False


def test_robust_z_multiple_windows_use_linear_quantiles() -> None:
    """Given a six-point sequence and a four-point lookback.
    When trailing_robust_z is computed over two complete trailing windows.
    Then each z-score matches the exact median and linear-interpolated IQR oracle.
    """
    values = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])

    result = trailing_robust_z(values, lookback=4)

    # window [0, 2, 4, 6]: median 3, Q1 1.5, Q3 4.5, IQR 3
    # window [2, 4, 6, 8]: median 5, Q1 3.5, Q3 6.5, IQR 3
    # window [4, 6, 8, 10]: median 7, Q1 5.5, Q3 8.5, IQR 3
    assert np.all(np.isnan(result[:3]))
    assert result[3:] == pytest.approx([1.0, 1.0, 1.0], rel=0.0, abs=EXACT_ORACLE_ABS_TOL)


def test_robust_z_falls_back_to_mean_std_when_iqr_is_zero() -> None:
    """Given [10, 10, 10, 10, 14] where Q1 = Q3 = 10 so IQR is zero.
    When trailing_robust_z is computed over the full five-point window.
    Then the final z-score uses trailing population mean/std ddof=0.
    """
    values = np.array([10.0, 10.0, 10.0, 10.0, 14.0])

    result = trailing_robust_z(values, lookback=5)

    expected = (14.0 - 10.8) / np.std(values, ddof=0)
    assert np.all(np.isnan(result[:4]))
    assert result[4] == pytest.approx(expected, rel=0.0, abs=EXACT_ORACLE_ABS_TOL)


def test_robust_z_is_nan_when_iqr_and_std_are_both_zero() -> None:
    """Given a constant series where robust IQR and mean/std fallback dispersion are zero.
    When trailing_robust_z is computed with a three-point lookback.
    Then every row is NaN rather than a silently fabricated zero.
    """
    result = trailing_robust_z(np.full(6, 5.0), lookback=3)

    assert np.all(np.isnan(result))


def test_robust_z_min_periods_counts_finite_observations_only() -> None:
    """Given series containing NaNs and an explicit min_periods.
    When trailing_robust_z is computed with lookback 5 and min_periods 3.
    Then rows with fewer than three finite observations are NaN and later rows use
    only the finite observations in the trailing window.
    """
    values = np.array([1.0, np.nan, 3.0, np.nan, 5.0])

    result = trailing_robust_z(values, lookback=5, min_periods=3)

    assert np.all(np.isnan(result[:4]))
    # window finite values [1, 3, 5]: median 3, Q1 2, Q3 4, IQR 2.
    assert result[4] == 1.0

    partial = trailing_robust_z(np.array([1.0, np.nan, 3.0]), lookback=3, min_periods=2)
    assert np.isnan(partial[0])
    assert np.isnan(partial[1])
    # finite window [1, 3] at t=2: median 2, Q1 1.5, Q3 2.5, IQR 1.
    assert partial[2] == 1.0


def test_robust_z_current_nan_propagates_nan() -> None:
    """Given a series whose current observation is NaN inside another finite window.
    When trailing_robust_z is computed.
    Then the current output row is NaN while later finite rows can still normalize.
    """
    values = np.array([1.0, 2.0, np.nan, 4.0])

    result = trailing_robust_z(values, lookback=3, min_periods=2)

    assert np.isnan(result[2])
    assert np.isfinite(result[3])


def test_robust_z_changing_future_does_not_change_past_rows() -> None:
    """Given a seeded series and a modified copy where all values after index k change.
    When trailing_robust_z is computed for both with lookback 7.
    Then rows through k are bit-identical and no future value leaks backward.
    """
    rng = np.random.default_rng(20261224)
    values = rng.normal(size=30)
    modified = values.copy()
    cutoff = 15
    modified[cutoff + 1 :] = 1e6

    baseline = trailing_robust_z(values, lookback=7, min_periods=4)
    changed = trailing_robust_z(modified, lookback=7, min_periods=4)

    assert baseline[: cutoff + 1].tobytes() == changed[: cutoff + 1].tobytes()


def test_robust_z_changing_past_affects_only_subsequent_lookback_rows() -> None:
    """Given a seeded series and a copy with one changed observation at index k.
    When trailing_robust_z is computed for both with lookback 7.
    Then rows before k and rows at or after k + 7 are bit-identical, while at least
    one row in [k, k + 6] changes.
    """
    rng = np.random.default_rng(99)
    values = rng.normal(size=30)
    modified = values.copy()
    changed_index = 10
    modified[changed_index] += 100.0

    baseline = trailing_robust_z(values, lookback=7, min_periods=4)
    changed = trailing_robust_z(modified, lookback=7, min_periods=4)

    assert baseline[:changed_index].tobytes() == changed[:changed_index].tobytes()
    assert baseline[changed_index + 7 :].tobytes() == changed[changed_index + 7 :].tobytes()
    affected = baseline[changed_index : changed_index + 7]
    affected_changed = changed[changed_index : changed_index + 7]
    assert affected.tobytes() != affected_changed.tobytes()


def test_robust_z_never_uses_centered_or_partial_initial_windows() -> None:
    """Given a non-trivial series and a lookback of five.
    When trailing_robust_z is computed.
    Then the first four rows are NaN (no partial/centered) and a future outlier
    cannot influence earlier z-scores.
    """
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
    baseline = trailing_robust_z(values, lookback=5)
    future_changed = trailing_robust_z(np.array([1.0, 2.0, 3.0, 4.0, 5.0, -100.0]), lookback=5)

    assert np.all(np.isnan(baseline[:4]))
    assert baseline[:5].tobytes() == future_changed[:5].tobytes()


def test_robust_z_does_not_mutate_input_and_validates_arguments() -> None:
    """Given invalid series, non-finite values and invalid lookback/min_periods.
    When trailing_robust_z is called with each invalid input.
    Then it raises ValueError with the documented field and never mutates valid input.
    """
    values = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
    original = values.copy()

    result = trailing_robust_z(values, lookback=3, min_periods=2)

    assert np.array_equal(values, original, equal_nan=True)
    assert values.tobytes() == original.tobytes()
    assert result.flags.writeable is False

    with pytest.raises(ValueError, match="1D"):
        trailing_robust_z(np.ones((2, 3)), lookback=2)
    with pytest.raises(ValueError, match="infinite"):
        trailing_robust_z([1.0, np.inf, 2.0], lookback=2)
    with pytest.raises(ValueError, match="real numeric"):
        trailing_robust_z(["a", "b"], lookback=2)
    with pytest.raises(ValueError, match="real numeric"):
        trailing_robust_z([True, False], lookback=2)
    with pytest.raises(ValueError, match="lookback"):
        trailing_robust_z([1.0, 2.0], lookback=0)
    with pytest.raises(ValueError, match="min_periods"):
        trailing_robust_z([1.0, 2.0, 3.0], lookback=3, min_periods=0)
    with pytest.raises(ValueError, match="min_periods"):
        trailing_robust_z([1.0, 2.0, 3.0], lookback=3, min_periods=4)
