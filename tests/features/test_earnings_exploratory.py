"""Feature: Phase 2 exploratory earnings-conditioned extensions (causal)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tda_engine.features.earnings import (
    EARNINGS_BASE_COLUMNS,
    EARNINGS_EXPLORATORY_COLUMNS,
    EARNINGS_INTERACTION_COLUMNS,
    EARNINGS_METADATA_COLUMNS,
    build_earnings_features,
)


def _calendar() -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-02", periods=12)


def _earnings() -> pd.DataFrame:
    dates = _calendar()
    return pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "AAA", "CCC", "AAA"],
            "announcement_date": pd.to_datetime([dates[1], dates[2], dates[4], dates[6], dates[8]]),
            "effective_date": pd.to_datetime([dates[2], dates[2], dates[4], dates[7], dates[9]]),
            "session_used": [
                "after_close",
                "before_open",
                "before_open",
                "after_close",
                "after_close",
            ],
        }
    )


def test_earnings_features_are_causal_aligned_and_known_by_hand() -> None:
    """Given a small announcement table on a trading calendar.
    When exploratory earnings features are built.
    Then trailing counts, density, pre/post indicators and interactions follow
    the effective-date alignment and only announcements known at ``t``.
    """
    dates = _calendar()
    earnings = _earnings()
    baseline = pd.DataFrame(
        {
            "rv20": np.arange(len(dates), dtype=float) + 1.0,
            "vix_log": np.full(len(dates), 3.0),
            "csd_ar1_60": np.linspace(-0.2, 0.2, len(dates)),
        },
        index=dates,
    )
    build = build_earnings_features(
        earnings,
        dates,
        eligible_tickers=("AAA", "BBB", "CCC"),
        baseline_features=baseline,
    )
    features = build.features
    assert list(features.columns) == [
        *EARNINGS_BASE_COLUMNS,
        *EARNINGS_INTERACTION_COLUMNS,
        *EARNINGS_METADATA_COLUMNS,
    ]
    assert features.index.equals(dates)
    assert build.metadata["tier"] == "exploratory"
    assert build.metadata["primary_test_allowed"] is False

    # Effective events: dates[2] has two announcements (one after-close from
    # dates[1], one before-open), dates[4] one, dates[7] one, dates[9] one.
    assert features["earnings_count_1d"].tolist() == [0, 0, 2, 0, 1, 0, 0, 1, 0, 1, 0, 0]
    assert features["earnings_count_5d"].tolist() == [0, 0, 2, 2, 3, 3, 3, 2, 2, 2, 2, 2]
    assert features["earnings_count_20d"].tolist() == [
        0,
        0,
        2,
        2,
        3,
        3,
        3,
        4,
        4,
        5,
        5,
        5,
    ]
    assert features["earnings_density_20d"].tolist() == pytest.approx(
        np.asarray(features["earnings_count_20d"], dtype=float) / 3.0
    )
    assert features["earnings_event_today"].tolist() == [
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        0.0,
    ]
    assert features["earnings_post_5d"].tolist() == [
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
    ]
    # Post-close announcements dated dates[1], dates[6] and dates[8] take
    # effect at the next session and are only known after the close of their
    # announcement date, so none is pre-effective known by a session close.
    assert features["earnings_pre_effective_1d"].tolist() == [0.0] * len(dates)
    assert features["earnings_density_20d_x_rv20"].tolist() == pytest.approx(
        features["earnings_density_20d"].to_numpy(dtype=float)
        * baseline["rv20"].to_numpy(dtype=float)
    )
    assert features["earnings_density_20d_x_vix_log"].tolist() == pytest.approx(
        features["earnings_density_20d"].to_numpy(dtype=float) * 3.0
    )
    assert features["mask_earnings_base"].all()
    assert features["mask_earnings_with_baseline"].all()


def test_earnings_features_future_poisoning_and_truncation_invariance() -> None:
    """Given announcements known up to a cutoff plus future records.
    When future announcements are added or the table is truncated.
    Then rows at or before the cutoff are bit-identical and future rows change.
    """
    dates = _calendar()
    earnings = _earnings()
    baseline = pd.DataFrame(
        {"rv20": 20.0, "vix_log": 3.0, "csd_ar1_60": 0.1},
        index=dates,
    )
    baseline[:] = np.linspace(1.0, 12.0, len(dates))[:, None]
    base = build_earnings_features(
        earnings, dates, eligible_tickers=("AAA", "BBB", "CCC"), baseline_features=baseline
    )
    cutoff = dates[5]
    future = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "announcement_date": pd.to_datetime([dates[6], dates[7], dates[10]]),
            "effective_date": pd.to_datetime([dates[7], dates[8], dates[11]]),
            "session_used": ["after_close", "after_close", "after_close"],
        }
    )
    poisoned = build_earnings_features(
        pd.concat([earnings, future], ignore_index=True),
        dates,
        eligible_tickers=("AAA", "BBB", "CCC"),
        baseline_features=baseline,
    )
    prefix = dates <= cutoff
    assert (
        base.features.loc[prefix].to_numpy(dtype=float).tobytes()
        == poisoned.features.loc[prefix].to_numpy(dtype=float).tobytes()
    )
    assert not np.array_equal(
        base.features.loc[~prefix, EARNINGS_BASE_COLUMNS].to_numpy(dtype=float),
        poisoned.features.loc[~prefix, EARNINGS_BASE_COLUMNS].to_numpy(dtype=float),
    )
    truncated = build_earnings_features(
        earnings.loc[earnings["effective_date"] <= cutoff],
        dates,
        eligible_tickers=("AAA", "BBB", "CCC"),
        baseline_features=baseline,
    )
    assert (
        base.features.loc[prefix].to_numpy(dtype=float).tobytes()
        == truncated.features.loc[prefix].to_numpy(dtype=float).tobytes()
    )


def test_earnings_pre_effective_requires_known_by_close_and_never_leaks_after_close() -> None:
    """Given post-close announcements dated t and delayed-effective announcements.
    When features are built and an after-close announcement dated t is added.
    Then pre-effective counts only announcements known by the close of each
    session, and the added after-close record leaves row t unchanged while
    changing row t+1.
    """
    dates = _calendar()
    earnings = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "announcement_date": pd.to_datetime([dates[1], dates[4], dates[8]]),
            "effective_date": pd.to_datetime([dates[2], dates[7], dates[10]]),
            "session_used": ["after_close", "before_open", "after_close"],
        }
    )
    build = build_earnings_features(earnings, dates, eligible_tickers=("AAA", "BBB", "CCC"))
    features = build.features
    # AAA after_close at dates[1] -> effective dates[2]: never pre-effective.
    # BBB before_open at dates[4] -> effective dates[7]: pre-effective at 4,5,6.
    # CCC after_close at dates[8] -> known from dates[9], effective dates[10]:
    # pre-effective at dates[9] only.
    expected_pre = np.zeros(len(dates), dtype=float)
    expected_pre[[4, 5, 6, 9]] = 1.0
    assert features["earnings_pre_effective_1d"].to_numpy(dtype=float).tolist() == (
        expected_pre.tolist()
    )
    assert features["earnings_pre_effective_1d"].iloc[1] == 0.0
    assert features["earnings_count_1d"].iloc[2] == 1.0
    assert features["earnings_count_1d"].iloc[7] == 1.0
    assert features["earnings_count_1d"].iloc[10] == 1.0

    extra = pd.DataFrame(
        {
            "ticker": ["AAA"],
            "announcement_date": [dates[5]],
            "effective_date": [dates[6]],
            "session_used": ["after_close"],
        }
    )
    poisoned = build_earnings_features(
        pd.concat([earnings, extra], ignore_index=True),
        dates,
        eligible_tickers=("AAA", "BBB", "CCC"),
    )
    cutoff = dates[5]
    assert (
        build.features.loc[dates <= cutoff].to_numpy(dtype=float).tobytes()
        == poisoned.features.loc[dates <= cutoff].to_numpy(dtype=float).tobytes()
    )
    assert poisoned.features["earnings_count_1d"].iloc[6] == 1.0
    assert (
        poisoned.features.loc[dates == dates[6], "earnings_count_1d"].iloc[0]
        != build.features.loc[dates == dates[6], "earnings_count_1d"].iloc[0]
    )


def test_earnings_rejects_announcement_date_after_effective_date() -> None:
    """Given a malformed announcement dated after its effective session.
    When exploratory earnings features are built.
    Then the builder fails closed instead of leaking a future announcement
    into a past effective-session count.
    """
    dates = _calendar()
    malformed = pd.DataFrame(
        {
            "ticker": ["AAA"],
            "announcement_date": [dates[5]],
            "effective_date": [dates[2]],
            "session_used": ["after_close"],
        }
    )
    with pytest.raises(ValueError, match="announcement_date"):
        build_earnings_features(malformed, dates, eligible_tickers=("AAA",))
    future_only = pd.DataFrame(
        {
            "ticker": ["AAA"],
            "announcement_date": [dates[6]],
            "effective_date": [dates[6]],
            "session_used": ["before_open"],
        }
    )
    build = build_earnings_features(future_only, dates, eligible_tickers=("AAA",))
    cutoff = dates[5]
    assert build.features.loc[:cutoff, "earnings_count_1d"].sum() == 0.0
    assert build.features["earnings_count_1d"].iloc[6] == 1.0


def test_earnings_features_align_nonsession_effective_dates_and_exclude_outside_calendar() -> None:
    """Given effective dates that are not sessions, before the calendar or beyond it.
    When features are built.
    Then non-session dates roll forward, pre-calendar records are dropped before
    counting and post-calendar records are excluded.
    """
    dates = _calendar()
    earnings = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "announcement_date": pd.to_datetime(["2024-01-06", "2023-12-20", "2024-03-01"]),
            "effective_date": pd.to_datetime(["2024-01-08", "2023-12-29", "2024-03-01"]),
            "session_used": ["after_close", "after_close", "before_open"],
        }
    )
    build = build_earnings_features(earnings, dates, eligible_tickers=("AAA", "BBB", "CCC"))
    # 2024-01-06 is Saturday -> next session is Monday 2024-01-08 (dates[4]).
    assert build.features["earnings_count_1d"].iloc[4] == 1.0
    assert build.features["earnings_count_1d"].iloc[0] == 0.0
    assert build.features["earnings_count_1d"].sum() == 1.0
    assert build.features["earnings_pre_effective_1d"].sum() == 0.0
    assert build.stats["rows_dropped_before_calendar"] == 1
    assert build.stats["rows_dropped_after_calendar"] == 1
    assert build.stats["announcements_counted"] == 1


def test_earnings_features_masks_when_baseline_missing_and_invalid_inputs() -> None:
    """Given missing baseline rows or malformed inputs.
    When features are built.
    Then interactions are NaN with an explicit mask and invalid inputs raise.
    """
    dates = _calendar()
    earnings = _earnings()
    baseline = pd.DataFrame({"rv20": np.nan, "vix_log": 3.0, "csd_ar1_60": 0.1}, index=dates)
    build = build_earnings_features(
        earnings, dates, eligible_tickers=("AAA", "BBB", "CCC"), baseline_features=baseline
    )
    assert build.features["earnings_density_20d_x_rv20"].isna().all()
    assert build.features["earnings_density_20d_x_vix_log"].notna().all()
    assert not build.features["mask_earnings_with_baseline"].any()
    with pytest.raises(ValueError):
        build_earnings_features(earnings.drop(columns=["effective_date"]), dates)
    with pytest.raises(ValueError):
        build_earnings_features(earnings, dates[::-1])
    with pytest.raises(ValueError):
        build_earnings_features(earnings, pd.DatetimeIndex([dates[0], dates[0]]))
    duplicated = pd.concat([earnings, earnings.iloc[[0]]], ignore_index=True)
    assert len(EARNINGS_EXPLORATORY_COLUMNS) == 10
    build_earnings_features(duplicated, dates)
