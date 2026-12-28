"""Causal exploratory earnings-conditioned extensions for Phase 2.

These columns are exploratory only and never enter the frozen primary test
(``ANALYSIS_PLAN`` §5). Every feature at session ``t`` is derived from
announcement records known by the close of ``t`` (``announcement_date < t``, or
``announcement_date == t`` with ``session_used != "after_close"``). Trailing
counts use the effective session at or before ``t``; the pre-effective
indicator uses records already known by the close of ``t`` whose effective
session is later than ``t``. Post-close announcements dated ``t`` become known
only at the next session, so they never affect row ``t``. No future
announcement can alter a past row.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tda_engine.features.baseline import BASELINE_FEATURE_COLUMNS

EARNINGS_BASE_COLUMNS: tuple[str, ...] = (
    "earnings_count_1d",
    "earnings_count_5d",
    "earnings_count_20d",
    "earnings_density_20d",
    "earnings_event_today",
    "earnings_post_5d",
    "earnings_pre_effective_1d",
)
EARNINGS_INTERACTION_SOURCE: tuple[tuple[str, str, str], ...] = (
    (
        "earnings_density_20d_x_rv20",
        "earnings_density_20d",
        "rv20",
    ),
    (
        "earnings_density_20d_x_vix_log",
        "earnings_density_20d",
        "vix_log",
    ),
    (
        "earnings_density_20d_x_csd_ar1_60",
        "earnings_density_20d",
        "csd_ar1_60",
    ),
)
EARNINGS_INTERACTION_COLUMNS: tuple[str, ...] = tuple(
    name for name, _, _ in EARNINGS_INTERACTION_SOURCE
)
EARNINGS_METADATA_COLUMNS: tuple[str, ...] = (
    "mask_earnings_base",
    "mask_earnings_with_baseline",
)
EARNINGS_EXPLORATORY_COLUMNS: tuple[str, ...] = (
    *EARNINGS_BASE_COLUMNS,
    *EARNINGS_INTERACTION_COLUMNS,
)


@dataclass(frozen=True)
class EarningsFeatureBuild:
    """Aligned exploratory earnings feature table plus audit metadata."""

    features: pd.DataFrame
    stats: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_calendar(calendar: object) -> pd.DatetimeIndex:
    if not isinstance(calendar, pd.DatetimeIndex):
        raise ValueError("calendar must be a DatetimeIndex")
    if calendar.isna().any():
        raise ValueError("calendar must not contain NaT")
    if calendar.has_duplicates:
        raise ValueError("calendar must not contain duplicate dates")
    if not calendar.is_monotonic_increasing:
        raise ValueError("calendar must be increasing")
    if calendar.empty:
        raise ValueError("calendar must contain at least one session")
    return calendar.copy()


def _validate_earnings(earnings: object) -> pd.DataFrame:
    if not isinstance(earnings, pd.DataFrame):
        raise ValueError("earnings must be a pandas DataFrame")
    required = {"ticker", "announcement_date", "effective_date", "session_used"}
    missing = required.difference(earnings.columns)
    if missing:
        raise ValueError(f"earnings missing required columns: {sorted(missing)}")
    working = earnings.loc[:, list(required)].copy()
    working["ticker"] = working["ticker"].astype(str)
    for column in ("announcement_date", "effective_date"):
        try:
            working[column] = pd.to_datetime(working[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{column} must contain valid dates") from exc
    working["session_used"] = working["session_used"].fillna("unknown").astype(str)
    return working


def _validate_baseline(baseline_features: object, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    if not isinstance(baseline_features, pd.DataFrame):
        raise ValueError("baseline_features must be a pandas DataFrame")
    missing = set(EARNINGS_INTERACTION_SOURCE[i][2] for i in range(3)).difference(
        baseline_features.columns
    )
    if missing:
        raise ValueError(f"baseline_features missing required columns: {sorted(missing)}")
    if (
        baseline_features.index.has_duplicates
        or not baseline_features.index.is_monotonic_increasing
    ):
        raise ValueError("baseline_features index must be unique and increasing")
    aligned = baseline_features.reindex(calendar)
    values = aligned.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("baseline_features must not contain infinite values")
    return aligned


def build_earnings_features(
    earnings: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    eligible_tickers: Collection[str] | None = None,
    baseline_features: pd.DataFrame | None = None,
) -> EarningsFeatureBuild:
    """Build causal exploratory earnings density and event-window features.

    Announcements are aligned to the first calendar session at or after their
    ``effective_date``. Trailing counts use sessions ``t-19..t`` (inclusive)
    and never look forward. The pre-effective count uses announcements known
    by the close of ``t``: records dated before ``t``, or dated ``t`` with a
    session timing other than ``after_close``; post-close records dated ``t``
    only become known at the next session. Interactions multiply trailing
    announcement density by the contemporaneous frozen baseline columns and
    are NaN when the baseline row is unavailable.
    """
    sessions = _validate_calendar(calendar)
    frame = _validate_earnings(earnings)
    original_rows = int(len(frame))
    if "effective_date_missing" in earnings.columns:
        missing_mask = earnings.loc[:, "effective_date_missing"].fillna(False).astype(bool)
        frame = frame.loc[~missing_mask.to_numpy()].reset_index(drop=True)
    missing_effective_rows = int(frame["effective_date"].isna().sum())
    frame = frame.loc[frame["effective_date"].notna()].reset_index(drop=True)
    if eligible_tickers is not None:
        eligible = {str(item) for item in eligible_tickers}
        if not eligible:
            raise ValueError("eligible_tickers must not be empty when provided")
        universe_size = len(eligible)
        filtered = frame.loc[frame["ticker"].isin(eligible)].reset_index(drop=True)
    else:
        universe_size = int(frame["ticker"].nunique())
        filtered = frame.reset_index(drop=True)
    if universe_size <= 0:
        raise ValueError("earnings must contain at least one eligible ticker")
    dated = filtered["announcement_date"].notna() & filtered["effective_date"].notna()
    if bool(
        (filtered.loc[dated, "announcement_date"] > filtered.loc[dated, "effective_date"]).any()
    ):
        raise ValueError("announcement_date must not be after effective_date")
    before_calendar_dropped = 0
    after_calendar_dropped = 0
    first_session = sessions[0]
    last_session = sessions[-1]
    values = np.asarray(sessions.to_numpy(), dtype="datetime64[ns]")
    effective_ns = np.asarray(filtered["effective_date"].to_numpy(), dtype="datetime64[ns]")
    announce_ns = np.asarray(filtered["announcement_date"].to_numpy(), dtype="datetime64[ns]")

    effective_positions = np.searchsorted(values, effective_ns, side="left")
    first_ns = np.datetime64(first_session.to_datetime64(), "ns")
    last_ns_calendar = np.datetime64(last_session.to_datetime64(), "ns")
    before_calendar_mask = effective_ns < first_ns
    after_calendar_mask = effective_ns > last_ns_calendar
    valid_effective = ~before_calendar_mask & ~after_calendar_mask
    before_calendar_dropped = int(np.sum(before_calendar_mask))
    after_calendar_dropped = int(np.sum(after_calendar_mask))

    counts = np.zeros(len(sessions), dtype=float)
    event_positions = effective_positions[valid_effective & (effective_positions < len(sessions))]
    np.add.at(counts, event_positions, 1.0)

    pre_counts = np.zeros(len(sessions), dtype=float)
    valid_announce = ~pd.isna(filtered["announcement_date"]).to_numpy()
    after_close = filtered["session_used"].astype(str).eq("after_close").to_numpy()
    last_ns = np.datetime64(last_session.to_datetime64(), "ns")
    for position in np.flatnonzero(valid_announce):
        announcement_value = announce_ns[position]
        if announcement_value > last_ns:
            continue
        effective_value = effective_ns[position]
        # Records known by the close of a session: post-close records dated t
        # are only known from the next session onward.
        if after_close[position]:
            start = int(np.searchsorted(values, announcement_value, side="right"))
        else:
            start = int(np.searchsorted(values, announcement_value, side="left"))
        end = int(np.searchsorted(values, effective_value, side="left"))
        if end > len(sessions):
            end = len(sessions)
        if start < end:
            pre_counts[start:end] += 1.0

    def _trailing_sum(width: int) -> np.ndarray:
        output = np.empty_like(counts)
        cumulative = np.concatenate([[0.0], np.cumsum(counts)])
        for position in range(len(counts)):
            start = max(0, position - width + 1)
            output[position] = cumulative[position + 1] - cumulative[start]
        return output

    count_1d = counts
    count_5d = _trailing_sum(5)
    count_20d = _trailing_sum(20)
    density = count_20d / float(universe_size)

    base = pd.DataFrame(
        {
            "earnings_count_1d": count_1d,
            "earnings_count_5d": count_5d,
            "earnings_count_20d": count_20d,
            "earnings_density_20d": density,
            "earnings_event_today": (count_1d > 0.0).astype(float),
            "earnings_post_5d": (count_5d > 0.0).astype(float),
            "earnings_pre_effective_1d": pre_counts,
        },
        index=sessions,
    )

    interactions: dict[str, np.ndarray] = {}
    if baseline_features is None:
        for name, _, _ in EARNINGS_INTERACTION_SOURCE:
            interactions[name] = np.full(len(sessions), np.nan, dtype=float)
    else:
        baseline = _validate_baseline(baseline_features, sessions)
        for name, left, right in EARNINGS_INTERACTION_SOURCE:
            left_values = base[left].to_numpy(dtype=float)
            right_values = baseline[right].to_numpy(dtype=float)
            interactions[name] = left_values * right_values

    features = base.copy()
    for name in EARNINGS_INTERACTION_COLUMNS:
        features[name] = interactions[name]
    base_mask = np.isfinite(features[list(EARNINGS_BASE_COLUMNS)].to_numpy(dtype=float)).all(axis=1)
    with_baseline_mask = base_mask & np.isfinite(
        features[list(EARNINGS_INTERACTION_COLUMNS)].to_numpy(dtype=float)
    ).all(axis=1)
    features["mask_earnings_base"] = base_mask
    features["mask_earnings_with_baseline"] = with_baseline_mask

    stats = {
        "input_rows": original_rows,
        "rows_missing_effective_date": missing_effective_rows,
        "rows_after_ticker_filter": int(len(filtered)),
        "rows_dropped_before_calendar": before_calendar_dropped,
        "rows_dropped_after_calendar": after_calendar_dropped,
        "eligible_universe_size": int(universe_size),
        "announcements_counted": int(event_positions.size),
        "pre_effective_announcements": int(pre_counts.sum()),
        "first_effective_date": (
            str(filtered.loc[valid_effective, "effective_date"].min().date())
            if bool(valid_effective.any())
            else None
        ),
        "last_effective_date": (
            str(filtered.loc[valid_effective, "effective_date"].max().date())
            if bool(valid_effective.any())
            else None
        ),
    }
    metadata = {
        "tier": "exploratory",
        "primary_test_allowed": False,
        "features_schema": "phase2_earnings_exploratory",
        "baseline_required_columns": sorted(
            {source for _, _, source in EARNINGS_INTERACTION_SOURCE}
        ),
        "frozen_baseline_columns": list(BASELINE_FEATURE_COLUMNS),
    }
    return EarningsFeatureBuild(features=features, stats=stats, metadata=metadata)
