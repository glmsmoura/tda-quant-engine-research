"""Deterministic drawdown-episode extraction for Phase 2 (ANALYSIS_PLAN §7.1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPISODE_COLUMNS: tuple[str, ...] = (
    "episode_id",
    "name",
    "shock_type",
    "peak_date",
    "trough_date",
    "recovery_date",
    "peak_price",
    "trough_price",
    "drawdown",
    "recovery_status",
    "provisional_confirmed",
)


@dataclass(frozen=True)
class ProvisionalEpisode:
    """Qualitative provisional episode row from ANALYSIS_PLAN §7.1."""

    name: str
    shock_type: str
    peak_period: str
    trough_period: str


PROVISIONAL_EPISODES: tuple[ProvisionalEpisode, ...] = (
    ProvisionalEpisode(
        "Global Financial Crisis", "Endogenous (credit/leverage unwind)", "2007-10", "2009-03"
    ),
    ProvisionalEpisode("Flash crash / recovery", "Mixed / event-driven", "2010-04", "2010-07"),
    ProvisionalEpisode(
        "Euro debt / US downgrade", "Exogenous-ish policy shock", "2011-04", "2011-10"
    ),
    ProvisionalEpisode("China devaluation selloff", "Exogenous-ish", "2015-05", "2016-02"),
    ProvisionalEpisode("Q4 2018 selloff", "Mixed (trade/Fed)", "2018-09", "2018-12"),
    ProvisionalEpisode("COVID-19 crash", "Exogenous", "2020-02", "2020-03"),
    ProvisionalEpisode("2022 inflation/Fed bear", "Endogenous macro regime", "2022-01", "2022-10"),
    ProvisionalEpisode("2025 tariff shock", "Exogenous", "2025-02", "2025-04"),
)


def _validate_prices(prices: object) -> pd.Series:
    if not isinstance(prices, pd.Series):
        raise ValueError("prices must be a pandas Series indexed by date")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must have a DatetimeIndex")
    if prices.index.has_duplicates:
        raise ValueError("prices index has duplicate dates")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("prices index must be increasing")
    if prices.empty:
        raise ValueError("prices must not be empty")
    values = prices.to_numpy(dtype=float, copy=True)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("prices must be finite and strictly positive")
    return pd.Series(values, index=prices.index.copy(), name="price")


def detect_drawdown_episodes(
    prices: pd.Series,
    *,
    threshold: float = 0.10,
    peak_window: int = 252,
) -> pd.DataFrame:
    """Detect >= threshold peak-to-trough episodes from a rolling running peak.

    A ``peak_window``-session rolling maximum defines the running peak (252
    trading sessions, the frozen annual normalization horizon, preserves the
    provisional §7.1 episodes). An episode starts when the close falls at least
    ``threshold`` below that peak, tracks the minimum until the close recovers
    to the rolling peak (a new ``peak_window`` high), and is reported once.
    Open episodes at the end of the snapshot use ``recovery_status="unrecovered"``.
    """
    series = _validate_prices(prices)
    if isinstance(threshold, bool) or not 0.0 < float(threshold) < 1.0:
        raise ValueError("threshold must lie in (0, 1)")
    if isinstance(peak_window, bool) or not isinstance(peak_window, (int, np.integer)):
        raise ValueError("peak_window must be an integer >= 1")
    window = int(peak_window)
    if window < 1:
        raise ValueError("peak_window must be an integer >= 1")

    values = series.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(series.index)
    count = len(values)
    rolling_peak = np.empty(count, dtype=int)
    for position in range(count):
        start = max(0, position - window + 1)
        rolling_peak[position] = start + int(np.argmax(values[start : position + 1]))

    records: list[tuple[int, int, int | None, bool]] = []
    active = False
    peak_index = 0
    trough_index = 0
    for position in range(1, count):
        if not active:
            peak_position = int(rolling_peak[position])
            if values[position] / values[peak_position] - 1.0 <= -float(threshold):
                active = True
                peak_index = peak_position
                trough_index = position
            continue
        if values[position] < values[trough_index]:
            trough_index = position
        if values[position] >= values[int(rolling_peak[position])]:
            records.append((peak_index, trough_index, position, True))
            active = False
    if active:
        records.append((peak_index, trough_index, None, False))

    rows: list[dict[str, object]] = []
    provisional_by_periods = {
        (item.peak_period, item.trough_period): item for item in PROVISIONAL_EPISODES
    }
    for number, record in enumerate(records, start=1):
        peak_i, trough_i, recovery_index, recovered = record
        peak_date = dates[peak_i]
        trough_date = dates[trough_i]
        recovery_date = dates[int(recovery_index)] if recovery_index is not None else pd.NaT
        provisional = provisional_by_periods.get(
            (peak_date.strftime("%Y-%m"), trough_date.strftime("%Y-%m"))
        )
        rows.append(
            {
                "episode_id": number,
                "name": provisional.name
                if provisional is not None
                else f"Additional drawdown {peak_date.strftime('%Y-%m')}",
                "shock_type": provisional.shock_type
                if provisional is not None
                else "Additional (deterministic rule)",
                "peak_date": peak_date,
                "trough_date": trough_date,
                "recovery_date": recovery_date,
                "peak_price": float(values[peak_i]),
                "trough_price": float(values[trough_i]),
                "drawdown": float(values[trough_i] / values[peak_i] - 1.0),
                "recovery_status": "recovered" if recovered else "unrecovered",
                "provisional_confirmed": provisional is not None,
            }
        )
    frame = pd.DataFrame(rows, columns=list(EPISODE_COLUMNS))
    if not frame.empty:
        frame["peak_date"] = pd.to_datetime(frame["peak_date"])
        frame["trough_date"] = pd.to_datetime(frame["trough_date"])
        frame["recovery_date"] = pd.to_datetime(frame["recovery_date"])
    return frame
