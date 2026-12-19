"""Earnings announcement cleaning and trading-date alignment."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def dedup_earnings(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse multiple filings into one announcement per (CIK, date).

    Amended filings (``8-K/A``) are deprioritised in favour of the original
    ``8-K``; ties are broken by the earliest accepted timestamp. The number of
    source filings is preserved in ``n_filings``.
    """
    required = {"cik", "announcement_date", "form"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing earnings columns: {sorted(missing)}")

    working = frame.copy()
    working["cik"] = working["cik"].astype(str)
    working["announcement_date"] = pd.to_datetime(working["announcement_date"])
    working["form"] = working["form"].fillna("").astype(str)

    working["_form_priority"] = (working["form"] != "8-K").astype(int)
    working["_accepted"] = working.get("accepted_raw", pd.Series("", index=working.index))
    working["_accepted"] = working["_accepted"].fillna("").astype(str)

    working["n_filings"] = working.groupby(["cik", "announcement_date"])[
        "cik"
    ].transform("size")

    working = working.sort_values(
        ["cik", "announcement_date", "_form_priority", "_accepted", "filing_date"]
        if "filing_date" in working.columns
        else ["cik", "announcement_date", "_form_priority", "_accepted"]
    )
    working = working.drop_duplicates(["cik", "announcement_date"], keep="first")
    working = working.drop(columns=["_form_priority", "_accepted"])

    sort_columns = (
        ["ticker", "announcement_date"]
        if "ticker" in working.columns
        else ["cik", "announcement_date"]
    )
    return working.sort_values(sort_columns).reset_index(drop=True)


def effective_trading_date(
    frame: pd.DataFrame,
    trading_days: Iterable[pd.Timestamp] | pd.DatetimeIndex,
) -> pd.DataFrame:
    """Map each announcement to the first tradable session it can affect.

    ``before_open`` and ``during_session`` events map to the same session when
    it is a trading day. ``after_close`` events map to the next session.
    Announcements on weekends or holidays roll forward to the next session.
    Unknown sessions are treated conservatively as same-day (roll-forward).
    """
    days = pd.DatetimeIndex(pd.to_datetime(list(trading_days))).sort_values().unique()
    if len(days) == 0:
        raise ValueError("trading_days must contain at least one date")
    if "announcement_date" not in frame.columns:
        raise ValueError("Missing announcement_date column")

    working = frame.copy()
    event_dates = pd.to_datetime(working["announcement_date"]).dt.normalize()
    sessions = working.get("session", pd.Series("unknown", index=working.index))
    sessions = sessions.fillna("unknown").astype(str)

    after_close = sessions.eq("after_close")
    day_values = days.values.astype("datetime64[ns]")
    event_values = event_dates.values.astype("datetime64[ns]")

    positions = np.where(
        after_close.to_numpy(),
        np.searchsorted(day_values, event_values, side="right"),
        np.searchsorted(day_values, event_values, side="left"),
    )
    valid = positions < len(days)

    mapped = pd.Series(pd.NaT, index=working.index, dtype="datetime64[ns]")
    mapped.loc[valid] = days[positions[valid]]

    working["effective_date"] = mapped.to_numpy()
    working["effective_date_missing"] = ~valid
    working["session_used"] = sessions
    return working.sort_values(["ticker", "effective_date"], na_position="last").reset_index(
        drop=True
    )
