"""Clean price data and document every exclusion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from tda_engine.io.prices import PRICE_COLUMNS


@dataclass(frozen=True)
class Exclusion:
    ticker: str
    reason: str
    rows: int
    first_date: str | None
    last_date: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _exclusion_frame(exclusions: list[Exclusion]) -> pd.DataFrame:
    columns = ["ticker", "reason", "rows", "first_date", "last_date"]
    if not exclusions:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([exclusion.to_dict() for exclusion in exclusions], columns=columns)


def clean_prices(
    frame: pd.DataFrame,
    *,
    min_history_days: int = 500,
    min_start_date: str | pd.Timestamp | None = None,
    max_abs_return: float = 0.5,
    price_field: str = "adj_close",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort, de-duplicate and filter OHLCV data.

    Tickers are excluded when they have too little history, start after
    ``min_start_date`` (when provided), or contain invalid prices. Rows with
    extreme returns or suspicious adjustment jumps are **kept** but flagged via
    ``return_outlier`` and ``ratio_discontinuity`` so downstream code can decide
    whether to winsorise or drop them.

    Returns
    -------
    (clean_frame, exclusions)
        ``exclusions`` has one row per excluded ticker with the reason and the
        observed date range.
    """
    missing = set(PRICE_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing price columns: {sorted(missing)}")
    if price_field not in frame.columns:
        raise ValueError(f"Price field '{price_field}' is not present")

    working = frame.loc[:, list(PRICE_COLUMNS)].copy()
    working["date"] = pd.to_datetime(working["date"])
    working["ticker"] = working["ticker"].astype(str)
    working = working.sort_values(["ticker", "date"]).reset_index(drop=True)
    working = working.drop_duplicates(["ticker", "date"], keep="last").reset_index(drop=True)

    threshold = pd.Timestamp(min_start_date) if min_start_date is not None else None
    stats = (
        working.groupby("ticker", observed=True)
        .agg(
            rows=("date", "size"),
            first_date=("date", "min"),
            last_date=("date", "max"),
            invalid_prices=("close", lambda values: int((values <= 0).sum())),
            invalid_adj=("adj_close", lambda values: int((values <= 0).sum())),
            missing_close=("close", lambda values: int(values.isna().sum())),
            missing_adj=("adj_close", lambda values: int(values.isna().sum())),
        )
        .reset_index()
    )

    exclusions: list[Exclusion] = []
    kept: list[str] = []
    for row in stats.itertuples(index=False):
        reason: str | None = None
        if row.rows < min_history_days:
            reason = "insufficient_history"
        elif threshold is not None and row.first_date > threshold:
            reason = "late_listing"
        elif (
            row.invalid_prices
            or row.invalid_adj
            or row.missing_close
            or row.missing_adj
        ):
            reason = "invalid_prices"

        if reason is None:
            kept.append(str(row.ticker))
            continue

        exclusions.append(
            Exclusion(
                ticker=str(row.ticker),
                reason=reason,
                rows=int(row.rows),
                first_date=str(pd.Timestamp(row.first_date).date()),
                last_date=str(pd.Timestamp(row.last_date).date()),
            )
        )

    clean = working[working["ticker"].isin(kept)].copy()
    clean = clean.sort_values(["ticker", "date"]).reset_index(drop=True)

    if clean.empty:
        clean["return_outlier"] = pd.Series(dtype=bool)
        clean["ratio_discontinuity"] = pd.Series(dtype=bool)
    else:
        returns = clean.groupby("ticker", observed=True)[price_field].pct_change()
        clean["return_outlier"] = (returns.abs() > max_abs_return).fillna(False)

        ratio = clean["adj_close"] / clean["close"]
        ratio_change = ratio.groupby(clean["ticker"], observed=True).pct_change()
        clean["ratio_discontinuity"] = (ratio_change.abs() > max_abs_return).fillna(False)

    return clean, _exclusion_frame(exclusions)
