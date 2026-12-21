"""Clean price data and document every exclusion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from tda_engine.io.prices import PRICE_COLUMNS

ANOMALY_POLICY = "keep_flagged"


@dataclass(frozen=True)
class Exclusion:
    ticker: str
    reason: str
    rows: int
    first_date: pd.Timestamp | None
    last_date: pd.Timestamp | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _exclusion_frame(exclusions: list[Exclusion]) -> pd.DataFrame:
    columns = ["ticker", "reason", "rows", "first_date", "last_date"]
    if not exclusions:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([exclusion.to_dict() for exclusion in exclusions], columns=columns)


def apply_anomaly_policy(
    frame: pd.DataFrame,
    *,
    policy: str = ANOMALY_POLICY,
) -> pd.DataFrame:
    """Apply the explicit downstream policy to flagged anomaly rows.

    Phase 0 keeps flagged rows in the cleaned panel (``keep_flagged``) so that
    audit counts remain visible and downstream daily-return panels can exclude
    or winsorize them explicitly. ``exclude`` drops any row carrying
    ``return_outlier`` or ``ratio_discontinuity``.
    """
    if policy == "keep_flagged":
        return frame.copy()
    if policy == "exclude":
        flagged = pd.Series(False, index=frame.index)
        for column in ("return_outlier", "ratio_discontinuity"):
            if column in frame.columns:
                flagged = flagged | frame[column].fillna(False).astype(bool)
        return frame.loc[~flagged].reset_index(drop=True)
    raise ValueError(f"Unsupported anomaly policy {policy!r}; use 'keep_flagged' or 'exclude'")


def clean_prices(
    frame: pd.DataFrame,
    *,
    min_history_days: int = 500,
    min_start_date: str | pd.Timestamp | None = None,
    max_abs_return: float = 0.5,
    max_ratio_jump: float = 0.5,
    price_field: str = "adj_close",
    stats_out: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort, de-duplicate and filter OHLCV data.

    Tickers are excluded when they have too little history, start after
    ``min_start_date`` (when provided), or contain non-positive prices. Rows
    with missing ``close``/``adj_close`` are treated as absent sessions and
    dropped individually; they do not exclude the whole ticker. Rows with
    extreme returns or suspicious adjustment jumps are **kept** but flagged via
    ``return_outlier`` and ``ratio_discontinuity``; the default downstream policy
    is ``keep_flagged`` (see :func:`apply_anomaly_policy`).

    Returns
    -------
    (clean_frame, exclusions)
        ``exclusions`` has one row per excluded ticker with the reason and the
        observed date range. If ``stats_out`` is supplied, it is populated with
        ``missing_price_rows`` (rows dropped for missing prices).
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

    missing_mask = working[["close", "adj_close"]].isna().any(axis=1)
    missing_rows = int(missing_mask.sum())
    working = working.loc[~missing_mask].reset_index(drop=True)
    if stats_out is not None:
        stats_out["missing_price_rows"] = missing_rows

    threshold = pd.Timestamp(min_start_date) if min_start_date is not None else None
    if working.empty:
        stats = pd.DataFrame(
            columns=[
                "ticker",
                "rows",
                "first_date",
                "last_date",
                "invalid_prices",
                "invalid_adj",
            ]
        )
    else:
        stats = (
            working.groupby("ticker", observed=True)
            .agg(
                rows=("date", "size"),
                first_date=("date", "min"),
                last_date=("date", "max"),
                invalid_prices=("close", lambda values: int((values <= 0).sum())),
                invalid_adj=("adj_close", lambda values: int((values <= 0).sum())),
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
        elif row.invalid_prices or row.invalid_adj:
            reason = "invalid_prices"

        if reason is None:
            kept.append(str(row.ticker))
            continue

        exclusions.append(
            Exclusion(
                ticker=str(row.ticker),
                reason=reason,
                rows=int(row.rows),
                first_date=pd.Timestamp(row.first_date),
                last_date=pd.Timestamp(row.last_date),
            )
        )

    clean = working[working["ticker"].isin(kept)].copy()
    clean = clean.sort_values(["ticker", "date"]).reset_index(drop=True)

    if clean.empty:
        clean["return_outlier"] = pd.Series(dtype=bool)
        clean["ratio_discontinuity"] = pd.Series(dtype=bool)
    else:
        group = clean["ticker"]
        returns = clean.groupby(group, observed=True)[price_field].pct_change(fill_method=None)
        clean["return_outlier"] = (returns.abs() > max_abs_return).fillna(False)

        ratio = clean["adj_close"] / clean["close"]
        ratio_change = ratio.groupby(clean["ticker"], observed=True).pct_change(fill_method=None)
        clean["ratio_discontinuity"] = (ratio_change.abs() > max_ratio_jump).fillna(False)

    return clean, _exclusion_frame(exclusions)
