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
    """Sort, de-duplicate and filter OHLCV data, documenting every exclusion.

    Rows are sorted by ``(ticker, date)`` with a stable merge sort; duplicate
    ``(ticker, date)`` rows are resolved deterministically with ``keep="last"``
    (the last row in input order after sorting). Rows with missing
    ``close``/``adj_close`` are treated as absent sessions and dropped
    individually; they do not exclude a ticker that still has valid rows.

    Tickers are excluded with the following precedence:
    ``missing_prices`` when no row has both ``close`` and ``adj_close``;
    otherwise ``insufficient_history`` when fewer than ``min_history_days``
    valid rows remain; otherwise ``late_listing`` when the first valid date is
    after ``min_start_date``; otherwise ``invalid_prices`` when any non-null
    price is non-positive. Rows with extreme returns or suspicious adjustment
    jumps are **kept** but flagged via ``return_outlier`` and
    ``ratio_discontinuity``; the default downstream policy is
    ``keep_flagged`` (see :func:`apply_anomaly_policy`).

    Returns
    -------
    (clean_frame, exclusions)
        ``exclusions`` has one row per excluded ticker with the reason, the
        observed row count and date range. If ``stats_out`` is supplied, it is
        populated with ``missing_price_rows``, ``duplicate_rows_removed`` and
        ``duplicate_conflicts`` (duplicate groups whose values disagree).
    """
    missing = set(PRICE_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing price columns: {sorted(missing)}")
    if price_field not in frame.columns:
        raise ValueError(f"Price field '{price_field}' is not present")

    working = frame.loc[:, list(PRICE_COLUMNS)].copy()
    working["date"] = pd.to_datetime(working["date"])
    working["ticker"] = working["ticker"].astype(str)
    working = working.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)

    duplicate_rows_removed = int(working.duplicated(["ticker", "date"]).sum())
    duplicate_conflicts = 0
    if duplicate_rows_removed:
        duplicate_mask = working.duplicated(["ticker", "date"], keep=False)
        value_columns = [column for column in PRICE_COLUMNS if column not in {"ticker", "date"}]
        for _, group in working.loc[duplicate_mask].groupby(["ticker", "date"], observed=True):
            if any(group[column].nunique(dropna=False) > 1 for column in value_columns):
                duplicate_conflicts += 1
    working = working.drop_duplicates(["ticker", "date"], keep="last").reset_index(drop=True)

    working["_has_prices"] = working[["close", "adj_close"]].notna().all(axis=1)
    working["_invalid_close"] = working["close"].notna() & (working["close"] <= 0)
    working["_invalid_adj"] = working["adj_close"].notna() & (working["adj_close"] <= 0)
    working["_valid_date"] = working["date"].where(working["_has_prices"])

    missing_mask = ~working["_has_prices"]
    missing_rows = int(missing_mask.sum())
    if stats_out is not None:
        stats_out["missing_price_rows"] = missing_rows
        stats_out["duplicate_rows_removed"] = duplicate_rows_removed
        stats_out["duplicate_conflicts"] = duplicate_conflicts

    threshold = pd.Timestamp(min_start_date) if min_start_date is not None else None
    if working.empty:
        stats = pd.DataFrame(
            columns=[
                "ticker",
                "rows",
                "valid_rows",
                "first_date",
                "last_date",
                "valid_first_date",
                "invalid_prices",
                "invalid_adj",
            ]
        )
    else:
        stats = (
            working.groupby("ticker", observed=True)
            .agg(
                rows=("date", "size"),
                valid_rows=("_has_prices", "sum"),
                first_date=("date", "min"),
                last_date=("date", "max"),
                valid_first_date=("_valid_date", "min"),
                invalid_prices=("_invalid_close", "sum"),
                invalid_adj=("_invalid_adj", "sum"),
            )
            .reset_index()
        )

    exclusions: list[Exclusion] = []
    kept: list[str] = []
    for row in stats.itertuples(index=False):
        reason: str | None = None
        valid_rows = int(row.valid_rows)
        if valid_rows == 0:
            reason = "missing_prices"
        elif valid_rows < min_history_days:
            reason = "insufficient_history"
        elif threshold is not None and pd.Timestamp(row.valid_first_date) > threshold:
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

    valid = working.loc[working["_has_prices"]]
    clean = valid.loc[valid["ticker"].isin(kept), list(PRICE_COLUMNS)].copy()
    clean = clean.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)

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
