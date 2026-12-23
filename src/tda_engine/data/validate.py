"""Data validation for prices and earnings announcements."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pandas as pd

from tda_engine.io.prices import PRICE_COLUMNS

Level = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class ValidationIssue:
    level: Level
    code: str
    message: str
    count: int = 0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationReport:
    dataset: str
    issues: tuple[ValidationIssue, ...] = ()

    @property
    def ok(self) -> bool:
        """True when no issue has level ``error``."""
        return not any(issue.level == "error" for issue in self.issues)

    def add(
        self,
        level: Level,
        code: str,
        message: str,
        *,
        count: int = 0,
        details: dict[str, Any] | None = None,
    ) -> ValidationReport:
        issue = ValidationIssue(
            level=level,
            code=code,
            message=message,
            count=int(count),
            details=details or {},
        )
        return ValidationReport(self.dataset, (*self.issues, issue))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "ok": self.ok,
            "n_errors": sum(issue.level == "error" for issue in self.issues),
            "n_warnings": sum(issue.level == "warning" for issue in self.issues),
            "issues": [asdict(issue) for issue in self.issues],
        }


def _limited(values: list[str], limit: int = 20) -> list[str]:
    return values[:limit]


def validate_prices(
    frame: pd.DataFrame,
    *,
    min_history_days: int = 500,
    max_abs_return: float = 0.5,
    max_ratio_jump: float = 0.5,
    price_field: str = "adj_close",
) -> ValidationReport:
    """Validate an OHLCV frame and report structural and statistical issues."""
    report = ValidationReport("prices")
    missing = set(PRICE_COLUMNS).difference(frame.columns)
    if missing:
        report = report.add(
            "error",
            "missing_columns",
            "Required price columns are missing.",
            count=len(missing),
            details={"columns": sorted(missing)},
        )
        return report

    if frame.empty:
        report = report.add("error", "empty_frame", "Price frame has no rows.")
        return report

    if not pd.api.types.is_datetime64_any_dtype(frame["date"]):
        report = report.add("error", "invalid_date_dtype", "The date column is not datetime64.")
        return report

    critical = ["ticker", "date", "close", "adj_close"]
    nan_counts = frame[critical].isna().sum()
    total_nan = int(nan_counts.sum())
    if total_nan:
        report = report.add(
            "error",
            "nan_critical_columns",
            "NaN values found in critical columns.",
            count=total_nan,
            details={column: int(count) for column, count in nan_counts.items() if count},
        )

    duplicates = int(frame.duplicated(["ticker", "date"]).sum())
    if duplicates:
        report = report.add(
            "error",
            "duplicate_ticker_date",
            "Duplicated (ticker, date) rows found.",
            count=duplicates,
        )

    nonpositive = int((frame[["close", "adj_close"]] <= 0).any(axis=1).sum())
    if nonpositive:
        report = report.add(
            "error",
            "nonpositive_prices",
            "Non-positive close or adjusted close values found.",
            count=nonpositive,
        )

    weekends = int((frame["date"].dt.day_of_week >= 5).sum())
    if weekends:
        report = report.add(
            "warning",
            "weekend_rows",
            "Rows dated on weekends found.",
            count=weekends,
        )

    negative_volume = int((frame["volume"] < 0).sum())
    if negative_volume:
        report = report.add(
            "warning",
            "negative_volume",
            "Negative volume values found.",
            count=negative_volume,
        )

    ohlc_violations = int(
        (
            (frame["high"] < frame[["open", "close"]].max(axis=1))
            | (frame["low"] > frame[["open", "close"]].min(axis=1))
            | (frame["high"] < frame["low"])
        ).sum()
    )
    if ohlc_violations:
        report = report.add(
            "warning",
            "ohlc_inconsistency",
            "OHLC values violate high/low ordering.",
            count=ohlc_violations,
        )

    sorted_frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
    if (
        not frame[["ticker", "date"]]
        .reset_index(drop=True)
        .equals(sorted_frame[["ticker", "date"]])
    ):
        report = report.add(
            "warning",
            "unsorted_rows",
            "Rows are not sorted by (ticker, date).",
        )

    counts = sorted_frame.groupby("ticker", observed=True).size()
    short = counts[counts < min_history_days]
    if len(short):
        report = report.add(
            "info",
            "short_history",
            "Tickers below the minimum history threshold.",
            count=len(short),
            details={"tickers": _limited(sorted(short.index.astype(str).tolist()), 50)},
        )

    if price_field not in sorted_frame.columns:
        report = report.add(
            "error",
            "missing_price_field",
            f"Configured price field '{price_field}' is missing.",
        )
        return report

    returns = sorted_frame.groupby("ticker", observed=True)[price_field].pct_change(
        fill_method=None
    )
    outliers = returns.abs() > max_abs_return
    if int(outliers.sum()):
        examples = sorted_frame.loc[outliers, ["ticker", "date", price_field]].head(10)
        report = report.add(
            "warning",
            "return_outliers",
            "Daily returns above the anomaly threshold.",
            count=int(outliers.sum()),
            details={
                "examples": [
                    {
                        "ticker": str(row.ticker),
                        "date": str(pd.Timestamp(row.date).date()),
                        "price": float(getattr(row, price_field)),
                    }
                    for row in examples.itertuples(index=False)
                ]
            },
        )

    ratio = sorted_frame["adj_close"] / sorted_frame["close"]
    ratio_changes = ratio.groupby(sorted_frame["ticker"], observed=True).pct_change(
        fill_method=None
    )
    ratio_jumps = ratio_changes.abs() > max_ratio_jump
    if int(ratio_jumps.sum()):
        examples = sorted_frame.loc[ratio_jumps, ["ticker", "date"]].head(10)
        report = report.add(
            "warning",
            "adjustment_discontinuity",
            "Large jumps in the adjusted-close / close ratio.",
            count=int(ratio_jumps.sum()),
            details={
                "examples": [
                    {"ticker": str(row.ticker), "date": str(pd.Timestamp(row.date).date())}
                    for row in examples.itertuples(index=False)
                ]
            },
        )

    report = report.add(
        "info",
        "dataset_summary",
        "Price dataset summary.",
        count=len(sorted_frame),
        details={
            "rows": int(len(sorted_frame)),
            "tickers": int(sorted_frame["ticker"].nunique()),
            "start": str(sorted_frame["date"].min().date()),
            "end": str(sorted_frame["date"].max().date()),
        },
    )
    return report


def validate_earnings(frame: pd.DataFrame) -> ValidationReport:
    """Validate an earnings announcement frame."""
    report = ValidationReport("earnings")
    required = {"cik", "ticker", "announcement_date", "session", "date_uncertain", "form"}
    missing = required.difference(frame.columns)
    if missing:
        report = report.add(
            "error",
            "missing_columns",
            "Required earnings columns are missing.",
            count=len(missing),
            details={"columns": sorted(missing)},
        )
        return report

    if frame.empty:
        report = report.add("error", "empty_frame", "Earnings frame has no rows.")
        return report

    if not pd.api.types.is_datetime64_any_dtype(frame["announcement_date"]):
        report = report.add(
            "error",
            "invalid_date_dtype",
            "announcement_date is not datetime64.",
        )
        return report

    critical = ["cik", "ticker", "announcement_date"]
    nan_counts = frame[critical].isna().sum()
    total_nan = int(nan_counts.sum())
    if total_nan:
        report = report.add(
            "error",
            "nan_critical_columns",
            "NaN values found in critical earnings columns.",
            count=total_nan,
            details={column: int(count) for column, count in nan_counts.items() if count},
        )

    ticker_date_dupes = int(frame.duplicated(["ticker", "announcement_date"]).sum())
    if ticker_date_dupes:
        report = report.add(
            "info",
            "duplicate_ticker_date",
            "Filings sharing ticker and announcement date (expected for amendments).",
            count=ticker_date_dupes,
        )

    cik_date_dupes = int(frame.duplicated(["cik", "announcement_date"]).sum())
    if cik_date_dupes:
        report = report.add(
            "info",
            "duplicate_cik_date",
            "Filings sharing CIK and announcement date.",
            count=cik_date_dupes,
        )

    unknown_session = int((frame["session"] == "unknown").sum())
    if unknown_session:
        report = report.add(
            "warning",
            "unknown_session",
            "Announcements with unknown trading session.",
            count=unknown_session,
        )

    uncertain = int((frame["date_uncertain"] == "yes").sum())
    if uncertain:
        report = report.add(
            "info",
            "uncertain_dates",
            "Announcements flagged as date-uncertain.",
            count=uncertain,
        )

    if "filing_date" in frame.columns:
        filing_before = int((frame["filing_date"] < frame["announcement_date"]).sum())
        if filing_before:
            report = report.add(
                "warning",
                "filing_before_announcement",
                "Filing date precedes announcement date.",
                count=filing_before,
            )

    report = report.add(
        "info",
        "dataset_summary",
        "Earnings dataset summary.",
        count=len(frame),
        details={
            "rows": int(len(frame)),
            "tickers": int(frame["ticker"].nunique()),
            "start": str(frame["announcement_date"].min().date()),
            "end": str(frame["announcement_date"].max().date()),
            "sessions": {
                str(key): int(value) for key, value in frame["session"].value_counts().items()
            },
        },
    )
    return report
