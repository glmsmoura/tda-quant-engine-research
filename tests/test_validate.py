"""Feature: Price and earnings validation rules."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from tda_engine.data.validate import validate_earnings, validate_prices
from tests.conftest import earnings_row


def _codes(report) -> set[str]:
    return {issue.code for issue in report.issues}


def test_valid_prices_pass(make_prices) -> None:
    """Given a valid two-ticker price panel with 20 rows.
    When validated with a minimum history of 5 days.
    Then the report is ok and includes a dataset summary of 2 tickers and 20 rows.
    """
    report = validate_prices(make_prices(), min_history_days=5)

    assert report.ok
    assert "dataset_summary" in _codes(report)
    summary = next(issue for issue in report.issues if issue.code == "dataset_summary")
    assert summary.details["tickers"] == 2
    assert summary.details["rows"] == 20


def test_missing_price_column_is_an_error(make_prices) -> None:
    """Given a price panel missing the adj_close column.
    When validated.
    Then the report is not ok and reports missing_columns.
    """
    report = validate_prices(make_prices().drop(columns=["adj_close"]))

    assert not report.ok
    assert "missing_columns" in _codes(report)


def test_nan_critical_column_is_an_error(make_prices) -> None:
    """Given a price panel with a NaN close value.
    When validated.
    Then the report is not ok and reports nan_critical_columns.
    """
    frame = make_prices()
    frame.loc[0, "close"] = float("nan")

    report = validate_prices(frame, min_history_days=5)

    assert not report.ok
    assert "nan_critical_columns" in _codes(report)


def test_duplicate_ticker_date_is_an_error(make_prices) -> None:
    """Given a price panel containing one duplicated ticker-date row.
    When validated.
    Then the report is not ok and reports duplicate_ticker_date with count 1.
    """
    frame = make_prices()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    report = validate_prices(frame, min_history_days=5)

    assert not report.ok
    duplicate = next(issue for issue in report.issues if issue.code == "duplicate_ticker_date")
    assert duplicate.count == 1


def test_nonpositive_price_is_an_error(make_prices) -> None:
    """Given a price panel with a zero adj_close value.
    When validated.
    Then the report is not ok and reports nonpositive_prices.
    """
    frame = make_prices()
    frame.loc[0, "adj_close"] = 0.0

    report = validate_prices(frame, min_history_days=5)

    assert not report.ok
    assert "nonpositive_prices" in _codes(report)


def test_weekend_rows_warn(make_prices) -> None:
    """Given a price panel containing a Saturday row for ticker CCC.
    When validated.
    Then the report remains ok and includes a weekend_rows issue.
    """
    frame = make_prices(periods=3)
    weekend = frame.iloc[[0]].copy()
    weekend["ticker"] = "CCC"
    weekend["date"] = pd.Timestamp("2020-01-04")  # Saturday
    frame = pd.concat([frame, weekend], ignore_index=True)

    report = validate_prices(frame, min_history_days=2)

    assert report.ok
    assert "weekend_rows" in _codes(report)


def test_short_history_is_reported_as_info(make_prices) -> None:
    """Given a three-period panel validated against a five-day minimum history.
    When validated.
    Then short_history is reported as an info issue with count 2 for AAA and BBB.
    """
    report = validate_prices(make_prices(periods=3), min_history_days=5)

    issue = next(issue for issue in report.issues if issue.code == "short_history")
    assert issue.level == "info"
    assert issue.count == 2
    assert sorted(issue.details["tickers"]) == ["AAA", "BBB"]


def test_return_outlier_is_flagged(make_prices) -> None:
    """Given AAA prices tripled at the latest date across all OHLC fields.
    When validated.
    Then return_outliers is flagged with at least one occurrence and examples.
    """
    frame = make_prices(periods=5)
    mask = (frame["ticker"] == "AAA") & (frame["date"] == frame["date"].max())
    for column in ["open", "high", "low", "close", "adj_close"]:
        frame.loc[mask, column] *= 3.0

    report = validate_prices(frame, min_history_days=2)

    issue = next(issue for issue in report.issues if issue.code == "return_outliers")
    assert issue.count >= 1
    assert issue.details["examples"]


def test_adjustment_discontinuity_is_flagged(make_prices) -> None:
    """Given AAA adj_close tripled at the latest date.
    When validated.
    Then adjustment_discontinuity is reported.
    """
    frame = make_prices(periods=5)
    mask = (frame["ticker"] == "AAA") & (frame["date"] == frame["date"].max())
    frame.loc[mask, "adj_close"] *= 3.0

    report = validate_prices(frame, min_history_days=2)

    assert "adjustment_discontinuity" in _codes(report)


def test_ohlc_violation_warns(make_prices) -> None:
    """Given an OHLC row whose high is below its low.
    When validated.
    Then ohlc_inconsistency is reported.
    """
    frame = make_prices(periods=5)
    frame.loc[0, "high"] = frame.loc[0, "low"] - 1.0

    report = validate_prices(frame, min_history_days=2)

    assert "ohlc_inconsistency" in _codes(report)


def test_unsorted_rows_warn(make_prices) -> None:
    """Given price rows in reverse date order.
    When validated.
    Then unsorted_rows is reported.
    """
    report = validate_prices(make_prices().iloc[::-1], min_history_days=5)

    assert "unsorted_rows" in _codes(report)


def test_valid_earnings_pass(make_earnings) -> None:
    """Given a valid earnings announcements frame.
    When validated.
    Then the report is ok and includes a dataset_summary issue.
    """
    report = validate_earnings(make_earnings())

    assert report.ok
    assert "dataset_summary" in _codes(report)


def test_duplicate_earnings_are_reported_as_info(make_earnings) -> None:
    """Given duplicate earnings rows for the same ticker and date.
    When validated.
    Then duplicate_ticker_date is reported as info with count 1.
    """
    frame = make_earnings([earnings_row(), earnings_row(form="8-K/A")])

    report = validate_earnings(frame)

    issue = next(issue for issue in report.issues if issue.code == "duplicate_ticker_date")
    assert issue.level == "info"
    assert issue.count == 1


def test_unknown_session_warns(make_earnings) -> None:
    """Given an earnings row with session marked unknown.
    When validated.
    Then unknown_session is reported.
    """
    report = validate_earnings(make_earnings([earnings_row(session="unknown")]))

    assert "unknown_session" in _codes(report)


def test_uncertain_date_is_reported(make_earnings) -> None:
    """Given an earnings row with date_uncertain set to yes.
    When validated.
    Then uncertain_dates is reported with count 1.
    """
    report = validate_earnings(make_earnings([earnings_row(date_uncertain="yes")]))

    issue = next(issue for issue in report.issues if issue.code == "uncertain_dates")
    assert issue.count == 1


def test_filing_before_announcement_warns(make_earnings) -> None:
    """Given an earnings row whose filing date precedes the announcement.
    When validated.
    Then filing_before_announcement is reported.
    """
    frame = make_earnings([earnings_row(filing_date=pd.Timestamp("2020-01-27"))])

    report = validate_earnings(frame)

    assert "filing_before_announcement" in _codes(report)


def test_nan_breaks_return_series_without_forward_fill(make_prices) -> None:
    """Given a price series with a NaN adj_close followed by constant prices.
    When validated with a return threshold.
    Then no return_outliers are reported because the series is not forward-filled.
    """
    frame = make_prices(periods=5)
    aaa = frame["ticker"] == "AAA"
    dates = sorted(frame.loc[aaa, "date"].unique())
    frame.loc[aaa & (frame["date"] == dates[2]), "adj_close"] = float("nan")
    frame.loc[aaa & (frame["date"] == dates[3]), "adj_close"] = 1.0
    frame.loc[aaa & (frame["date"] == dates[4]), "adj_close"] = 1.0

    report = validate_prices(frame, min_history_days=2, max_abs_return=0.5)

    assert {issue.code for issue in report.issues}.isdisjoint({"return_outliers"})


def test_validation_report_is_frozen(make_prices) -> None:
    """Given a validation report.
    When attempting to assign a new dataset attribute.
    Then a FrozenInstanceError is raised.
    """
    report = validate_prices(make_prices(), min_history_days=5)
    with pytest.raises(FrozenInstanceError):
        report.dataset = "other"


def test_validation_thresholds_are_independent(make_prices) -> None:
    """Given a 1.5x adj_close jump validated with max_abs_return 0.6 and max_ratio_jump 0.2.
    When validated.
    Then adjustment_discontinuity is reported while return_outliers is not.
    """
    frame = make_prices(periods=5)
    mask = (frame["ticker"] == "AAA") & (frame["date"] == frame["date"].max())
    frame.loc[mask, "adj_close"] *= 1.5

    report = validate_prices(frame, min_history_days=2, max_abs_return=0.6, max_ratio_jump=0.2)
    codes = {issue.code for issue in report.issues}
    assert "adjustment_discontinuity" in codes
    assert "return_outliers" not in codes


def test_validation_report_add_returns_new_report_without_mutating_original(make_prices) -> None:
    """Given a validation report.
    When adding an info issue.
    Then a new report is returned with the extra issue appended while the original issues
    tuple remains unchanged.
    """
    report = validate_prices(make_prices(), min_history_days=5)
    original_issues = report.issues
    original_codes = [issue.code for issue in original_issues]

    updated = report.add("info", "extra_issue", "Additional issue.")

    assert report.issues is original_issues
    assert [issue.code for issue in report.issues] == original_codes
    assert isinstance(report.issues, tuple)
    assert [issue.code for issue in updated.issues] == [*original_codes, "extra_issue"]
    assert updated.to_dict()["issues"][-1]["code"] == "extra_issue"
