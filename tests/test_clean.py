"""Feature: Price cleaning, anomaly flagging, and exclusion reporting.

Tests for price cleaning and exclusion reporting.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tda_engine.data.clean import apply_anomaly_policy, clean_prices


def test_clean_prices_keeps_good_tickers(make_prices) -> None:
    """Given a price frame with good tickers and at least the minimum history.
    When clean_prices is called with min_history_days=5.
    Then no tickers are excluded, the exclusion schema is intact, and no anomaly flags are
    set.
    """
    source = make_prices(periods=10)

    clean, exclusions = clean_prices(source, min_history_days=5)

    assert exclusions.empty
    assert list(exclusions.columns) == [
        "ticker",
        "reason",
        "rows",
        "first_date",
        "last_date",
    ]
    assert len(clean) == len(source)
    assert clean["return_outlier"].dtype == bool
    assert clean["ratio_discontinuity"].dtype == bool
    assert not clean["return_outlier"].any()
    assert not clean["ratio_discontinuity"].any()


def test_excludes_tickers_below_min_history(make_prices) -> None:
    """Given a price frame whose tickers have fewer rows than min_history_days.
    When clean_prices is called with min_history_days=5.
    Then all tickers are excluded with reason insufficient_history and the clean frame is
    empty with flag columns.
    """
    source = make_prices(periods=3)

    clean, exclusions = clean_prices(source, min_history_days=5)

    assert clean.empty
    assert set(exclusions["ticker"]) == {"AAA", "BBB"}
    assert set(exclusions["reason"]) == {"insufficient_history"}
    assert exclusions["rows"].tolist() == [3, 3]
    assert "return_outlier" in clean.columns


def test_min_history_boundary_is_inclusive(make_prices) -> None:
    """Given tickers with exactly min_history_days rows.
    When clean_prices is called with min_history_days=5.
    Then the boundary is accepted, yielding no exclusions and all rows kept.
    """
    clean, exclusions = clean_prices(make_prices(periods=5), min_history_days=5)

    assert exclusions.empty
    assert len(clean) == 10


def test_excludes_late_listing_when_configured(make_prices) -> None:
    """Given one ticker starting before and another after min_start_date.
    When clean_prices is called with min_start_date configured.
    Then only the late-listing ticker is excluded with reason late_listing.
    """
    source = pd.concat(
        [
            make_prices(tickers=["AAA"], periods=10, start="2020-01-01"),
            make_prices(tickers=["BBB"], periods=10, start="2020-02-01"),
        ],
        ignore_index=True,
    )

    clean, exclusions = clean_prices(source, min_history_days=5, min_start_date="2020-01-15")

    assert clean["ticker"].unique().tolist() == ["AAA"]
    assert exclusions["ticker"].tolist() == ["BBB"]
    assert exclusions["reason"].iloc[0] == "late_listing"


def test_excludes_nonpositive_prices(make_prices) -> None:
    """Given a ticker with a non-positive close price.
    When clean_prices is called.
    Then that ticker is excluded with reason invalid_prices and only valid tickers remain.
    """
    source = make_prices(periods=10)
    source.loc[(source["ticker"] == "BBB") & (source.index == 10), "close"] = 0.0

    clean, exclusions = clean_prices(source, min_history_days=5)

    assert clean["ticker"].unique().tolist() == ["AAA"]
    assert exclusions["ticker"].tolist() == ["BBB"]
    assert exclusions["reason"].iloc[0] == "invalid_prices"


def test_clean_deduplicates_and_sorts(make_prices) -> None:
    """Given a shuffled price frame containing a duplicate row.
    When clean_prices is called.
    Then duplicates are removed and output is sorted by ticker and date.
    """
    source = make_prices(periods=10)
    duplicated = pd.concat([source, source.iloc[[0]]], ignore_index=True)
    shuffled = duplicated.sample(frac=1.0, random_state=7).reset_index(drop=True)

    clean, exclusions = clean_prices(shuffled, min_history_days=5)

    assert exclusions.empty
    assert len(clean) == len(source)
    assert clean[["ticker", "date"]].equals(
        source.sort_values(["ticker", "date"]).reset_index(drop=True)[["ticker", "date"]]
    )


def test_flags_return_outliers(make_prices) -> None:
    """Given a ticker with all price fields multiplied by 3 on the last date.
    When clean_prices is called.
    Then that row is flagged as a return outlier and no ratio discontinuity is flagged.
    """
    source = make_prices(periods=5)
    last = source["date"].max()
    mask = (source["ticker"] == "AAA") & (source["date"] == last)
    for column in ["open", "high", "low", "close", "adj_close"]:
        source.loc[mask, column] *= 3.0

    clean, _ = clean_prices(source, min_history_days=2)

    flagged = clean.loc[clean["return_outlier"], ["ticker", "date"]]
    assert len(flagged) == 1
    assert flagged.iloc[0]["ticker"] == "AAA"
    assert flagged.iloc[0]["date"] == last
    assert not clean["ratio_discontinuity"].any()


def test_flags_adjustment_discontinuity(make_prices) -> None:
    """Given a ticker whose adj_close is multiplied by 3 on the last date only.
    When clean_prices is called.
    Then that row is flagged with ratio_discontinuity.
    """
    source = make_prices(periods=5)
    last = source["date"].max()
    mask = (source["ticker"] == "AAA") & (source["date"] == last)
    source.loc[mask, "adj_close"] *= 3.0

    clean, _ = clean_prices(source, min_history_days=2)

    flagged = clean.loc[clean["ratio_discontinuity"], ["ticker", "date"]]
    assert len(flagged) == 1
    assert flagged.iloc[0]["date"] == last


def test_clean_prices_does_not_mutate_input(make_prices) -> None:
    """Given a price frame copied before cleaning.
    When clean_prices is called.
    Then the original input frame remains unchanged.
    """
    source = make_prices(periods=10)
    original = source.copy(deep=True)

    clean_prices(source, min_history_days=5)

    pd.testing.assert_frame_equal(source, original)


def test_single_nan_row_is_dropped_without_excluding_ticker(make_prices) -> None:
    """Given a ticker with one row having NaN close and adj_close.
    When clean_prices is called with stats_out.
    Then the row is dropped, the ticker is kept with remaining rows, and missing_price_rows
    is 1.
    """
    source = make_prices(periods=10)
    mask = (source["ticker"] == "AAA") & (source["date"] == source["date"].iloc[2])
    source.loc[mask, "close"] = float("nan")
    source.loc[mask, "adj_close"] = float("nan")
    stats: dict = {}

    clean, exclusions = clean_prices(source, min_history_days=5, stats_out=stats)

    assert exclusions.empty
    assert set(clean["ticker"].unique()) == {"AAA", "BBB"}
    assert int((clean["ticker"] == "AAA").sum()) == 9
    assert stats["missing_price_rows"] == 1


def test_anomaly_policy_keep_or_exclude_flagged_rows(make_prices) -> None:
    """Given cleaned data containing a flagged anomaly row.
    When apply_anomaly_policy is called with keep_flagged, exclude, and an unknown policy.
    Then keep_flagged retains all rows, exclude drops the flagged row and clears flags, and
    unknown raises ValueError.
    """
    source = make_prices(periods=5)
    last = source["date"].max()
    mask = (source["ticker"] == "AAA") & (source["date"] == last)
    for column in ["open", "high", "low", "close", "adj_close"]:
        source.loc[mask, column] *= 3.0

    clean, _ = clean_prices(source, min_history_days=2)

    kept = apply_anomaly_policy(clean, policy="keep_flagged")
    excluded = apply_anomaly_policy(clean, policy="exclude")
    assert len(kept) == len(clean)
    assert len(excluded) == len(clean) - 1
    assert not excluded["return_outlier"].any()
    assert not excluded["ratio_discontinuity"].any()
    with pytest.raises(ValueError, match="policy"):
        apply_anomaly_policy(clean, policy="unknown")


def test_return_and_ratio_thresholds_are_independent(make_prices) -> None:
    """Given a 50% adj_close jump with max_abs_return=0.6 and max_ratio_jump=0.2.
    When clean_prices is called.
    Then ratio_discontinuity is true while return_outlier is false for the jumped row.
    """
    source = make_prices(periods=5)
    last = source["date"].max()
    mask = (source["ticker"] == "AAA") & (source["date"] == last)
    # 50% adjusted-close jump with max_ratio_jump=0.2 and max_abs_return=0.6:
    # ratio flag fires, return flag does not (~51% is below 60%).
    source.loc[mask, "adj_close"] *= 1.5

    clean, _ = clean_prices(source, min_history_days=2, max_abs_return=0.6, max_ratio_jump=0.2)

    flagged = clean.loc[mask].iloc[0]
    assert bool(flagged["ratio_discontinuity"]) is True
    assert bool(flagged["return_outlier"]) is False


def test_exclusion_dates_use_timestamps(make_prices) -> None:
    """Given tickers excluded for insufficient history.
    When clean_prices returns exclusions.
    Then first_date and last_date values are pandas Timestamps.
    """
    source = make_prices(periods=3)

    _, exclusions = clean_prices(source, min_history_days=5)

    assert isinstance(exclusions["first_date"].iloc[0], pd.Timestamp)
    assert isinstance(exclusions["last_date"].iloc[0], pd.Timestamp)


def test_all_nan_ticker_is_excluded_as_missing_prices(make_prices) -> None:
    """Given one ticker with all price and volume fields NaN alongside a valid ticker.
    When clean_prices is called with stats_out.
    Then the NaN ticker is excluded as missing_prices with its row count and date bounds,
    and missing_price_rows reflects all its rows.
    """
    aaa = make_prices(tickers=("AAA",), periods=10)
    zzz = make_prices(tickers=("ZZZ",), periods=10)
    zzz.loc[:, ["open", "high", "low", "close", "adj_close", "volume"]] = float("nan")
    source = pd.concat([aaa, zzz], ignore_index=True)
    zzz_dates = source.loc[source["ticker"] == "ZZZ", "date"]
    stats: dict = {}

    clean, exclusions = clean_prices(source, min_history_days=5, stats_out=stats)

    assert set(clean["ticker"].unique()) == {"AAA"}
    assert exclusions["ticker"].tolist() == ["ZZZ"]
    row = exclusions.iloc[0]
    assert row["reason"] == "missing_prices"
    assert int(row["rows"]) == 10
    assert row["first_date"] == zzz_dates.min()
    assert row["last_date"] == zzz_dates.max()
    assert stats["missing_price_rows"] == 10


def test_only_all_nan_tickers_yields_empty_clean_with_flag_columns(make_prices) -> None:
    """Given a price frame where every ticker has all price and volume fields NaN.
    When clean_prices is called.
    Then the clean frame is empty with boolean flag columns and the ticker is excluded as
    missing_prices.
    """
    source = make_prices(tickers=("ZZZ",), periods=5)
    source.loc[:, ["open", "high", "low", "close", "adj_close", "volume"]] = float("nan")

    clean, exclusions = clean_prices(source, min_history_days=2)

    assert clean.empty
    assert "return_outlier" in clean.columns
    assert "ratio_discontinuity" in clean.columns
    assert clean["return_outlier"].dtype == bool
    assert exclusions["ticker"].tolist() == ["ZZZ"]
    assert exclusions["reason"].tolist() == ["missing_prices"]
    assert int(exclusions["rows"].iloc[0]) == 5


def test_missing_prices_takes_precedence_over_insufficient_history(make_prices) -> None:
    """Given a ticker with all NaN close and adj_close and a high min_history_days threshold.
    When clean_prices is called.
    Then the exclusion reason is missing_prices rather than insufficient_history.
    """
    source = make_prices(tickers=("ZZZ",), periods=5)
    source["close"] = float("nan")
    source["adj_close"] = float("nan")

    _, exclusions = clean_prices(source, min_history_days=100)

    assert exclusions["reason"].tolist() == ["missing_prices"]


def test_duplicate_stats_for_identical_rows(make_prices) -> None:
    """Given a price frame containing an identical duplicate row.
    When clean_prices is called with stats_out.
    Then one duplicate row is removed and duplicate_conflicts is 0.
    """
    source = make_prices(tickers=("AAA",), periods=5)
    duplicated = pd.concat([source, source.iloc[[0]]], ignore_index=True)
    stats: dict = {}

    clean, _ = clean_prices(duplicated, min_history_days=2, stats_out=stats)

    assert len(clean) == len(source)
    assert stats["duplicate_rows_removed"] == 1
    assert stats["duplicate_conflicts"] == 0


def test_duplicate_conflict_keeps_last_row_and_counts_conflict(make_prices) -> None:
    """Given a price frame with a duplicate date whose later row has different prices.
    When clean_prices is called with stats_out.
    Then the last row's values are kept and one duplicate conflict is counted.
    """
    source = make_prices(tickers=("AAA",), periods=5)
    duplicate = source.iloc[[0]].copy()
    duplicate["close"] = float(source.iloc[0]["close"]) + 50.0
    duplicate["adj_close"] = float(source.iloc[0]["adj_close"]) + 50.0
    combined = pd.concat([source, duplicate], ignore_index=True)
    stats: dict = {}

    clean, _ = clean_prices(combined, min_history_days=2, stats_out=stats)

    key_date = source.iloc[0]["date"]
    kept = clean.loc[clean["date"] == key_date].iloc[0]
    assert float(kept["close"]) == float(duplicate.iloc[0]["close"])
    assert stats["duplicate_rows_removed"] == 1
    assert stats["duplicate_conflicts"] == 1
