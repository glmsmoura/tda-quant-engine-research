"""Tests for price cleaning and exclusion reporting."""

from __future__ import annotations

import pandas as pd

from tda_engine.data.clean import clean_prices


def test_clean_prices_keeps_good_tickers(make_prices) -> None:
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
    source = make_prices(periods=3)

    clean, exclusions = clean_prices(source, min_history_days=5)

    assert clean.empty
    assert set(exclusions["ticker"]) == {"AAA", "BBB"}
    assert set(exclusions["reason"]) == {"insufficient_history"}
    assert exclusions["rows"].tolist() == [3, 3]
    assert "return_outlier" in clean.columns


def test_min_history_boundary_is_inclusive(make_prices) -> None:
    clean, exclusions = clean_prices(make_prices(periods=5), min_history_days=5)

    assert exclusions.empty
    assert len(clean) == 10


def test_excludes_late_listing_when_configured(make_prices) -> None:
    source = pd.concat(
        [
            make_prices(tickers=["AAA"], periods=10, start="2020-01-01"),
            make_prices(tickers=["BBB"], periods=10, start="2020-02-01"),
        ],
        ignore_index=True,
    )

    clean, exclusions = clean_prices(
        source, min_history_days=5, min_start_date="2020-01-15"
    )

    assert clean["ticker"].unique().tolist() == ["AAA"]
    assert exclusions["ticker"].tolist() == ["BBB"]
    assert exclusions["reason"].iloc[0] == "late_listing"


def test_excludes_nonpositive_prices(make_prices) -> None:
    source = make_prices(periods=10)
    source.loc[(source["ticker"] == "BBB") & (source.index == 10), "close"] = 0.0

    clean, exclusions = clean_prices(source, min_history_days=5)

    assert clean["ticker"].unique().tolist() == ["AAA"]
    assert exclusions["ticker"].tolist() == ["BBB"]
    assert exclusions["reason"].iloc[0] == "invalid_prices"


def test_clean_deduplicates_and_sorts(make_prices) -> None:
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
    source = make_prices(periods=5)
    last = source["date"].max()
    mask = (source["ticker"] == "AAA") & (source["date"] == last)
    source.loc[mask, "adj_close"] *= 3.0

    clean, _ = clean_prices(source, min_history_days=2)

    flagged = clean.loc[clean["ratio_discontinuity"], ["ticker", "date"]]
    assert len(flagged) == 1
    assert flagged.iloc[0]["date"] == last


def test_clean_prices_does_not_mutate_input(make_prices) -> None:
    source = make_prices(periods=10)
    original = source.copy(deep=True)

    clean_prices(source, min_history_days=5)

    pd.testing.assert_frame_equal(source, original)
