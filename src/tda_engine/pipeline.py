"""Phase 0 dataset assembly: clean inputs, build labels and reports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tda_engine.config import ProjectConfig
from tda_engine.data.clean import clean_prices
from tda_engine.data.earnings import dedup_earnings, effective_trading_date
from tda_engine.data.labels import forward_drawdown, make_drawdown_labels
from tda_engine.data.validate import ValidationReport, validate_earnings, validate_prices
from tda_engine.io.earnings import load_earnings
from tda_engine.io.market import load_market_data
from tda_engine.io.prices import load_prices


@dataclass
class Phase0Result:
    prices: pd.DataFrame
    earnings: pd.DataFrame
    exclusions: pd.DataFrame
    index_level: pd.Series
    labels: pd.DataFrame
    event_rates: pd.DataFrame
    price_report: ValidationReport
    earnings_report: ValidationReport


def build_index_level(
    clean_prices: pd.DataFrame,
    *,
    market_path: Path | None = None,
    symbol: str = "^GSPC",
    price_field: str = "adj_close",
) -> tuple[pd.Series, str]:
    """Return a daily index level and its name.

    Uses the external ``^GSPC`` series when available. Otherwise falls back to
    an equal-weight proxy built from the cleaned panel; the proxy is documented
    as survivorship-biased and is only a Phase 0 convenience.
    """
    if market_path is not None and Path(market_path).exists():
        market = load_market_data(market_path, symbol=symbol)
        if not market.empty:
            level = market.set_index("date")["close"].astype(float)
            # Holiday placeholders arrive with NaN close; they are not sessions.
            level = level.dropna().sort_index()
            level = level[~level.index.duplicated(keep="last")]
            return level.rename("index_level"), symbol

    working = clean_prices.sort_values(["ticker", "date"]).copy()
    working["_return"] = working.groupby("ticker", observed=True)[price_field].pct_change()
    daily = working.groupby("date", observed=True)["_return"].mean()
    if not daily.empty and pd.isna(daily.iloc[0]):
        daily.iloc[0] = 0.0
    daily = daily.dropna()
    level = (1.0 + daily).cumprod().rename("index_level")
    return level, "EW_PROXY"


def event_rate_table(
    index_level: pd.Series,
    *,
    horizons: tuple[int, ...] = (10, 20),
    thresholds: tuple[float, ...] = (0.05, 0.07, 0.10),
) -> pd.DataFrame:
    """Event rates for a grid of horizons and drawdown thresholds."""
    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        for threshold in thresholds:
            labels = make_drawdown_labels(
                index_level, horizon=horizon, threshold=threshold
            )
            valid = labels.notna()
            rows.append(
                {
                    "horizon_days": horizon,
                    "threshold": threshold,
                    "event_rate": float(labels.mean()),
                    "n_events": int(labels.sum()),
                    "n_valid": int(valid.sum()),
                }
            )
    return pd.DataFrame(rows)


def _write_reports(
    config: ProjectConfig,
    *,
    result: Phase0Result,
    reports_dir: Path,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "prices_validation": result.price_report.to_dict(),
        "earnings_validation": result.earnings_report.to_dict(),
        "rows": {
            "prices_clean": int(len(result.prices)),
            "earnings_clean": int(len(result.earnings)),
            "excluded_tickers": int(len(result.exclusions)),
        },
        "exclusions_by_reason": {
            str(key): int(value)
            for key, value in result.exclusions["reason"].value_counts().items()
        }
        if not result.exclusions.empty
        else {},
        "index": {
            "name": str(result.index_level.name),
            "start": str(result.index_level.index.min().date()),
            "end": str(result.index_level.index.max().date()),
            "observations": int(len(result.index_level)),
        },
        "labels": {
            "horizon_days": config.labels.horizon_days,
            "drawdown_threshold": config.labels.drawdown_threshold,
            "event_rate": float(result.labels["label"].mean()),
            "n_events": int(result.labels["label"].sum()),
            "n_valid": int(result.labels["label"].notna().sum()),
        },
    }
    (reports_dir / "data_quality.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    result.exclusions.to_csv(reports_dir / "exclusions.csv", index=False)
    result.event_rates.to_csv(reports_dir / "event_rates.csv", index=False)

    summary = [
        "# Phase 0 Data Summary",
        "",
        f"- Price rows (clean): {len(result.prices):,}",
        f"- Earnings rows (clean): {len(result.earnings):,}",
        f"- Excluded tickers: {len(result.exclusions):,}",
        f"- Index: {result.index_level.name} "
        f"({result.index_level.index.min().date()} -> {result.index_level.index.max().date()})",
        f"- Event rate (H={config.labels.horizon_days}, "
        f"delta={config.labels.drawdown_threshold:.0%}): "
        f"{result.labels['label'].mean():.2%}",
        "",
        "## Exclusions by reason",
        "",
    ]
    if result.exclusions.empty:
        summary.append("None.")
    else:
        for reason, count in result.exclusions["reason"].value_counts().items():
            summary.append(f"- `{reason}`: {count}")
    summary.extend(
        [
            "",
            "## Event-rate grid",
            "",
            result.event_rates.to_string(index=False),
            "",
            "See `data_quality.json` for the full validation report.",
        ]
    )
    (reports_dir / "phase0_summary.md").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )


def build_phase0_dataset(
    config: ProjectConfig,
    *,
    write: bool = True,
) -> Phase0Result:
    """Load, validate, clean and label the Phase 0 dataset."""
    prices = load_prices(config.paths.prices_parquet)
    earnings = load_earnings(config.paths.earnings_clean)

    price_report = validate_prices(
        prices,
        min_history_days=config.data.min_history_days,
        max_abs_return=config.data.max_abs_return,
        price_field=config.data.price_field,
    )
    earnings_report = validate_earnings(earnings)

    clean, exclusions = clean_prices(
        prices,
        min_history_days=config.data.min_history_days,
        min_start_date=config.data.min_start_date,
        max_abs_return=config.data.max_abs_return,
        price_field=config.data.price_field,
    )

    earnings_clean = dedup_earnings(earnings)
    trading_days = pd.DatetimeIndex(sorted(clean["date"].unique()))
    earnings_clean = effective_trading_date(earnings_clean, trading_days)

    index_level, index_name = build_index_level(
        clean,
        market_path=config.paths.market_data,
        symbol=config.market.index_symbol,
        price_field=config.data.price_field,
    )
    index_level.name = index_name

    drawdown = forward_drawdown(index_level, config.labels.horizon_days)
    label_series = make_drawdown_labels(
        index_level,
        horizon=config.labels.horizon_days,
        threshold=config.labels.drawdown_threshold,
    )
    labels = pd.DataFrame(
        {
            "date": index_level.index,
            "index_name": index_name,
            "index_level": index_level.to_numpy(),
            "forward_drawdown": drawdown.to_numpy(),
            "label": label_series.to_numpy(),
        }
    )
    rates = event_rate_table(index_level)

    result = Phase0Result(
        prices=clean,
        earnings=earnings_clean,
        exclusions=exclusions,
        index_level=index_level,
        labels=labels,
        event_rates=rates,
        price_report=price_report,
        earnings_report=earnings_report,
    )

    if write:
        config.paths.data_processed.mkdir(parents=True, exist_ok=True)
        clean.to_parquet(config.paths.prices_clean, index=False)
        earnings_clean.to_parquet(config.paths.earnings_clean_parquet, index=False)
        labels.to_parquet(config.paths.labels_parquet, index=False)
        _write_reports(config, result=result, reports_dir=config.paths.root / "reports")

    return result
