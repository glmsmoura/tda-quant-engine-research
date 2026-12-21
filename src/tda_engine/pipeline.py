"""Phase 0 dataset assembly: clean inputs, build labels and reports."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from tda_engine.config import LabelConfig, ProjectConfig
from tda_engine.data.clean import ANOMALY_POLICY, clean_prices
from tda_engine.data.earnings import dedup_earnings, effective_trading_date
from tda_engine.data.labels import forward_drawdown, make_drawdown_labels
from tda_engine.data.validate import ValidationReport, validate_earnings, validate_prices
from tda_engine.io.earnings import load_earnings
from tda_engine.io.market import load_market_data
from tda_engine.io.prices import load_prices
from tda_engine.io.safety import ensure_not_within


@dataclass(frozen=True)
class Phase0Result:
    prices: pd.DataFrame
    earnings: pd.DataFrame
    exclusions: pd.DataFrame
    index_level: pd.Series
    labels: pd.DataFrame
    event_rates: pd.DataFrame
    price_report: ValidationReport
    earnings_report: ValidationReport
    cleaning_stats: dict[str, Any] = field(default_factory=dict)


def build_index_level(
    clean_prices: pd.DataFrame,
    *,
    market_path: Path | None = None,
    symbol: str = "^GSPC",
    price_field: str = "adj_close",
) -> tuple[pd.Series, str]:
    """Return a daily index level and its name.

    Uses the external ``^GSPC`` series when available, reading ``price_field``
    (``adj_close`` by default, matching ``docs/ANALYSIS_PLAN.md`` §2.1). If the
    requested field is absent, it falls back explicitly to ``close``. Otherwise
    it falls back to an equal-weight proxy built from the cleaned panel; the
    proxy is documented as survivorship-biased and is only a Phase 0
    convenience.
    """
    if market_path is not None and Path(market_path).exists():
        market = load_market_data(market_path, symbol=symbol)
        if not market.empty:
            if price_field in market.columns:
                selected_field = price_field
            elif "close" in market.columns:
                selected_field = "close"
            else:
                raise ValueError(f"Market data has neither '{price_field}' nor fallback 'close'")
            level = market.set_index("date")[selected_field].astype(float)
            # Holiday placeholders arrive with NaN close; they are not sessions.
            level = level.dropna().sort_index()
            level = level[~level.index.duplicated(keep="last")]
            return level.rename("index_level"), symbol

    working = clean_prices.sort_values(["ticker", "date"]).copy()
    working["_return"] = working.groupby("ticker", observed=True)[price_field].pct_change(
        fill_method=None
    )
    daily = working.groupby("date", observed=True)["_return"].mean()
    if not daily.empty and pd.isna(daily.iloc[0]):
        daily.iloc[0] = 0.0
    daily = daily.dropna().sort_index()
    level = (1.0 + daily).cumprod().rename("index_level")
    return level, "EW_PROXY"


def event_rate_grid(label_config: LabelConfig) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return the sorted sensitivity grid derived from the label config."""
    horizons = tuple(sorted({label_config.horizon_days, *label_config.horizon_sensitivity}))
    thresholds = tuple(
        sorted({label_config.drawdown_threshold, *label_config.threshold_sensitivity})
    )
    return horizons, thresholds


def event_rate_table(
    index_level: pd.Series,
    *,
    label_config: LabelConfig,
) -> pd.DataFrame:
    """Event rates for the config-driven horizon and drawdown grid."""
    horizons, thresholds = event_rate_grid(label_config)
    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        for threshold in thresholds:
            labels = make_drawdown_labels(index_level, horizon=horizon, threshold=threshold)
            valid = labels.notna()
            n_valid = int(valid.sum())
            n_events = int(labels.sum())
            event_rate = float(n_events / n_valid) if n_valid else float("nan")
            rows.append(
                {
                    "horizon_days": horizon,
                    "threshold": threshold,
                    "event_rate": event_rate,
                    "n_events": n_events,
                    "n_valid": n_valid,
                }
            )
    return pd.DataFrame(rows)


def _git_commit(root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    return commit or None


def build_provenance(config: ProjectConfig, *, command: str | None = None) -> dict[str, Any]:
    """Collect reproducibility metadata stored with generated reports."""
    manifest_path = config.paths.manifest
    if manifest_path.exists():
        manifest_sha256: str | None = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    else:
        manifest_sha256 = None
    if command is None:
        argv = sys.argv or ["python"]
        command = " ".join([Path(argv[0]).name, *argv[1:]])
    manifest_relative = Path(os.path.relpath(manifest_path, config.paths.root)).as_posix()
    return {
        "manifest_sha256": manifest_sha256,
        "manifest_path": manifest_relative,
        "git_commit": _git_commit(config.paths.root),
        "command": command,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _write_reports(
    config: ProjectConfig,
    *,
    result: Phase0Result,
    reports_dir: Path,
    provenance: dict[str, Any],
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    anomaly_flags = {
        "return_outlier": int(result.prices["return_outlier"].sum())
        if "return_outlier" in result.prices.columns
        else 0,
        "ratio_discontinuity": int(result.prices["ratio_discontinuity"].sum())
        if "ratio_discontinuity" in result.prices.columns
        else 0,
    }
    payload = {
        "provenance": provenance,
        "data_policy": {
            "anomaly_policy": ANOMALY_POLICY,
            "anomaly_flags": anomaly_flags,
            "missing_price_rows_dropped": int(result.cleaning_stats.get("missing_price_rows", 0)),
            "duplicate_rows_removed": int(result.cleaning_stats.get("duplicate_rows_removed", 0)),
            "duplicate_conflicts": int(result.cleaning_stats.get("duplicate_conflicts", 0)),
            "max_abs_return": config.data.max_abs_return,
            "max_ratio_jump": config.data.max_ratio_jump,
        },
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
    result.exclusions.to_csv(reports_dir / "exclusions.csv", index=False, date_format="%Y-%m-%d")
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
        "## Data policy",
        "",
        f"- Anomaly policy: `{ANOMALY_POLICY}`",
        f"- Return outliers flagged: {anomaly_flags['return_outlier']:,} "
        f"(threshold {config.data.max_abs_return})",
        f"- Adjustment-ratio discontinuities flagged: "
        f"{anomaly_flags['ratio_discontinuity']:,} "
        f"(threshold {config.data.max_ratio_jump})",
        f"- Missing-price rows dropped: "
        f"{int(result.cleaning_stats.get('missing_price_rows', 0)):,}",
        f"- Duplicate rows removed: "
        f"{int(result.cleaning_stats.get('duplicate_rows_removed', 0)):,}",
        f"- Duplicate conflicts: {int(result.cleaning_stats.get('duplicate_conflicts', 0)):,}",
        "",
        "## Provenance",
        "",
        f"- Manifest SHA-256: `{provenance['manifest_sha256']}`",
        f"- Git commit: `{provenance['git_commit']}`",
        f"- Command: `{provenance['command']}`",
        f"- Generated at: `{provenance['generated_at']}`",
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
    (reports_dir / "phase0_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def build_phase0_dataset(
    config: ProjectConfig,
    *,
    write: bool = True,
    command: str | None = None,
) -> Phase0Result:
    """Load, validate, clean and label the Phase 0 dataset."""
    prices = load_prices(config.paths.prices_parquet)
    earnings = load_earnings(config.paths.earnings_clean)

    price_report = validate_prices(
        prices,
        min_history_days=config.data.min_history_days,
        max_abs_return=config.data.max_abs_return,
        max_ratio_jump=config.data.max_ratio_jump,
        price_field=config.data.price_field,
    )
    earnings_report = validate_earnings(earnings)

    cleaning_stats: dict[str, Any] = {}
    clean, exclusions = clean_prices(
        prices,
        min_history_days=config.data.min_history_days,
        min_start_date=config.data.min_start_date,
        max_abs_return=config.data.max_abs_return,
        max_ratio_jump=config.data.max_ratio_jump,
        price_field=config.data.price_field,
        stats_out=cleaning_stats,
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
    frame = pd.concat(
        [
            index_level.astype(float).rename("index_level"),
            drawdown.rename("forward_drawdown"),
            label_series.rename("label"),
        ],
        axis=1,
    )
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    labels = frame.reset_index()
    labels.insert(1, "index_name", index_name)
    rates = event_rate_table(index_level, label_config=config.labels)

    result = Phase0Result(
        prices=clean,
        earnings=earnings_clean,
        exclusions=exclusions,
        index_level=index_level,
        labels=labels,
        event_rates=rates,
        price_report=price_report,
        earnings_report=earnings_report,
        cleaning_stats=cleaning_stats,
    )

    if write:
        targets = (
            config.paths.prices_clean,
            config.paths.earnings_clean_parquet,
            config.paths.labels_parquet,
            config.paths.reports,
        )
        for target in targets:
            ensure_not_within(target, config.paths.data_raw, label="Phase 0 output")
        provenance = build_provenance(config, command=command)
        config.paths.data_processed.mkdir(parents=True, exist_ok=True)
        clean.to_parquet(config.paths.prices_clean, index=False)
        earnings_clean.to_parquet(config.paths.earnings_clean_parquet, index=False)
        labels.to_parquet(config.paths.labels_parquet, index=False)
        _write_reports(
            config,
            result=result,
            reports_dir=config.paths.reports,
            provenance=provenance,
        )

    return result
