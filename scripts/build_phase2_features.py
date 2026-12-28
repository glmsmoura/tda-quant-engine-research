#!/usr/bin/env python3
"""Build and freeze Phase 2 market and exploratory earnings feature artifacts."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tda_engine.config import PROJECT_ROOT, ProjectConfig, load_config
from tda_engine.data.splits import WalkForwardSplit
from tda_engine.features.market import (
    DEFAULT_NORMALIZATION_MIN_PERIODS,
    DEFAULT_NORMALIZATION_WINDOW,
)
from tda_engine.io.manifest import check_manifest
from tda_engine.io.phase2 import (
    DEFAULT_PHASE2_OUTPUT_SUBDIR,
    build_phase2_feature_tables,
    load_phase2_inputs,
    verify_phase2_snapshot,
    write_phase2_artifacts,
)


def _phase2_parameters(
    config: ProjectConfig,
    *,
    eligible_ticker_count: int,
) -> dict[str, Any]:
    return {
        "protocol_version": config.protocol_version,
        "window": config.embedding.window,
        "stride": config.embedding.stride,
        "dim_range": list(config.embedding.dim_range),
        "max_delay": config.embedding.max_delay,
        "normalization_window": DEFAULT_NORMALIZATION_WINDOW,
        "normalization_min_periods": DEFAULT_NORMALIZATION_MIN_PERIODS,
        "homology_dimensions": list(config.topology.homology_dimensions),
        "embedding_selection": (
            "AMI/FNN selected on each fold's training rows only and locked for test rows; "
            "fold-0 parameters also fill pre-first-fold rows"
        ),
        "walk_forward": {
            "train_years": config.validation.train_years,
            "test_months": config.validation.test_months,
            "embargo_days": config.validation.embargo_days,
            "horizon_days": config.labels.horizon_days,
            "expanding": config.validation.expanding,
            "min_train_days": config.validation.min_train_days,
            "purge_days": config.labels.horizon_days + config.validation.embargo_days,
        },
        "label_definition": {
            "horizon_days": config.labels.horizon_days,
            "drawdown_threshold": config.labels.drawdown_threshold,
            "feature_label_alignment": "feature at t uses data <= t; label starts at t+1",
        },
        "normalization": {
            "method": "trailing robust z (median/IQR, mean/std fallback)",
            "lookback_sessions": DEFAULT_NORMALIZATION_WINDOW,
            "min_periods": DEFAULT_NORMALIZATION_MIN_PERIODS,
            "causal": True,
        },
        "earnings_exploratory": {
            "tier": "exploratory",
            "primary_test_allowed": False,
            "eligible_ticker_count": int(eligible_ticker_count),
            "density_window_sessions": 20,
            "alignment": (
                "effective_date rolled forward to the next trading session; "
                "session t uses only announcements known by its close "
                "(announcement_date < t, or announcement_date == t with "
                "session_used != 'after_close'); pre-effective indicator uses "
                "known records whose effective session is later than t"
            ),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--snapshot", default="reports/phase2_snapshot.json")
    parser.add_argument("--output-subdir", default=DEFAULT_PHASE2_OUTPUT_SUBDIR)
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    snapshot_path = Path(args.snapshot)
    snapshot_file = snapshot_path if snapshot_path.is_absolute() else root / snapshot_path

    started = time.perf_counter()
    manifest_check = check_manifest(root)
    if not manifest_check.ok:
        for problem in manifest_check.problems:
            print(f"manifest check failed: {problem}", file=sys.stderr)
        return 2
    snapshot = verify_phase2_snapshot(root, snapshot_file)
    config = load_config(root)
    if config.embedding.stride != 1:
        raise ValueError("Phase 2 primary feature extraction requires frozen daily stride=1")
    if "^VIX" not in config.market.symbols:
        raise ValueError("frozen Phase 2 inputs require '^VIX' in market symbols")
    inputs = load_phase2_inputs(
        market_path=config.paths.market_data,
        prices_path=config.paths.prices_clean,
        earnings_path=config.paths.earnings_clean_parquet,
        index_symbol=config.market.index_symbol,
        vix_symbol="^VIX",
    )
    load_seconds = time.perf_counter() - started

    splitter = WalkForwardSplit(
        train_years=config.validation.train_years,
        test_months=config.validation.test_months,
        embargo_days=config.validation.embargo_days,
        horizon_days=config.labels.horizon_days,
        expanding=config.validation.expanding,
        min_train_days=config.validation.min_train_days,
    )
    folds = list(splitter.split(inputs.gspc_prices.index))
    if not folds:
        raise ValueError("frozen walk-forward settings produced no folds for this snapshot")

    build_started = time.perf_counter()
    build = build_phase2_feature_tables(
        gspc_prices=inputs.gspc_prices,
        panel_prices=inputs.panel_prices,
        vix_close=inputs.vix_close,
        earnings=inputs.earnings,
        folds=folds,
        window=config.embedding.window,
        dim_range=config.embedding.dim_range,
        max_delay=config.embedding.max_delay,
        normalization_window=DEFAULT_NORMALIZATION_WINDOW,
        normalization_min_periods=DEFAULT_NORMALIZATION_MIN_PERIODS,
    )
    build_seconds = time.perf_counter() - build_started
    parameters = _phase2_parameters(
        config,
        eligible_ticker_count=int(inputs.panel_prices.shape[1]),
    )
    runtime = {
        **build.runtime,
        "load_seconds": float(load_seconds),
        "build_seconds": float(build_seconds),
        "total_seconds": float(time.perf_counter() - started),
    }
    manifest = write_phase2_artifacts(
        root,
        build,
        snapshot_path=args.snapshot,
        command="python scripts/build_phase2_features.py",
        parameters=parameters,
        runtime=runtime,
        output_subdir=args.output_subdir,
    )
    market_entry = manifest["outputs"]["market_features"]
    earnings_entry = manifest["outputs"]["earnings_features"]
    fold_entry = manifest["outputs"]["fold_parameters"]
    print(
        "Phase 2 features frozen: "
        f"{market_entry['rows']} market rows x {len(market_entry['feature_columns'])} features, "
        f"{earnings_entry['rows']} earnings rows, "
        f"{fold_entry['rows']} folds; "
        f"mask_B_T_primary={build.audit['market_masks']['overall']['mask_B_T_primary_rows']}; "
        f"protocol={snapshot.get('protocol_version', '')}"
    )
    print(
        f"Wrote {market_entry['path']}, {earnings_entry['path']}, "
        f"{fold_entry['path']}, reports/phase2_audit.json, reports/phase2_feature_manifest.json"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
