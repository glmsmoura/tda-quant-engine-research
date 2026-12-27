#!/usr/bin/env python3
"""Freeze the Phase 2 data snapshot and drawdown episodes before any market TDA."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from tda_engine.config import PROJECT_ROOT
from tda_engine.data.episodes import detect_drawdown_episodes
from tda_engine.io.manifest import sha256
from tda_engine.io.snapshot import build_phase2_snapshot, write_phase2_snapshot


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--snapshot", default="reports/phase2_snapshot.json")
    parser.add_argument("--episodes", default="reports/phase2_episodes.csv")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    snapshot_path = root / args.snapshot
    episodes_path = root / args.episodes

    market_path = root / "data" / "external" / "market_data.parquet"
    market = pd.read_parquet(market_path)
    gspc = (
        market.loc[market["symbol"] == "^GSPC"].sort_values("date").set_index("date")["adj_close"]
    )
    episodes = detect_drawdown_episodes(gspc, threshold=0.10, peak_window=252)
    episodes_path.parent.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(episodes_path, index=False, date_format="%Y-%m-%d")

    snapshot = build_phase2_snapshot(
        root,
        command="python scripts/freeze_phase2_snapshot.py",
    )
    snapshot["episodes"] = {
        "path": args.episodes,
        "rows": int(len(episodes)),
        "columns": int(len(episodes.columns)),
        "sha256": sha256(episodes_path),
        "rule": "drawdown >= 10% from 252-session rolling peak; one recovery-defined episode",
    }
    write_phase2_snapshot(snapshot, snapshot_path)
    print(f"Wrote {snapshot_path.relative_to(root)} and {episodes_path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
