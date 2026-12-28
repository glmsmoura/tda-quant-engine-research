# Data Layout and Provenance

Large data files are intentionally **not tracked by Git**. They live under `data/`
and are documented here plus in `data/manifest.json` (SHA-256 checksums, byte sizes,
row and column counts). See also [`data/README.md`](../data/README.md).

Related project documents: [README.md](../README.md),
[CONTEXT.md](../CONTEXT.md), [TODO.md](../TODO.md), [AGENTS.md](../AGENTS.md),
[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md), [PHASE1_PLAN.md](PHASE1_PLAN.md),
[ARCHITECTURE.md](ARCHITECTURE.md), [TESTING.md](TESTING.md),
[PROJECT_STATUS.md](PROJECT_STATUS.md), [INSPIRATIONS.md](INSPIRATIONS.md).

## Layout

```
data/
├── raw/          # original, immutable inputs
│   ├── sp500_earnings_announcements.csv
│   └── quant500_ohlcv_2003_2026.parquet
├── processed/    # derived, reproducible outputs (tda-extract-earnings and
│                 # tda-build-dataset)
│   ├── cleaned_earnings_data.csv
│   ├── prices_clean.parquet
│   ├── earnings_clean.parquet
│   └── labels.parquet
├── external/     # third-party series (scripts/fetch_market_data.py)
│   └── market_data.parquet
├── metadata/     # small reference files
│   └── failed_tickers_yfinance.csv
├── README.md     # tracked data-directory policy
└── manifest.json # checksums, sizes and row/column counts (tracked)

reports/          # tracked Phase 0/1 outputs
├── data_quality.json
├── exclusions.csv
├── event_rates.csv
├── phase0_summary.md
├── phase1_benchmark.json
└── phase1_lab.json
```

## Installation

Python **3.15+** is required by the pinned stack (pandas 3.x, scipy 1.18,
hypothesis 6.x, matplotlib 3.11). Install the pinned lock first, then the
package with dev extras. Isolated `uv` environments are recommended:

```bash
uv venv --python 3.15.3 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate
```

Or use the active Python environment directly:

```bash
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
python -m pip check
```

## Snapshot reconciliation (raw → processed)

Counts below are from `data/manifest.json` and
`reports/data_quality.json` for the local snapshot documented in this
repository's status report:

| Manifest entry | Path | Rows × columns | Notes |
|---|---|---|---|
| `earnings_raw` | `data/raw/sp500_earnings_announcements.csv` | 65,730 × 16 | Immutable comment-prefixed raw CSV (header plus caveats). |
| `earnings_clean` | `data/processed/cleaned_earnings_data.csv` | 65,730 × 16 | Parsed output of `tda-extract-earnings`; 808 companies. Same row count as raw because the manifest also counts only non-comment data rows (header excluded) and all snapshot data rows passed the parser filters. |
| `prices_parquet` | `data/raw/quant500_ohlcv_2003_2026.parquet` | 3,123,362 × 8 | Raw Quant500 OHLCV panel: 614 tickers, 2003-01-02 → 2026-12-16. |
| `failed_tickers` | `data/metadata/failed_tickers_yfinance.csv` | 194 × 1 | Yahoo Finance download failures (delisted/missing symbols). **Not** the same as cleaning exclusions: these tickers never entered the raw panel. |
| `market_data` | `data/external/market_data.parquet` | 12,063 × 8 | External series: `^GSPC` 6,030 rows and `^VIX` 6,033 rows, 2003-01-02 → 2026-12-18. |
| `prices_clean` | `data/processed/prices_clean.parquet` | 3,119,743 × 10 | Cleaned panel after dropping missing rows and excluding 31 tickers (all `insufficient_history`). Keeps 264 `return_outlier` and 7 `ratio_discontinuity` flags; 0 missing-price rows dropped; 0 duplicate rows removed and 0 conflicts. |
| `earnings_clean_parquet` | `data/processed/earnings_clean.parquet` | 64,754 × 20 | Deduplicated/effective-trading-date aligned announcements; 976 duplicate `(cik, announcement_date)` filings collapsed from the 65,730 cleaned CSV rows. |
| `labels_parquet` | `data/processed/labels.parquet` | 6,030 × 5 | Columns: `date`, `index_name`, `index_level`, `forward_drawdown`, `label`; `^GSPC` 2003-01-02 → 2026-12-18; event rate 8.75% (526 events / 6,010 valid rows). |

Why the numbers differ:

- **Raw earnings vs processed parquet:** `65,730` cleaned CSV rows collapse to
  `64,754` rows after `dedup_earnings` collapses multiple filings sharing
  `(cik, announcement_date)` (976 rows); `effective_trading_date` then maps
  each announcement to a trading session.
- **Raw prices vs clean prices:** `3,123,362` raw rows drop to `3,119,743`
  clean rows because 31 tickers with fewer than 500 sessions are excluded as
  `insufficient_history` (3,619 excluded rows, matching the difference; see
  `reports/exclusions.csv` and `reports/data_quality.json`). No missing-price
  rows were dropped and no duplicate rows were removed in this snapshot.
- **Failed tickers vs excluded tickers:** `194` tickers failed to download
  from Yahoo Finance and never entered the raw panel; `31` tickers were
  present in the raw panel but excluded by cleaning rules. Planned Phase 2/3
  feature panels use the 583 remaining tickers plus `^GSPC`/`^VIX`; Phase 2
  generates and freezes the market and exploratory earnings feature tables
  under `data/processed/phase2/` (see `reports/phase2_features.md`), while no
  market TDA analysis has been run yet.

## Sources

| File | Source | Notes |
|------|--------|-------|
| `sp500_earnings_announcements.csv` | quant500.com / SEC EDGAR 8-K item 2.02 | Original file with header caveats; do not edit |
| `cleaned_earnings_data.csv` | `tda-extract-earnings` | 65,730 filings, 808 companies, 2003-04-25 → 2026-12-16 |
| `quant500_ohlcv_2003_2026.parquet` | yfinance via `tda-fetch-ohlcv` | 3,123,362 rows, 614 tickers, 2003-01-02 → 2026-12-16 |
| `failed_tickers_yfinance.csv` | `tda-fetch-ohlcv` | 194 delisted/missing tickers (download failures, distinct from 31 cleaning exclusions) |
| `market_data.parquet` | `tda-fetch-market` / `scripts/fetch_market_data.py` | 12,063 rows (`^GSPC` 6,030, `^VIX` 6,033), 2003-01-02 → 2026-12-18 |
| `prices_clean.parquet` | `tda-build-dataset` / `scripts/build_dataset.py` | 3,119,743 rows, 10 columns (583 tickers after 31 cleaning exclusions) |
| `earnings_clean.parquet` | `tda-build-dataset` / `scripts/build_dataset.py` | 64,754 rows, 20 columns (deduplicated, trading-date aligned) |
| `labels.parquet` | `tda-build-dataset` / `scripts/build_dataset.py` | 6,030 rows, 5 columns (`date`, `index_name`, `index_level`, `forward_drawdown`, `label`) |

## Canonical commands

```bash
# 1. Extract cleaned earnings announcements from the raw CSV
tda-extract-earnings

# 2. Fetch the full Quant500 OHLCV panel and failed-ticker metadata
tda-fetch-ohlcv --start 2003-01-01 --end 2026-12-31

# 3. Fetch external market series (^GSPC, ^VIX)
python scripts/fetch_market_data.py

# 4. Build processed data, labels and Phase 0 reports
python scripts/build_dataset.py

# 5. Generate or verify the manifest
python scripts/make_data_manifest.py
python scripts/make_data_manifest.py --check

# 6. Run topology benchmark and record the H2 decision
python scripts/benchmark_topology.py

# 7. Run the synthetic calibration lab and controls (writes reports/phase1_lab.json)
python scripts/run_phase1_lab.py

# 8. Local quality gate (pip check, ruff, mypy, pytest)
bash scripts/check.sh
```

The topology benchmark decision is recorded in `reports/phase1_benchmark.json`
by `scripts/benchmark_topology.py`; the local quality gate is
`scripts/check.sh`.

After any data refresh, regenerate `data/manifest.json` and commit the updated
manifest. `--check` verifies checksums and shapes without rewriting the file and
exits non-zero on drift.

## Report provenance and regeneration

Phase 0 reports written by `tda-build-dataset` (equivalently
`python scripts/build_dataset.py`) are `data_quality.json`,
`exclusions.csv`, `event_rates.csv` and `phase0_summary.md`.
`reports/phase1_benchmark.json` is generated separately by
`scripts/benchmark_topology.py` and has no provenance block;
`reports/phase1_lab.json` is generated by `scripts/run_phase1_lab.py` and has
no provenance block either.

Only `reports/data_quality.json` contains the full `provenance` block, which
records:

- `manifest_path`: path to `data/manifest.json` relative to the project root
  (portable across machines);
- `manifest_sha256`: SHA-256 of the manifest used for the run;
- `git_commit`: the repository `HEAD` at generation time, which is the base
  commit *before* the commit that adds or updates the report;
- `command`: the command invoked;
- `generated_at`: UTC timestamp of generation.

`reports/phase0_summary.md` includes a partial provenance section with
`manifest_sha256`, `git_commit`, `command` and `generated_at` but without
`manifest_path`. The CSV reports (`exclusions.csv`, `event_rates.csv`) have no
provenance block.

The `data_policy` block in `reports/data_quality.json` (and the matching
`reports/phase0_summary.md` rows) records the anomaly flags, dropped
missing-price rows and duplicate handling counts (`duplicate_rows_removed`,
`duplicate_conflicts`).

`git_commit` and `generated_at` are informational snapshots of when a report
was produced; reports are not promised to be byte-for-byte reproducible across
regenerations. Regenerate Phase 0 reports with `tda-build-dataset` after
changing inputs or code, regenerate the benchmark with
`python scripts/benchmark_topology.py`, then verify the data snapshot
separately with `python scripts/make_data_manifest.py --check`.
