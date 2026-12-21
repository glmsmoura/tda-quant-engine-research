# Data Layout and Provenance

Large data files are intentionally **not tracked by Git**. They live under `data/`
and are documented here plus in `data/manifest.json` (SHA-256 checksums, byte sizes,
row and column counts). See also [`data/README.md`](../data/README.md).

Related project documents: [CONTEXT.md](../CONTEXT.md),
[TODO.md](../TODO.md), [AGENTS.md](../AGENTS.md),
[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md), [PHASE1_PLAN.md](PHASE1_PLAN.md),
[INSPIRATIONS.md](INSPIRATIONS.md).

## Layout

```
data/
├── raw/          # original, immutable inputs
│   ├── sp500_earnings_announcements.csv
│   └── quant500_ohlcv_2003_2026.parquet
├── processed/    # derived, reproducible outputs (scripts/build_dataset.py)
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

reports/          # tracked Phase 0 outputs
├── data_quality.json
├── exclusions.csv
├── event_rates.csv
└── phase0_summary.md
```

## Installation

Install the package once (editable) so the canonical scripts can import
`tda_engine` without path hacks:

```bash
pip install -e ".[dev]"
```

## Sources

| File | Source | Notes |
|------|--------|-------|
| `sp500_earnings_announcements.csv` | quant500.com / SEC EDGAR 8-K item 2.02 | Original file with header caveats; do not edit |
| `cleaned_earnings_data.csv` | `tda-extract-earnings` | 65,730 filings, 808 companies, 2003-04-25 → 2026-12-16 |
| `quant500_ohlcv_2003_2026.parquet` | yfinance via `tda-fetch-ohlcv` | 3,123,362 rows, 614 tickers, 2003-01-02 → 2026-12-16 |
| `failed_tickers_yfinance.csv` | `tda-fetch-ohlcv` | 194 delisted/missing tickers |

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
```

After any data refresh, regenerate `data/manifest.json` and commit the updated
manifest. `--check` verifies checksums and shapes without rewriting the file and
exits non-zero on drift.
