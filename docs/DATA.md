# Data Layout and Provenance

Large data files are intentionally **not tracked by Git**. They live under `data/`
and are documented here plus in `data/manifest.json` (SHA-256 checksums).

## Layout

```
data/
├── raw/          # original, immutable inputs
│   ├── sp500_earnings_announcements.csv
│   └── quant500_ohlcv_2003_2026.parquet
├── processed/    # derived, reproducible outputs
│   └── cleaned_earnings_data.csv
├── external/     # third-party series fetched later (^GSPC, ^VIX, ...)
├── metadata/     # small reference files
│   └── failed_tickers_yfinance.csv
└── manifest.json # checksums + sizes (tracked)
```

## Sources

| File | Source | Notes |
|------|--------|-------|
| `sp500_earnings_announcements.csv` | quant500.com / SEC EDGAR 8-K item 2.02 | Original file with header caveats; do not edit |
| `cleaned_earnings_data.csv` | `extract_earnings_data.py` | 65,730 filings, 808 companies, 2003-04-25 → 2026-12-16 |
| `quant500_ohlcv_2003_2026.parquet` | yfinance via `fetch_ohlcv_data.py` | 3,123,362 rows, 614 tickers, 2003-01-02 → 2026-12-16 |
| `failed_tickers_yfinance.csv` | `fetch_ohlcv_data.py` | 194 delisted/missing tickers |

## Reproducing the manifest

```bash
python scripts/make_data_manifest.py
```

Run it after any data refresh and commit the updated `data/manifest.json`.
