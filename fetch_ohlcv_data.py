#!/usr/bin/env python3
"""
Fetch S&P 500 OHLCV price data from Yahoo Finance for TDA Quant Engine.

This script downloads historical price data for all tickers found in the
earnings announcements CSV, enabling Takens' Theorem-based topological analysis.

Uses yfinance (free) with rate-limiting to avoid IP blocks.
"""

import os
import time
import yfinance as yf
import pandas as pd
from tqdm import tqdm

# ==============================================================================
# CONFIGURATION
# ==============================================================================
QUANT500_CSV = "cleaned_earnings_data.csv"  # Use cleaned CSV (no comments)
OUTPUT_PARQUET = "quant500_ohlcv_2003_2026.parquet"
START_DATE = "2003-01-01"  # Safety buffer prior to April 2003
END_DATE = "2026-12-31"

PROVIDER = "yfinance"  # Options: "yfinance" (free) or "eodhd" (paid)


def get_unique_tickers(csv_path: str) -> list[str]:
    """Reads the Quant500 CSV and extracts clean, unique ticker symbols."""
    df = pd.read_csv(csv_path, usecols=["ticker"])
    tickers = df["ticker"].dropna().unique().tolist()
    return sorted([str(t).strip() for t in tickers])


# ==============================================================================
# YFINANCE FETCHER (Free)
# ==============================================================================
def fetch_via_yfinance(tickers: list[str]) -> pd.DataFrame:
    """Downloads OHLCV data via Yahoo Finance in batches to avoid IP rate-limiting."""
    
    # Convert dots to hyphens (e.g., BRK.B -> BRK-B) to match Yahoo Finance format
    yf_map = {t.replace(".", "-"): t for t in tickers}
    yf_tickers = list(yf_map.keys())
    
    batch_size = 50
    all_dfs = []
    failed_tickers = []

    print(f"Starting download via yfinance for {len(yf_tickers)} tickers...")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print("-" * 60)
    
    for i in tqdm(range(0, len(yf_tickers), batch_size)):
        batch = yf_tickers[i : i + batch_size]
        try:
            data = yf.download(
                batch,
                start=START_DATE,
                end=END_DATE,
                group_by="ticker",
                auto_adjust=False,  # Keeps Close and Adj Close separate
                threads=True,
                progress=False,
            )
            
            for yf_t in batch:
                orig_t = yf_map[yf_t]
                try:
                    df_t = data[yf_t].dropna(how="all").copy()
                    if df_t.empty:
                        failed_tickers.append(orig_t)
                        continue
                    
                    df_t = df_t.reset_index()
                    df_t["ticker"] = orig_t
                    df_t.columns = [c.lower().replace(" ", "_") for c in df_t.columns]
                    all_dfs.append(df_t)
                except KeyError:
                    failed_tickers.append(orig_t)
                    
        except Exception as e:
            print(f"\nError in batch {i}: {e}")
            
        time.sleep(1.5)  # Polite pause to prevent Yahoo rate-limiting

    print(f"\nDone! Succeeded: {len(all_dfs)} | Failed/Delisted: {len(failed_tickers)}")
    if failed_tickers:
        pd.Series(failed_tickers).to_csv("failed_tickers_yfinance.csv", index=False, header=["ticker"])
        print("List of missing/delisted tickers saved to 'failed_tickers_yfinance.csv'.")

    return pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()


# ==============================================================================
# EXECUTION & PARQUET EXPORT
# ==============================================================================
if __name__ == "__main__":
    # Check if yfinance is installed
    try:
        import yfinance
        print("✓ yfinance is installed")
    except ImportError:
        print("✗ yfinance not found. Installing...")
        os.system("pip install yfinance tqdm")
        import yfinance
    
    tickers_list = get_unique_tickers(QUANT500_CSV)
    print(f"Total unique tickers found in Quant500: {len(tickers_list)}")
    print(f"First 10 tickers: {tickers_list[:10]}")

    df_final = fetch_via_yfinance(tickers_list)
    
    if not df_final.empty:
        # Standardize data types to save memory and speed up TDA loading
        df_final["date"] = pd.to_datetime(df_final["date"]).dt.tz_localize(None)
        df_final["ticker"] = df_final["ticker"].astype("category")
        
        cols_order = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
        df_final = df_final[cols_order].sort_values(["ticker", "date"]).reset_index(drop=True)

        # Save compressed Parquet file
        df_final.to_parquet(OUTPUT_PARQUET, engine="pyarrow", compression="snappy", index=False)
        size_mb = os.path.getsize(OUTPUT_PARQUET) / (1024 * 1024)
        print(f"\nFile saved successfully: '{OUTPUT_PARQUET}'")
        print(f"Size: {size_mb:.2f} MB | Rows: {len(df_final):,}")
        
        # Show sample of the data
        print("\nSample data (first 5 rows):")
        print(df_final.head())
        
    else:
        print("No data downloaded. Check failed_tickers_yfinance.csv for details.")
