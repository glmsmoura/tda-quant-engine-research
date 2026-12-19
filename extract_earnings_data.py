#!/usr/bin/env python3
"""
Extract earnings announcement data from sp500_earnings_announcements.csv.

This file contains extensive comments explaining the data caveats, but the actual
data starts at line 165 with the header row and subsequent data rows.

The script:
1. Reads the CSV file
2. Skips comment lines (starting with #)
3. Handles quoted fields properly
4. Saves cleaned data to a new CSV
"""

import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config" / "paths.yaml"


def load_paths() -> dict:
    """Load the central path configuration."""
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def extract_earnings_data(input_file, output_file):
    """
    Extract earnings announcement data from the CSV file.
    
    Args:
        input_file: Path to sp500_earnings_announcements.csv
        output_file: Path for cleaned output CSV
    
    Returns:
        Dictionary with statistics about the extraction
    """
    
    # Read all lines and separate comments from data
    with open(input_file, encoding='utf-8') as f:
        all_lines = f.readlines()
    
    # Find where actual data starts (first non-comment line)
    header_line = None
    data_start_idx = -1
    
    for i, line in enumerate(all_lines):
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            header_line = line.rstrip('\n')
            data_start_idx = i
            break
    
    if header_line is None:
        print("ERROR: Could not find header row (non-comment line)")
        return None
    
    print(f"Found header at line {data_start_idx + 1}")
    print(f"Header content: {header_line[:80]}...")
    
    # Parse the CSV data starting from the header
    rows = []
    reader = csv.reader(all_lines)
    
    for row in reader:
        # Skip comment lines (they won't parse as CSV anyway)
        if not row or all(cell.strip() == '' for cell in row):
            continue
            
        # Check if this looks like a data row (has numeric cik)
        if len(row) >= 16:  # Expected number of columns
            try:
                cik = row[0].strip()
                # Valid CIKs are numeric or start with "000"
                if cik and (cik.isdigit() or cik.startswith('000')):
                    rows.append(row)
            except (IndexError, ValueError):
                continue
    
    print(f"\nExtracted {len(rows)} data rows")
    
    # Write to output file
    fieldnames = ['cik', 'ticker', 'company', 'announcement_date', 'session', 
                  'time_et', 'filing_date', 'accepted_raw', 'time_convention',
                  'date_source', 'date_uncertain', 'form', 'items', 'rule', 
                  'accession_number', 'sec_url']
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for row in rows:
            if len(row) >= 16:
                writer.writerow({
                    'cik': row[0],
                    'ticker': row[1].strip(),
                    'company': row[2].strip().replace('"', ''),
                    'announcement_date': row[3],
                    'session': row[4],
                    'time_et': row[5],
                    'filing_date': row[6],
                    'accepted_raw': row[7],
                    'time_convention': row[8],
                    'date_source': row[9],
                    'date_uncertain': row[10],
                    'form': row[11],
                    'items': row[12],
                    'rule': row[13],
                    'accession_number': row[14],
                    'sec_url': row[15]
                })
    
    print(f"Saved cleaned data to: {output_file}")
    
    # Print some statistics
    unique_companies = set(row[2].strip().replace('"', '') for row in rows)
    print("\nStatistics:")
    print(f"  Total rows extracted: {len(rows)}")
    print(f"  Unique companies: {len(unique_companies)}")
    
    # Show date range
    dates = [row[3] for row in rows if row[3]]
    if dates:
        from datetime import datetime
        date_objects = [datetime.strptime(d, '%Y-%m-%d') for d in dates if d]
        if date_objects:
            start_date = min(date_objects).strftime("%Y-%m-%d")
            end_date = max(date_objects).strftime("%Y-%m-%d")
            print(f"  Date range: {start_date} to {end_date}")
    
    return {
        'total_rows': len(rows),
        'unique_companies': len(unique_companies),
        'output_file': output_file
    }


if __name__ == '__main__':
    paths = load_paths()
    input_path = ROOT / paths["files"]["earnings_raw"]
    output_path = ROOT / paths["files"]["earnings_clean"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Extracting earnings announcement data")
    print("=" * 60)
    
    result = extract_earnings_data(input_path, output_path)
    
    if result:
        print("\n" + "=" * 60)
        print("Extraction complete!")
        print(f"Output saved to: {result['output_file']}")
        print("=" * 60)
