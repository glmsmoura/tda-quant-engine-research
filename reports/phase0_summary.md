# Phase 0 Data Summary

- Price rows (clean): 3,119,743
- Earnings rows (clean): 64,754
- Excluded tickers: 31
- Index: ^GSPC (2003-01-02 -> 2026-12-18)
- Event rate (H=20, delta=7%): 8.75%

## Exclusions by reason

- `insufficient_history`: 31

## Event-rate grid

 horizon_days  threshold  event_rate  n_events  n_valid
           10       0.05    0.078239       471     6020
           10       0.07    0.036213       218     6020
           10       0.10    0.017940       108     6020
           20       0.05    0.155907       937     6010
           20       0.07    0.087521       526     6010
           20       0.10    0.038602       232     6010

See `data_quality.json` for the full validation report.
