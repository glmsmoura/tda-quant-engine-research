# Phase 0 Data Summary

- Price rows (clean): 3,119,743
- Earnings rows (clean): 64,754
- Excluded tickers: 31
- Index: ^GSPC (2003-01-02 -> 2026-12-18)
- Event rate (H=20, delta=7%): 8.65%

## Exclusions by reason

- `insufficient_history`: 31

## Event-rate grid

 horizon_days  threshold  event_rate  n_events  n_valid
           10       0.05    0.077796       466     5990
           10       0.07    0.036060       216     5990
           10       0.10    0.018030       108     5990
           20       0.05    0.154854       922     5954
           20       0.07    0.086496       515     5954
           20       0.10    0.038629       230     5954

See `data_quality.json` for the full validation report.
