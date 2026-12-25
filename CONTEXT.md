# Project Context: TDA Quant Engine

## High-Level Goal

Test whether topological features of financial time series add incremental
early-warning signal for S&P 500 drawdowns beyond a strong baseline suite of
volatility, VIX, correlation and critical-slowing-down indicators. The thesis
is deliberately falsifiable and may be rejected.

## Current Status

Status snapshot 2026-12-25 (code baseline commit `a8f5f4d`, plus follow-up
P1.1, P1.3, P1.4, P1.5, P1.6 and P1.7 completion; protocol version `1.0.1`);
full evidence in [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md).

- **Phase 0 (complete):** data acquisition, cleaning, earnings alignment,
  forward-drawdown labels, walk-forward splits with purge/embargo, baseline
  volatility features, reports and tests.
- **Phase 1 (active):** P1.0 (governance, dependencies, config), P1.1
  (manifolds, dynamical systems, market-like generators and surrogates), P1.2
  (persistence backend and diagram contract), P1.3 (vectorizations and
  diagram distances), P1.4 (Takens embeddings, AMI/FNN diagnostics and
  causal windows), P1.5 (causal topological feature contract and frozen
  schema `reports/phase1_feature_schema.json`), P1.6 (causal baseline/CSD
  feature contract in `features/baseline.py`, with GARCH(1,1) explicitly
  deferred as a secondary baseline at the gate) and P1.7 (evaluation metrics,
  moving-block bootstrap, purged walk-forward controls, N0/N1/P1/P2
  calibration lab and extended benchmark, with `reports/phase1_lab.json` and
  `reports/phase1_benchmark.json`) are complete; P1.8 is pending. Gates G1
  and G3 pass locally with the first hosted GitHub Actions run pending remote
  push; G2 and G4–G8 remain open pending the final review. The H2 benchmark
  decision is `secondary_only`. No market TDA result has been computed or
  interpreted.
- **Phase 2/3 (later):** market feature generation, purged walk-forward
  evaluation, negative controls, episode lead/lag diagnostics and final report.

Project references:

- [README.md](README.md) — overview, quickstart, CLI reference and doc index.
- [TODO.md](TODO.md) — phase roadmap, active work packages and exit gates.
- [AGENTS.md](AGENTS.md) — role definitions and interaction protocol.
- [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md) — pre-registered hypothesis,
  metrics, baselines, splits, episodes and decision rules.
- [docs/PHASE1_PLAN.md](docs/PHASE1_PLAN.md) — active engineering and
  validation plan.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — module map, data flow,
  contracts, configuration and CLI reference.
- [docs/TESTING.md](docs/TESTING.md) — test commands, markers, CI workflow and
  per-file test map.
- [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) — status snapshot, quality
  evidence, Phase 0 numbers, H2 decision and R01–R36 audit register.
- [docs/INSPIRATIONS.md](docs/INSPIRATIONS.md) — related-work survey and design
  lessons.
- [docs/DATA.md](docs/DATA.md) — data layout and provenance.
- [reports/phase0_summary.md](reports/phase0_summary.md) — Phase 0 results
  summary.

## Theoretical Foundation

1. **Time-delay embedding:** Takens' theorem maps a one-dimensional return
   series into a point cloud in `R^d` using delay `tau`.
2. **Persistent homology:** Vietoris-Rips filtrations track birth and death of
   connected components (H0) and loops (H1); H2 is `secondary_only` per the
   recorded benchmark and stays outside the primary feature block.
3. **Feature extraction:** persistence landscapes, persistent entropy, Betti
   curves, diagram geometry and homological derivatives between consecutive
   windows.
4. **Validation:** the primary test compares baseline versus baseline plus a
   frozen two-feature H1 block on purged/embargoed walk-forward folds, using
   out-of-sample PR-AUC, lift, calibration and episode lead/lag.

## Technical Stack

- **Language:** Python 3.15+
- **TDA backend:** `ripser` is the active persistence backend; `persim`
  provides bottleneck distance in the P1.3 distance utilities; `giotto-tda`
  is not a project dependency.
- **Data handling:** `pandas`, `numpy`, `pyarrow`
- **Modeling/evaluation:** `scikit-learn` is pinned and implements the P1.7
  evaluation utilities in `tda_engine/evaluation/` (metrics, moving-block
  bootstrap, purged walk-forward controls, shuffled-k-fold and label/surrogate
  negative controls, and the N0/N1/P1/P2 calibration lab); baseline/CSD
  features are implemented in P1.6 without an `arch` dependency (GARCH
  deferred).
- **Testing:** `pytest`, `hypothesis`, `ruff`
- **Visualization:** `matplotlib` for diagnostics only

## Key Constraints

- **Test-first always:** write/update the invariant tests before implementation,
  run them to see the expected failure, then implement and run the full suite
  plus lint. Never leave the suite red or weaken an existing test.
- **Causality:** a feature at timestamp `t` may use only observations dated
  `<= t`; normalization is trailing and model tuning is training-fold-only.
- **Leakage control:** purge plus embargo around each test fold, truncation
  and future-poisoning tests, and shuffled-split negative controls.
- **Computational complexity:** Vietoris-Rips cost grows quickly with cloud
  size and homology dimension; benchmark before enabling H2 or expensive
  vectorizations.
- **Data integrity:** `data/raw/` is immutable; large data stays outside Git;
  Phase 0 anomaly flags and exclusions are preserved.
- **Scientific honesty:** report negative or mixed results; do not promote
  exploratory sensitivity hits to primary claims.
