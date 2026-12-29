# Project Context: TDA Quant Engine

## High-Level Goal

Test whether topological features of financial time series add incremental
early-warning signal for S&P 500 drawdowns beyond a strong baseline suite of
volatility, VIX, correlation and critical-slowing-down indicators. The thesis
is deliberately falsifiable and may be rejected.

## Current Status

Status snapshot 2026-12-29 (Phase 1 baseline commit `9f5cd76` with P1.8
sign-offs; Phase 2 feature freeze commits `03cd86d`..`72be1b6`, final `revisor`
verdict APROVADO; Phase 3 evaluation executed 2026-12-28, H1 REJECTED;
canonical provenance reproduction approved by the independent audit of
Recorte 1 at `ef1f594`; Phase 3 G5 NOT_ESTABLISHED; project closed as a
negative result; protocol version `1.0.1`); full evidence in
[docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md).

- **Phase 0 (complete):** data acquisition, cleaning, earnings alignment,
  forward-drawdown labels, walk-forward splits with purge/embargo, baseline
  volatility features, reports and tests.
- **Phase 1 (complete locally):** P1.0–P1.7 and the P1.8 consolidated report
  `reports/phase1_synthetic.md` plus `docs/PHASE1_RESULTS.md` are complete.
  Gates G1–G8 pass locally; all three role sign-offs (TDA Architect, Quant
  Developer, Financial Validator) were recorded 2026-12-26. Hosted GitHub
  Actions CI remains pending the initial remote push. The H2 benchmark
  decision is `secondary_only`.
- **Phase 2 (feature freeze complete locally):** P2.0–P2.3 generated and
  froze the market baseline + four primary TDA columns (per-fold training-only
  AMI/FNN `(d, tau)` locked for test; 38 folds; 6,030 rows), causal exploratory
  earnings extensions (`tier="exploratory"`, `primary_test_allowed=false`),
  the snapshot/episode artifacts, the mask/warm-up audit and
  `reports/phase2_features.md` with `reports/phase2_feature_manifest.json`.
  Processed tables live under `data/processed/phase2/` outside Git. No market
  TDA predictive result existed at the Phase 2 freeze; Phase 2 itself contained
  no predictive evaluation. The subsequent Phase 3 run reused the frozen inputs
  without regenerating the feature tables.
- **Phase 3 (evaluation executed 2026-12-28; closed as a negative result):**
  H1 is **REJECTED** with `Delta_PR_AUC=-0.011618485928132971` and 95% CI
  `[-0.028621449025596712, -0.00023579240825819702]`. The canonical
  reproduction in a clean worktree at `bc3894f` was approved by the
  independent audit of Recorte 1 (`ef1f594`): 7/9 artifacts are byte-identical
  to the historical outputs, with differences only in G5 adjudication fields,
  timing and report metadata; metrics and the H1 decision are identical.
  Phase 3 G5 is `NOT_ESTABLISHED` (`g5=false`) and cannot be passed
  retroactively; a prospective confirmatory G5 run was evaluated and not
  pursued, so Phase 3 is not approved.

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
- [reports/phase1_synthetic.md](reports/phase1_synthetic.md) — consolidated
  Phase 1 synthetic validation report.
- [docs/PHASE1_RESULTS.md](docs/PHASE1_RESULTS.md) — short Phase 1 results
  page and gate status.
- [reports/phase2_features.md](reports/phase2_features.md) — Phase 2 market
  feature freeze report, fold-locked embedding table, mask/warm-up audit,
  exploratory earnings scope and artifact checksums.
- [reports/phase3_report.md](reports/phase3_report.md) — historical Phase 3
  evaluation report, results and explicit H1 decision.
- [reports/phase3_run_manifest.json](reports/phase3_run_manifest.json) —
  historical Phase 3 frozen-input/output hashes, environment and run metadata.
- [reports/phase3_canonical_run/phase3_run_manifest.json](reports/phase3_canonical_run/phase3_run_manifest.json)
  and [phase3_report.md](reports/phase3_canonical_run/phase3_report.md) —
  canonical clean-worktree reproduction evidence approved by the independent
  audit of Recorte 1.
- [LICENSE](LICENSE) — MIT License for the code; third-party data are not
  redistributed.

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
