# Project Status Snapshot

Snapshot date: 2026-12-29
Code baseline: commit `9f5cd76` (`docs: document warmed benchmark memory methodology`),
plus P1.8 report and documentation updates and Phase 2 feature freeze commits
`03cd86d`..`72be1b6`; Phase 3 historical evaluation artifacts generated at
commit `6075c6786482c1d9abafa89b4391c6cb2dda69e7`, canonical reproduction at
commit `bc3894f5809700e55c6a7ff12cb8bac06761ea4a`, independent audit approval
`ef1f5940fc1f167282f97c5eccfcba0ac6a6a965`
Protocol version: `1.0.1`
Phases: Phase 0 complete; Phase 1 complete locally (P1.0–P1.8 complete,
three-role sign-offs recorded 2026-12-26, G1–G8 pass locally; hosted CI
pending initial remote push); Phase 2 feature freeze complete locally
(P2.0–P2.3; no evaluation was run during the Phase 2 freeze); Phase 3
walk-forward evaluation executed 2026-12-28, H1 REJECTED; canonical provenance
reproduction approved by the independent audit of Recorte 1; Phase 3 G5
`NOT_ESTABLISHED` (`g5=false`); project closed as a negative result on
2026-12-29; the phase is not approved.
Related documents: [README.md](../README.md), [CONTEXT.md](../CONTEXT.md),
[TODO.md](../TODO.md), [ARCHITECTURE.md](ARCHITECTURE.md),
[TESTING.md](TESTING.md), [DATA.md](DATA.md),
[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md), [PHASE1_PLAN.md](PHASE1_PLAN.md),
[Phase 3 report](../reports/phase3_report.md),
[Phase 3 run manifest](../reports/phase3_run_manifest.json),
[canonical run manifest](../reports/phase3_canonical_run/phase3_run_manifest.json),
[canonical run report](../reports/phase3_canonical_run/phase3_report.md),
[LICENSE](../LICENSE).

This document is the factual snapshot of the Phase 0–2 baseline and the Phase 3
evaluation evidence listed below. Phase 2 market and exploratory earnings
features were generated and frozen from the Phase 2 snapshot; the separate
Phase 3 evaluation ran on 2026-12-28 and rejected H1. The canonical provenance
reproduction was approved by the independent audit of Recorte 1 at `ef1f594`;
Phase 3 G5 remains `NOT_ESTABLISHED` (`g5=false`), and the evaluation result
does not constitute phase approval. A prospective confirmatory G5 run was
evaluated and not pursued; the project was closed as a negative result on
2026-12-29. Phase 1 gates G1–G8 are recorded locally; hosted CI confirmation
remains pending the initial remote push.
Documentation and hygiene tests added after this code baseline (starting in
commit `ff8d8eb`, with documentation-contract checks extended alongside later
updates) and subsequent P1.1/P1.3/P1.4/P1.5/P1.6/P1.7 modules and tests are
not included in the test, formatted-file or mypy source-file counts below. The `ff8d8eb`
docs baseline collected 211 tests, `ruff format --check .` reported 69 files
and `mypy src` covered 27 source files; run `python -m pytest --collect-only -q`
for the current test count.

## 1. Phase progress and exit gates

| Item | Status | Notes |
|---|---|---|
| Phase 0 — data foundation | Complete | Cleaning, earnings alignment, labels, splits, volatility baseline, reports, manifest, leakage tests. |
| P1.0 — governance, dependencies, config | Complete | Python >= 3.15; exact `requirements.txt` pins; typed config with schema validation; ruff/format/mypy/pytest gates; CI workflow and `scripts/check.sh`. |
| P1.1 — synthetic lab | Complete | Deterministic manifolds and dynamical systems; seeded i.i.d. Gaussian/Student-t, GARCH-t, volatility-planted stress (stressed regime combines higher volatility and negative drift, with `crash_drift=0` a pure-volatility stress mode, and no cyclic topology) and topology-planted market generators with Phase 0 forward-drawdown labels, explicit P1 `crash_mask`, per-window cycle phase resets and matched volatility/AR(1); phase-randomized, IAAFT (exact marginal with explicit rank-change and spectral convergence criteria), moving-block bootstrap and GARCH-t surrogates; multi-seed calibration, oracle, degenerate-input and parameter-validation tests. |
| P1.2 — persistence backend | Complete | `PersistenceDiagram` contract, `ripser` wrapper, H0 essential cap, H1 truncation convention, oracle/invariance tests, H2 sphere/torus oracles and benchmark decision. |
| P1.3 — vectorizations and distances | Complete | Exact landscape L1/L2/Linf/top-k norms, persistence entropy, Betti curves/summaries, persistence and birth/death geometry descriptors; Wasserstein-1/2, bottleneck, landscape, Betti and entropy distances with metric/scale oracles; homological derivative wrapper; secondary-tier fixed-grid persistence images; closed-form square/single-tent tests and validation tests. |
| P1.4 — Takens embedding and diagnostics | Complete | Causal univariate/multivariate Takens embeddings with exact end-index/timestamp alignment; deterministic AMI delay selection and FNN dimension selection; lazy causal sliding windows with private slice copies; periodic, white-noise, Lorenz and Rossler diagnostic oracles plus truncation/future-poisoning and selection-isolation tests; Cao E1/E2 deliberately omitted and documented. |
| P1.5 — topological feature contract | Complete | Causal topological extractor with frozen primary `h1_landscape_l2_norm(_z)` / `h1_wasserstein2_prev(_z)` block, secondary battery, diagnostic masks, exploratory persistence-image summaries, strictly H0/H1 homology-dimension contract, trailing robust daily trading-day z normalization with IQR=0 fallback (independent of stride), exact derivative/degenerate/stride-5/10-causality/determinism oracles, and versioned `1.1.0` schema exported to `reports/phase1_feature_schema.json` (including `ANALYSIS_PLAN` derivative aliases). |
| P1.6 — baseline and CSD contract | Complete | `features/baseline.py` implements the frozen seven-column contract (`rv20`, `rv60`, `vix_log`, `corr_mean_60`, `corr_eig1_60`, `csd_ar1_60`, `csd_var_60`) with exact RV/CSD oracles (`ddof=1`, `sqrt(252)`), causal VIX forward fill with configurable limit and no backfill, trailing 60-session pairwise-complete correlations with eligibility/minimum-overlap/constant-ticker rules, deterministic `eigvalsh` leading eigenvalue, aligned bool row mask, input/config validation, non-mutation/determinism, truncation/future-poisoning causality for all seven features, and realistic 583×120 runtime budget test; GARCH(1,1) explicitly deferred as a secondary baseline (gate decision, no new dependency or GARCH column). |
| P1.7 — calibration, controls, benchmark | Complete | `evaluation/metrics.py` implements average precision (group-tie exact), ROC-AUC, Brier, log loss, unpenalized logit calibration with NaN fallback, lift, recall at FPR and threshold confusion metrics with explicit empty/single-class NaN handling; `evaluation/bootstrap.py` implements non-circular moving-block bootstrap CIs and paired metric differences (block 60, seed 20261219, non-finite replicate exclusion/counting); `evaluation/controls.py` implements deterministic scaled logistic/tree models, purged walk-forward evaluation, shared-fold feature-set comparison with fold sign counts, isolated shuffled-k-fold leakage control, event-block lead times and block label permutation; `evaluation/lab.py` and `scripts/run_phase1_lab.py` implement deterministic N0/N1/P1/P2 features/calibration with `reports/phase1_lab.json` (100/100/50/50 seeds, 5000 bootstrap replicates, shuffled-k-fold, label permutation and phase-randomized/IAAFT/moving-block surrogates); `scripts/benchmark_topology.py` extends `reports/phase1_benchmark.json` with W=100 d3/d5 H0/H1 median/p95/memory, stride 1/5/10 6000-window extrapolations, 900 s budget, feature-battery/persistence-image timings, deferred GARCH status and machine/package metadata. P1.7 audit follow-up restored the frozen helper defaults (`lead_times` requires `threshold` and defaults `max_lead=252`; block permutation defaults `block_length=20, seed=0`), records the named short-series synthetic lab splitter exception in `config["splitter"]` while leaving the frozen 5y/6m/20/252 market default unchanged, adds baseline/augmented calibration and confusion diagnostics plus aligned `per_seed` scenario/control records to `reports/phase1_lab.json`, and separates direct H0/H0+H1 timings from explicitly derived incremental H1 plus warmed isolated-subprocess `VmHWM`/RSS probes (`measurement_method="isolated_subprocess_vmhwm"`, `warmup_performed=true`, one-time `warmup_delta_mb` separated from recurring `native_peak_delta_mb` above the post-warmup child baseline, `cold_total_delta_mb`, absolute `native_peak_rss_mb`) and Python `tracemalloc` memory, schema-compatible informational `ru_maxrss` (`ru_maxrss_isolated=false`, excluded from formulas), and per-section wall times in `reports/phase1_benchmark.json`. |
| P1.8 — reports and review | Complete | `reports/phase1_synthetic.md` and `docs/PHASE1_RESULTS.md` written; all three role sign-offs recorded 2026-12-26; local checks green; hosted CI pending initial remote push. |
| G1 — repository/dependency hygiene | Passed locally | Python >= 3.15, pinned requirements, mypy/ruff/pytest green, manifest check OK. First GitHub Actions run pending initial remote push. |
| G3 — embedding diagnostics | Passed locally | AMI/FNN/Takens/window oracles, alignment and selection-isolation tests green; Cao E1/E2 omitted as optional. |
| G2, G4–G7 — topology, contract, baselines, calibration, runtime | Passed locally | Oracle matrix, frozen causal feature contract/schema, baseline/CSD contract, N0/N1/P1/P2 calibration and negative controls, and benchmark budget evidence pass locally. |
| G8 — review and report | Passed locally | Three-role sign-offs recorded 2026-12-26; report, limitations and reproduction evidence verified locally. |
| P2.0 — freeze snapshot and episodes | Complete locally | `reports/phase2_snapshot.json` (manifest/config/schema/input/episode hashes, shapes, environment, commit `8b956b9`) and `reports/phase2_episodes.csv` (12 episodes: eight confirmed provisional events plus four additional `>=10%` episodes through 2026-12-18) committed in `03cd86d` before any market TDA. |
| P2.1 — market feature pipeline | Complete locally | `src/tda_engine/features/market.py`: causal seven-column baseline plus four primary TDA columns at stride 1/window 100 with trailing 252-session robust z (`normalization_min_periods=60`) computed per locked `(d, tau)` regime; per-fold AMI/FNN `(d, tau)` selected on training rows only and locked for test; 38 folds; no dimension/delay fallbacks; explicit `is_locked_test_row` flag (4,772 locked rows; 1,258 pre-first-test rows use fold-0 parameters for completeness only); masks `B` (5,970) vs `B + T_primary` (5,870) compatible. |
| P2.2 — exploratory earnings and controls | Complete locally | `src/tda_engine/features/earnings.py`: causal trailing 1/5/20-session counts, 20-session density over 583 eligible tickers, today/post/pre-effective indicators and three pre-specified density-by-baseline interactions; `effective_date` roll-forward; known-by-close rule (post-close records dated `t` never affect row `t`; `earnings_pre_effective_1d` is identically 0 on this snapshot); `tier="exploratory"`, `primary_test_allowed=false`; truncation/future-poisoning/alignment tested. |
| P2.3 — audit, manifest and report | Complete locally | `src/tda_engine/io/phase2.py`, `scripts/build_phase2_features.py`, `reports/phase2_features.md`, `reports/phase2_audit.json`, `reports/phase2_fold_parameters.csv`, `reports/phase2_feature_manifest.json`; processed tables under `data/processed/phase2/` outside Git; 6,030 rows × 19 columns (market) and 6,030 × 13 (earnings); deterministic feature/fold/audit checksums across full rebuilds; the Phase 2 manifest records `predictive_evaluation_performed=false` at freeze, before the separate Phase 3 evaluation. |
| Phase 3 — walk-forward evaluation | Executed 2026-12-28; H1 `REJECTED`; closed as a negative result | See §4.2. Canonical provenance reproduction approved by the independent audit of Recorte 1 (`ef1f594`). Phase 3 G5 is `NOT_ESTABLISHED` (`g5=false`); no prospective confirmatory G5 run. Phase 3 is not approved. |

At 2026-12-26, Phase 1 is complete locally and G1–G8 pass locally; hosted
GitHub Actions CI remains pending the initial remote push. At 2026-12-27,
Phase 2 feature freeze is complete locally (P2.0–P2.3); the market predictive
evaluation was subsequently run as Phase 3 on 2026-12-28. After the initial
provider free-usage limit, the `arquiteto` TDA review and independent
`revisor` audit ran on 2026-12-28; all findings (earnings pre-effective
timing, `is_locked_test_row`, manifest metadata, date validation,
integration-test coverage, and episode-peak change control `ANALYSIS_PLAN`
1.0.2) were resolved, and the final `revisor` verdict at `72be1b6` is
**APROVADO**.

## 2. Quality gate evidence at the baseline

Verified locally at commit `a8f5f4d`:

| Gate | Result |
|---|---|
| `python -m pytest -q` | 205 passed (2 integration tests included; 1 benign pytest deprecation warning from a third-party plugin) |
| `python -m pytest -q -m "not integration"` | 203 passed, 2 deselected |
| `ruff check .` | All checks passed |
| `ruff format --check .` | 65 files already formatted |
| `mypy src` | Success: no issues found in 27 source files |
| `python -m pip check` | No broken requirements |
| Installed pins vs `requirements.txt` | Exact match (Python 3.15.3; numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, pyarrow 27.0.0, PyYAML 6.0.5, yfinance 1.9.0, tqdm 4.70.2, ripser 0.7.1, persim 0.4.3, matplotlib 3.11.2, pytest 9.2.0, hypothesis 6.177.3, ruff 0.17.8, mypy 2.5.0, packaging 26.4) |
| `python scripts/make_data_manifest.py --check` | Manifest check OK (exit 0) |
| `bash scripts/check.sh` | Green end to end |

P1.8 local verification (2026-12-26, code baseline `9f5cd76` plus P1.8
report/documentation/test updates): `bash scripts/check.sh` exits 0; `pip check`
OK, ruff check OK, 115 files formatted, mypy 45 source files OK, unit selection
`479 passed, 2 deselected`, full `pytest -q` `481 passed`. Hosted GitHub
Actions CI remains pending the initial remote push; these are local counts
only.

Verification after this correction: `bash scripts/check.sh` passes, including
`pip check`, Ruff lint/format (136 files), mypy (52 source files), 535 tests
with 7 deselected in the unit selection, and all 542 tests in the full suite.
The optional G5 mapping is narrowed before copying, and regression tests cover
G5 classification/report/manifest consistency. No canonical evaluation was
rerun; standalone verification commands are recorded with the change.

## 3. Phase 0 data snapshot

From `reports/data_quality.json`, `reports/phase0_summary.md` and
`data/manifest.json`:

| Metric | Value |
|---|---|
| Clean price rows (`prices_clean.parquet`) | 3,119,743 |
| Clean earnings rows (`earnings_clean.parquet`) | 64,754 |
| Excluded tickers | 31 (all `insufficient_history`) |
| Raw/processed reconciliation | 65,730 raw earnings rows → 64,754 clean parquet rows (976 duplicate filings collapsed); 3,123,362 raw price rows → 3,119,743 clean rows; 194 download-failed tickers (metadata) vs 31 cleaning exclusions — see [DATA.md](DATA.md) |
| Index | ^GSPC, 6,030 observations, 2003-01-02 to 2026-12-18 |
| Primary label (H=20, delta=7%) | Event rate 8.75% (8.752%), 526 events among 6,010 valid rows |
| Return outlier flags kept | 264 (threshold 0.5) |
| Adjustment-ratio discontinuity flags kept | 7 (threshold 0.5) |
| Missing-price rows dropped | 0 |
| Duplicate rows removed / conflicts | 0 / 0 |
| Price validation | ok=true, 0 errors, 3 warnings (OHLC inconsistency 18, return outliers 270, adjustment discontinuities 7 on raw rows) and 2 infos (short history 31, dataset summary 3,123,362 rows) |
| Earnings validation | ok=true, 0 errors, 2 warnings (unknown session 2, filing before announcement 2) and 4 infos (duplicate ticker date 976, duplicate CIK date 976, uncertain dates 3,605, summary 65,730 rows) |

Raw validation runs before ticker exclusions: the 270 `return_outlier` flags
include 6 rows from tickers later excluded by `insufficient_history`, so the
cleaned panel retains 264 flagged `return_outlier` rows. The earnings
validation reports 4 infos and 2 warnings on the 65,730 cleaned-CSV rows.

Event-rate sensitivity grid (`reports/event_rates.csv`):

| Horizon | Threshold | Event rate | Events | Valid |
|---|---|---|---|---|
| 10 | 0.05 | 7.82% | 471 | 6,020 |
| 10 | 0.07 | 3.62% | 218 | 6,020 |
| 10 | 0.10 | 1.79% | 108 | 6,020 |
| 20 | 0.05 | 15.59% | 937 | 6,010 |
| 20 | 0.07 | 8.75% | 526 | 6,010 |
| 20 | 0.10 | 3.86% | 232 | 6,010 |

Report provenance (`reports/data_quality.json`): `manifest_path` =
`data/manifest.json` (relative), `manifest_sha256` =
`8a5e7a9570755a94c3cca38dd986c21067a881f36b996a53ff0342758ca54e4f`, base
`git_commit` = `e6ada1289a9430759685b4633d66fc76be1edc92`, `command` =
`build_dataset.py`, `generated_at` = `2026-12-21T20:50:13+00:00`.
`git_commit` and `generated_at` are informational snapshots; see
[DATA.md](DATA.md) for the regeneration policy.

## 4. Phase 1 benchmark and H2 decision

From `reports/phase1_benchmark.json` (produced by
`scripts/benchmark_topology.py`):

- `h2_decision`: `secondary_only`
- `h2_oracles_passed`: `true` (sphere n=64 and torus 12×12 H2 oracles pass)
- `budget_seconds_per_case`: 5.0
- Timings (seconds): `sphere_n64_maxdim1` 0.004330,
  `sphere_n64_maxdim2` 0.012976, `torus_12x12_maxdim1` 0.010127,
  `torus_12x12_maxdim2` 0.159703
- Recorded environment: Python 3.15.3, ripser 0.7.1, persim 0.4.3

H2 is therefore supported by the backend and oracles but stays out of the
primary feature block (secondary/exploratory only).

The P1.7 benchmark extension in the same artifact adds synthetic per-window
timings for W=100 at `d=3` and `d=5`, `tau=1`, H0/H1 (`n_windows=100`,
median/p95/memory), 6,000-daily-window stride extrapolations, the 900-second
primary extraction budget check, feature-battery and persistence-image
timings, `garch_status: "deferred"` (no GARCH fit timing), machine details and
pinned package versions. Direct H0 (`maxdim=0`) and direct H0+H1 (`maxdim=1`)
times are recorded separately (`timings.direct_maxdim_0`,
`timings.direct_maxdim_1`); incremental H1 is derived from the paired
subtraction and explicitly marked `derived=true` with a derived timing basis,
while legacy `homology["1"]` median/p95 retain the derived incremental values
and expose the direct H0+H1 summary under `direct_maxdim_1`. Each representative
memory measurement (`d3`/`d5` × `maxdim=0`/`maxdim=1`) runs in an isolated
fresh Python subprocess (`measurement_method: "isolated_subprocess_vmhwm"`,
`warmup_performed: true`): the child imports libraries and generates synthetic
points, reads `initial_vmhwm_before_mb`/`initial_rss_before_mb`, executes one
warmup persistence call with the same points and `maxdim`, stabilizes the
Python heap, then reads the post-warmup baseline `warmup_vmhwm_after_mb`
(equal to `vmhwm_before_mb`) and `warmup_rss_after_mb` (equal to
`baseline_rss_mb`/`rss_before_mb`). `tracemalloc` starts only after warmup and
the measured call then reports `vmhwm_after_mb`, `after_rss_mb`/`rss_after_mb`,
`python_tracemalloc_peak_mb` for that call only, and schema-compatible
informational `ru_maxrss` fields. `warmup_delta_mb = max(0,
warmup_vmhwm_after_mb - initial_vmhwm_before_mb)` is the one-time
backend/allocator initialization cost of the first call;
`native_peak_delta_mb = max(0, vmhwm_after_mb - vmhwm_before_mb)` is the
recurring additional native peak per call in an already warmed child;
`cold_total_delta_mb = max(0, vmhwm_after_mb - initial_vmhwm_before_mb)` is
warmup plus measured call; and `native_peak_rss_mb` is the child's absolute
post-call peak footprint. The warmed delta avoids parent high-water
contamination and one-time initialization and matches sequential windows in
one process. This resident-RSS delta is not total native allocated bytes
(allocator page reuse can legitimately yield zero). Legacy `memory_mb` (and
per-call `legacy_memory_mb`) is explicitly
`max(python_tracemalloc_peak_mb, native_peak_delta_mb, 1e-6)`, with
authoritative per-call values in the `memory` block. `ru_maxrss_before_mb`/
`ru_maxrss_after_mb` are retained for schema compatibility only, marked
`ru_maxrss_isolated: false` with a `ru_maxrss_note`, and excluded from every
formula because on Linux `ru_maxrss` can inherit the parent high-water mark
through fork/exec. The 100 timing samples per dimension stay in the parent
process; child warmup/probe work never enters them. `section_wall_seconds`
records wall time for H2 cases, H2 oracles, window benchmarks (including the
four isolated probes), feature battery, persistence image and total.
The committed `reports/phase1_lab.json` records the N0/N1/P1/P2 calibration
scenarios, thresholds, seed counts, failures, baseline/augmented pooled OOS
calibration and confusion diagnostics and aligned `per_seed` records, plus
shuffled-k-fold/label-permutation/surrogate negative controls with per-seed
label-permutation and surrogate entries; P1.8 turns these results into the
consolidated narrative report and role sign-off. The synthetic lab splitter
exception (`train_years=1, test_months=3, embargo_days=5, horizon_days=20,
min_train_days=100, expanding=true`, `purge_days=25`) is reported explicitly
under `config["splitter"]` with a short-series note because N=720 cannot
support the frozen 5-year training protocol, which remains the default in
`WalkForwardSplit` and `evaluate_walk_forward`. Non-finite calibration/lift
diagnostics serialize as `null`.
The committed full lab run (`all_passed=true`, 325.3 seconds; shell wall
326.6 seconds) reports N0
(100 seeds) mean `Delta_PR_AUC` 0.0004 and false-positive rate 0.05, N1 (100
seeds) mean `Delta_PR_AUC` 0.0008 and false-positive rate 0.01, P1 (50 seeds)
power 0.90 with mean `Delta_PR_AUC` 0.410 and mean lead time 32.69 trading
days, and P2 (50 seeds) mean baseline PR-AUC 0.149 over event rate 0.113 with
mean `Delta_PR_AUC` -0.003 and attribution sanity true. Negative controls pass:
shuffled k-fold leaky ROC-AUC 1.000 versus purged 0.504, block label
permutation mean PR-AUC 0.127 / ROC-AUC 0.466, and phase-randomized/IAAFT/
moving-block surrogates all remove incremental TDA power. The added pooled OOS
calibration diagnostics preserve those decisions: in P1 the augmented model
has lower mean Brier/log-loss (0.093/0.341 versus baseline 0.179/0.618),
positive calibration slope (0.666 versus 0.235), lift top decile 4.84 versus
0.89 and recall at FPR 10% 0.681 versus 0.099, while N0/N1 slopes remain near
zero/negative and all `per_seed` scenario/control records are retained.

## 4.1 Phase 2 feature freeze evidence (2026-12-27; audited re-freeze 2026-12-28)

Frozen snapshot: `reports/phase2_snapshot.json` SHA-256
`26260bcda682b32e59703bd2cb8a9f1ee5409caffeacd6e5386256373908e7c9`
(manifest `8a5e7a95...`, schema `1.1.0` `bbc92e99...`, episodes
`97f5918b...`; snapshot end `2026-12-18`, 6,030 `^GSPC` sessions,
2003-01-02..2026-12-18).

| Artifact | Rows × cols | SHA-256 |
|---|---|---|
| `data/processed/phase2/market_features.parquet` | 6,030 × 19 | `2efff028b930f04b104768f79e4e287edfebbdc057335a45b1fb994369dfaebf` |
| `data/processed/phase2/earnings_features.parquet` | 6,030 × 13 | `a438e7221a8ca2c486f2e39304ffe6ffd7a400de5ba8ba181695460484e7a3fd` |
| `reports/phase2_fold_parameters.csv` | 38 × 11 | `54b32a316c66793eda90331e43b4d06799799375156ebf47010ed1ea5dfbde80` |
| `reports/phase2_audit.json` | 2,259 lines | `1112f465d1884e5a2d8c428fc48c6eb097213846744b2c43d3b5daa3cdd4ec1c` |

- Fold-locked embedding pairs: `(4, 2)` × 1, `(4, 3)` × 6, `(5, 4)` × 2,
  `(5, 3)` × 29; zero dimension/delay fallbacks. First locked test fold starts
  2008-01-02; 4,772 total locked test rows (38 folds).
- Masks over all 6,030 sessions: `mask_B` 5,970 (99.00%),
  `mask_T_primary` 5,870 (97.35%), `mask_B_T_primary` 5,870 with
  equality `mask_B_T_primary == mask_B & mask_T_primary` verified. Every fold
  has zero missing feature values in its locked test rows; warm-up losses
  (`rv60` 60, `h1_landscape_l2_norm_z` 159, `h1_wasserstein2_prev_z` 160, etc.)
  occur entirely in the 1,258 pre-first-test sessions.
- Earnings masks: `mask_earnings_base` 6,030, `mask_earnings_with_baseline`
  5,970, implication verified; 64,754 input rows, 50,666 eligible-ticker rows,
  50,666 counted effective events, 0 pre-effective contributions under the
  known-by-close rule, 0 rows dropped before/after calendar.
- Determinism: full rebuilds at commits `d7357b0` and `1487a91` produced
  byte-identical parquet/fold/audit SHA-256 values; only manifest
  `generated_at`, `git_commit` and `runtime` (selection 2.64 s, extraction
  47.01 s, earnings 0.22 s, load 1.13 s, build 223.20 s, total 224.33 s) vary.
- Audit re-freeze (2026-12-28, change control): the TDA Architect review found
  `earnings_pre_effective_1d` counted `after_close` announcements dated `t` in
  row `t`, which is not known until after the close and leaks into the first
  session (`t+1`) of the frozen label window. The builder now applies the
  strict known-by-close rule; the market table gained
  `is_locked_test_row` (4,772 true, 1,258 pre-first-test false). Primary
  `B`/`T_primary` features and fold parameters are unchanged
  (`phase2_fold_parameters.csv` hash identical).
- Episode-rule change control (A1 closed, 2026-12-28): `docs/ANALYSIS_PLAN.md`
  change log version 1.0.2 formalizes the §7.1 "running peak" as the highest
  close over the trailing 252-session rolling window (including the current
  session), matching `reports/phase2_episodes.csv` (12 episodes; all eight
  provisional events confirmed; a literal cumulative peak yields 9 episodes
  and does not isolate 2010/2011). Episode/snapshot hashes and feature outputs
  are unchanged; frozen `config/parameters.yaml` and snapshot
  `protocol_version` remain `1.0.1`.
- Scope: explicit `evaluation_scope.predictive_evaluation_performed=false`,
  `phase3_started=false` records the state at the Phase 2 freeze; Phase 3 was
  executed later as documented in §4.2. No Phase 3 result is included in the
  Phase 2 scope metadata.

## 4.2 Phase 3 evaluation result and audit status

The Phase 3 evaluation ran on 2026-12-28 against the frozen Phase 2 inputs.
The historical report and run manifest are `reports/phase3_report.md` and
`reports/phase3_run_manifest.json` (SHA-256 `8afc6c22...` and `4a8a63b8...`);
the manifest records run commit `6075c6786482c1d9abafa89b4391c6cb2dda69e7`,
the protocol version, frozen-input hashes, output hashes, environment and
seeds. The historical report records `manifest_check_ok=true` and
`snapshot_verified=true`.

- Primary result: `Delta_PR_AUC=-0.011618485928132971`; paired moving-block
  bootstrap 95% CI `[-0.028621449025596712, -0.00023579240825819702]`.
- H1 decision: **`REJECTED`** under the unchanged conjunctive §9 primary rule.
  The negative point estimate and non-positive lower confidence bound fail the
  pre-registered primary criteria; this is a valid negative result, not a
  Phase 3 approval.
- Canonical provenance reproduction: the independent audit of Recorte 1
  approved the segregated `--output-dir` reproduction in a clean worktree at
  `bc3894f` (commits `f2c8374..bc3894f`; audit commit `ef1f594`). The
  canonical manifest
  `reports/phase3_canonical_run/phase3_run_manifest.json` (SHA-256
  `d02bf0e8...`) records `git_commit=bc3894f5809700e55c6a7ff12cb8bac06761ea4a`,
  `git_dirty=false`, 52 source hashes, relative paths and the command
  `python scripts/run_phase3_evaluation.py --output-dir runs/phase3_canonical_reproduction`;
  the canonical report is
  `reports/phase3_canonical_run/phase3_report.md` (SHA-256 `4a0c52d9...`).
  Seven of nine artifacts are byte-identical to the historical outputs;
  `primary_metrics.json` differs only in G5 adjudication fields (`g5=false`,
  `g5_status=NOT_ESTABLISHED`, `g5_operational_thresholds=null`, extra
  decision reason), `controls.json` only in execution timing, and the report
  only in commit/timestamp/run paths/G5 wording. Metrics and the H1 decision
  are identical.
- Phase 3 G5: **`NOT_ESTABLISHED`**, with `g5=false`. Operational criteria
  needed to assess that gate were not pre-registered in §8/§9; passing
  descriptive controls cannot establish it retroactively. On 2026-12-29 the
  option of a prospective confirmatory G5 run on the same frozen sample was
  evaluated and not pursued: it could not change H1 and would be a post-hoc
  addendum relative to the original run. Phase 3 is closed as a negative
  result.
- The processed Phase 3 files under `data/processed/phase3/` were intentionally
  left unchanged. Their historical `primary_metrics.json` has `g5=true` without
  pre-registration evidence; this legacy value is not a valid current PASS.
  The historical report and manifest identify the corrected current
  interpretation without altering any primary metric or underlying evaluation
  output.
- The `docs/ANALYSIS_PLAN.md` primary H1 rule and decision are unchanged. G5
  classification is separate from H1 and does not change its `REJECTED` result.

## 5. Audit register R01–R36

The risk audit was closed in commits `e6ada12` (R01–R30), `9dce4c2`
(R31–R36) and `a8f5f4d` (follow-up fetch hygiene). Every item has an
invariant test or structured hygiene check.

| ID | Issue | Resolution | Protecting tests |
|---|---|---|---|
| R01 | Protocol/config drift (`stride=10` vs frozen daily stride) | `stride: 1` primary with `stride_sensitivity: [5, 10]`; config matches ANALYSIS_PLAN | `test_config.py` |
| R02 | Index built from `close` instead of `adj_close` | `build_index_level` uses configured `price_field` (`adj_close`) with explicit `close` fallback | `test_pipeline.py` |
| R03 | Positional label assembly misaligned with market dates | Label frame assembled by date index (`pd.concat(axis=1)`) | `test_pipeline.py` |
| R04 | Hardcoded event-rate grid | Grid derived from `LabelConfig` primary + sensitivity values | `test_config.py`, `test_pipeline.py` |
| R05 | Non-finite H1/H2 deaths mishandled | Non-finite deaths capped at filtration `thresh`; `truncated=True` recorded | `topology/test_backend.py` |
| R06 | `from_triples` accepted non-finite/non-integer rows | Finite values and integer homology dimensions enforced | `topology/test_diagrams.py` |
| R07 | Essential H0 bars not tracked/validated | Essential H0 capped and counted; `0 <= count <= H0 bars`; only H0 slice preserves count | `topology/test_backend.py`, `topology/test_diagrams.py` |
| R08 | Zero-persistence bars in descriptor views | Frozen `positive_bars(min_lifetime=0.0)` excludes zero-persistence bars | `topology/test_diagrams.py` |
| R09 | Config test coupled to local data snapshot | Test marked `integration` and skips cleanly when snapshot absent | `test_config.py` |
| R10 | Missing automated CI | GitHub Actions workflow (Python 3.15) and local `scripts/check.sh` | `test_project_hygiene.py` |
| R11 | Dependency drift between pyproject/requirements | Single pinned `requirements.txt`; structured agreement/pin test | `test_phase1_packaging.py` |
| R12 | Static typing not enforced | Strict mypy config on `src`, clean at baseline | `test_phase1_packaging.py`, `scripts/check.sh` |
| R13 | Legacy root scripts remained | Removed; console entry points in `tda_engine.cli` registered in pyproject | `test_project_hygiene.py`, `test_cli.py` |
| R14 | Scripts mutated `sys.path` | Thin wrappers import package entry points; no `sys.path` edits | `test_project_hygiene.py` |
| R15 | `pct_change` could forward-fill NaN | All calls use `fill_method=None` | `test_validate.py`, `test_volatility.py` |
| R16 | Anomaly flags had no explicit downstream policy | `apply_anomaly_policy` (`keep_flagged` default / `exclude`), flags recorded in reports | `test_clean.py`, `test_pipeline.py` |
| R17 | A single NaN row excluded whole ticker | Per-row NaN drop (`missing_price_rows`), ticker kept if valid rows remain | `test_clean.py` |
| R18 | Config schema accepted invalid values | Type/range validation for all parameter sections and required paths | `test_config.py` |
| R19 | Reports lacked reproducible provenance | Provenance block with relative manifest path, hash, commit, command, timestamp | `test_pipeline.py`, `test_project_hygiene.py` |
| R20 | Manifest had no verification mode | `check_manifest` / `--check` verifies hash, size/shape and existence | `test_manifest.py` |
| R21 | Reports path hardcoded | `paths.reports` configured in `paths.yaml` and used by pipeline | `test_pipeline.py` |
| R22 | No guard against writing into `data/raw/` | `ensure_not_within` called for all Phase 0 outputs; raw files verified byte-identical | `test_pipeline.py` |
| R23 | Governance contradiction on protocol version/change control | `protocol_version: "1.0.1"` and dated changelog entry in ANALYSIS_PLAN | `test_config.py` |
| R24 | `pairwise_diameter` allocated n×n×d tensor | `scipy.spatial.distance.pdist` used instead | `topology/test_backend.py` |
| R25 | H2 untested/undecided | Sphere/torus H2 oracle tests; benchmark decision `secondary_only` recorded | `topology/test_backend.py`, `test_project_hygiene.py` |
| R26 | Market fetch silently skipped missing symbols / no retry | Retry with backoff; missing requested symbols raise `RuntimeError`; `end` documented exclusive | `test_io.py` |
| R27 | `.gitignore` typos and missing data README | Cleaned `.gitignore` (`.hypothesis/` added); `data/README.md` added | `test_project_hygiene.py` |
| R28 | Realized-volatility edge validation missing | `min_periods` validated (`1 <= min_periods <= window`) and tested | `test_volatility.py` |
| R29 | Packaging/docs drift (Python floor, tooling targets, pins) | pyproject, Python >= 3.15 floor, tool targets and docs aligned; structured packaging tests | `test_phase1_packaging.py`, docs hygiene tests |
| R30 | Typing/frozen contract details | Frozen `Phase0Result`, typed config/pipeline, `Exclusion` timestamps | `test_pipeline.py`, `test_clean.py` (full report immutability completed in R36) |
| R31 | All-NaN ticker disappeared without exclusion record | Stats computed before NaN drop; `missing_prices` precedence recorded in exclusions; empty clean frame keeps flag columns | `test_clean.py` |
| R32 | Extracted fetch/raw modules untested and unhardened | Unit tests for `earnings_raw`/`ohlcv_fetch`/CLI; retry/backoff, logging, failed-ticker CSV, stale-parquet warning, pause only between batches | `test_earnings_raw.py`, `test_ohlcv_fetch.py`, `test_cli.py` |
| R33 | CI never validated pinned environment; modern pins require a newer Python floor | Python >= 3.15 across pyproject/CI/docs; CI installs `requirements.txt`, editable dev, `pip check`; `packaging` explicit dev pin | `test_phase1_packaging.py`, `test_project_hygiene.py` |
| R34 | Hygiene tests weaker than names (loose count, missing entry point) | TODO has no hardcoded count; entry points derived from pyproject including `tda-fetch-ohlcv` | `test_project_hygiene.py` |
| R35 | Absolute manifest provenance path and stale DATA.md documentation | Relative POSIX `manifest_path`; provenance regeneration documented; DATA.md includes Phase 1 artifacts/commands and snapshot reconciliation | `test_pipeline.py`, `test_project_hygiene.py` |
| R36 | Partial `ValidationReport` immutability, silent duplicates, misplaced TODO item | `issues` tuple and functional `add()`; duplicate removed/conflict stats in reports; TODO feature contract moved to P1.5 | `test_validate.py`, `test_clean.py`, `test_project_hygiene.py` |
| Follow-up (`a8f5f4d`) | Residual fetch details: stale parquet, dead branch, trailing sleep | Stale output warning; unreachable empty branch removed; pause only between batches; G1 wording notes pending remote push | `test_ohlcv_fetch.py` |

## 6. Known limitations and operational notes

- **Phase 1 complete locally:** P1.0–P1.7 and the P1.8 consolidated report
  `reports/phase1_synthetic.md` plus `docs/PHASE1_RESULTS.md` are complete;
  all three role sign-offs were recorded 2026-12-26 and G1–G8 pass locally.
  Hosted GitHub Actions CI remains pending the initial remote push. Phase 2
  feature freeze is complete locally (see next bullet); Phase 3 evaluation
  results, the approved canonical provenance audit and the closure as a
  negative result are summarized in §4.2.
- **Phase 2 feature freeze and scope:** market baseline + primary TDA features
  and exploratory earnings features are frozen in `data/processed/phase2/`
  (outside Git) with tracked manifests/audit/report. The 1,258 sessions before
  the first locked test fold use fold-0 locked parameters for table
  completeness only and are excluded from per-fold audit counts; reported
  mask/warm-up audit covers the 4,772 locked test rows. Earnings features are
  exploratory only and never enter the primary `B + T_primary` test. The
  `arquiteto` TDA review and independent `revisor` audit ran after the initial
  provider free-usage limit; findings were fixed with change control and the
  final `revisor` verdict at `72be1b6` is **APROVADO** (Financial Validator).
- **GARCH(1,1) is a deferred secondary baseline:** the P1.6 gate decision is to
  defer GARCH(1,1), add no `arch` or other dependency, and emit no GARCH
  column or feature; the frozen primary baseline remains the seven P1.6
  columns, and revisiting GARCH requires dependency/portability review and
  change control before Phase 3 results.
- **P1.5 `maxdim > 1` is auxiliary only:** `homology_dimensions` remains
  strictly `(0, 1)`, while `maxdim > 1` may be passed to `compute_persistence`
  as an auxiliary calculation; the contract emits only H0/H1 columns and no
  H2 features.
- **P1.5 `stride > 1` normalization cost:** to preserve the causal 252
  trading-day normalization, `stride > 1` runs an additional daily
  persistence/vectorization pass (`_daily_normalization_sources`) to build the
  daily normalization source series. The cost is intentional with no cache or
  optimization in this phase; the P1.7 benchmark extrapolates strides 5 and
  10 in `reports/phase1_benchmark.json`.
- **CI hosted run pending:** no `git remote` is configured, so GitHub Actions
  has not executed yet; all gates are verified locally with the same commands.
- **H2 is secondary only:** benchmark supports H2 correctness but the primary
  contract remains the two-feature H1 block in ANALYSIS_PLAN §4.
- **Report provenance is informational:** `git_commit` is the base commit
  before the report commit and `generated_at` changes on regeneration; reports
  are not byte-for-byte reproducible by design.
- **Large data is not in Git:** `data/raw/`, `data/processed/`,
  `data/external/` and `data/metadata/` are local; only `data/manifest.json`
  and `data/README.md` are tracked. The pipeline is `write=False`-safe for
  audits and `make_data_manifest.py --check` verifies the snapshot.
- **Integration checks and local data:** `test_configured_paths_point_to_existing_inputs`
  requires the local data snapshot and skips when it is absent; the
  `test_committed_reports_provenance_is_relative_and_matches_manifest` check
  uses only tracked files (`reports/data_quality.json`, `data/manifest.json`)
  and skips only if they are absent.

## 7. Reproduction commands

```bash
# Environment
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
python -m pip check

# Quality gates
bash scripts/check.sh

# Audit the dataset in memory (no writes) and verify data integrity
tda-build-dataset --no-write
python scripts/make_data_manifest.py --check

# Recompute the topology benchmark / H2 decision (writes report)
python scripts/benchmark_topology.py

# Run the synthetic calibration lab and controls (full or --quick; writes report)
python scripts/run_phase1_lab.py
python scripts/run_phase1_lab.py --quick --output /tmp/phase1_lab_quick.json

# Reproduce the frozen Phase 2 feature artifacts (no data refresh; writes
# data/processed/phase2/*.parquet and reports/phase2_*)
python scripts/build_phase2_features.py
python -m pytest tests/test_phase2_artifacts.py tests/features/test_market.py \
  tests/features/test_earnings_exploratory.py tests/test_phase2_features.py -q

# Canonical Phase 3 reproduction in a clean worktree (writes under runs/)
python scripts/run_phase3_evaluation.py --output-dir runs/phase3_canonical_reproduction
```

## 8. Next steps

1. Push to a GitHub remote to get the first hosted CI confirmation (G1 note).
2. Phase 3 is closed as a negative result (`H1=REJECTED`,
   `G5=NOT_ESTABLISHED`); do not retroactively mark G5 as passed or modify the
   primary §9 H1 rule. The original run, the canonical reproduction and any
   future confirmatory work must remain separate; any new research question
   requires a new protocol.
3. Keep the `ANALYSIS_PLAN` change control version 1.0.2 (episode rolling-peak
   formalization) and the `revisor` sign-off record with the Phase 2 freeze;
   do not rewrite `reports/phase2_features.md`.
