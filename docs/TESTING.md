# Testing Guide

Status snapshot: 2026-12-28 (code baseline commit `9f5cd76`, with P1.8 report
and documentation updates; earlier quality counts were measured at code
baseline commit `a8f5f4d`; documentation and hygiene tests added from `ff8d8eb`
onward, with Python 3.15 stack refresh, P1.6 baseline/CSD, P1.7
evaluation/lab/benchmark and Phase 2 feature-freeze test coverage). The suite is the primary
enforcement mechanism for the project's invariants: test-first development,
causal features, oracle-checked topology, documented data cleaning and
repository hygiene. Related documents:
[README.md](../README.md), [ARCHITECTURE.md](ARCHITECTURE.md),
[PROJECT_STATUS.md](PROJECT_STATUS.md), [PHASE1_PLAN.md](PHASE1_PLAN.md).

## 1. Philosophy and workflow

- **Test-first always:** before changing behavior, write or update the test
  that encodes the intended invariant, run it to observe the expected failure,
  implement the change, then run the full suite and lint. Never leave the
  suite red and never weaken an existing test to force a pass.
- **Causality is tested:** truncation, future-poisoning and leakage checks
  guard features and labels.
- **Oracle first:** persistence primitives are validated against point clouds
  with known topology and closed-form expectations (see
  [PHASE1_PLAN.md](PHASE1_PLAN.md) Section 6).
- **No data snapshot required for unit tests:** unit tests use synthetic
  fixtures; the `integration`-marked config check inspects local inputs and
  skips cleanly when the snapshot is absent, while the integration provenance
  check uses only tracked files.
- **BDD scenarios in plain pytest:** every test module opens with a
  `Feature: ...` summary, and every `test_*` function documents its behavior
  as `Given ... / When ... / Then ...` in the function docstring. Scenarios
  describe observable behavior rather than implementation steps; plain pytest
  is used deliberately instead of adding a Gherkin runner or duplicating
  feature files and step definitions. The convention is enforced by an AST
  hygiene test in `tests/test_project_hygiene.py`.

### Structural invariants vs statistical calibration

- **Structural and deterministic invariants** are exact contracts that must
  hold for any valid input: shapes, indices, finite values, causal
  labels/windows, `crash_mask` schedules, local cycle-phase resets, IAAFT
  convergence predicates and exact marginal preservation, shared generator
  defaults, and fixed-seed reproducibility. These assertions use equality or
  exact bounds (with floating-point tolerances only where unavoidable).
- **Statistical calibration bounds** are sampling bands tied to the current
  generator defaults, sample sizes, fixed seeds, and standard-error,
  kurtosis or unconditional-variance derivations (for example Gaussian and
  Student-t moments, GARCH-t variance, multi-seed event-rate ranges and
  stressed-regime volatility separation). They are centralized as named
  constants at the top of `test_market.py`, `test_surrogates.py` and
  `test_baseline.py`, and assertions report both the observed value and the
  bound. If defaults, sample sizes, seeds or derivations change, re-derive the
  bound from theory and review the test update; never loosen a bound merely to
  make a failing test pass.

## 2. Running the suite

```bash
# Full suite (includes integration tests; the config check skips if local data is absent)
python -m pytest -q

# Unit suite only (no local data snapshot)
python -m pytest -q -m "not integration"

# A single file or test
python -m pytest tests/test_pipeline.py -q

# Complete local quality gate
bash scripts/check.sh
```

`scripts/check.sh` uses `.venv/bin/python` automatically when the isolated
`uv` environment exists; otherwise it uses the active `python`. It runs, in
order:

1. `python -m pip check`
2. `python -m ruff check .`
3. `python -m ruff format --check .`
4. `python -m mypy src`
5. `python -m pytest -q -m "not integration"`
6. `python -m pytest -q`

### Pytest configuration (`pyproject.toml`)

- `testpaths = ["tests"]`, `pythonpath = ["src"]`, `addopts = "-ra"`.
- `filterwarnings = ["error::FutureWarning"]` — pandas/numpy future
  warnings fail tests.
- Registered markers:
  - `integration`: requires the local data snapshot or tracked report files on
    disk;
  - `slow`: long-running calibration or power tests;
  - `benchmark`: runtime and memory benchmark tests;
  - `secondary`: secondary-tier topological representation tests (currently
    persistence images).
  `secondary` is applied to persistence-image tests; `slow` and `benchmark`
  are registered for long-running calibration/power and runtime/memory
  benchmark suites (the P1.7 evaluation contract tests run in the default
  suite, and the full calibration lab is executed by
  `scripts/run_phase1_lab.py` outside the default pytest budget).

### Integration tests

Seven tests are marked `integration`:

- `tests/test_config.py::test_configured_paths_point_to_existing_inputs` —
  verifies that configured paths resolve to real local files; calls
  `pytest.skip` when the snapshot is missing.
- `tests/test_project_hygiene.py::test_committed_reports_provenance_is_relative_and_matches_manifest`
  — verifies the tracked `reports/data_quality.json` provenance has a relative
  `manifest_path` and a `manifest_sha256` matching `data/manifest.json`;
  skips only if those tracked files are absent.
- `tests/test_phase2_artifacts.py::test_committed_phase2_snapshot_matches_frozen_data_manifest`
  — compares the committed `reports/phase2_snapshot.json` with the tracked
  `data/manifest.json` entries (uses only tracked files; skips if absent).
- `tests/test_phase2_artifacts.py::test_committed_phase2_episodes_match_detector_and_provisional_table`
  — recomputes episodes from the local `^GSPC` snapshot and compares with
  `reports/phase2_episodes.csv`; skips cleanly when the local market snapshot
  is absent.
- `tests/test_phase2_features.py::test_committed_phase2_outputs_manifest_audit_and_report_contract`
  — verifies the Phase 2 manifest output hashes, column order, mask relation,
  earnings tier and report tokens against the local processed outputs; skips
  cleanly when `data/processed/phase2/*.parquet` are absent.
- `tests/test_phase3_artifacts.py::test_committed_phase3_artifacts_manifest_and_report_contract`
  — verifies the Phase 3 run manifest/output/report hashes, frozen-input
  verification, pre-registered control run counts, episode row count and report
  tokens; skips cleanly when the manifest, local frozen inputs or local Phase 3
  outputs are absent.
- `tests/evaluation/test_phase3_data.py::test_committed_phase2_inputs_align_with_frozen_design`
  — loads the local Phase 2 features/labels/folds and asserts exact dates, masks,
  expected fold/event counts and episode count; skips when frozen data is absent.

The config-path check skips when the local snapshot is absent, while the
provenance and Phase 2 snapshot checks use only tracked files
(`reports/data_quality.json`, `data/manifest.json`,
`reports/phase2_snapshot.json`) and skip only if those files are absent. The
Phase 2 episode/processed-output and Phase 3 artifact checks require local
data or processed files and skip cleanly when absent. The full suite is
therefore safe to run in CI without large data.

## 3. CI workflow

`.github/workflows/ci.yml` runs on pushes to `master`/`main` and on pull
requests, on `ubuntu-latest`, with Python `3.15`:

1. checkout and setup-python;
2. upgrade pip and `python -m pip install -r requirements.txt`;
3. `python -m pip install -e ".[dev]"`;
4. `python -m pip check`;
5. `ruff check .`;
6. `ruff format --check .`;
7. `mypy src`;
8. `pytest -q -m "not integration"`;
9. `pytest -q`.

The workflow has not run on GitHub yet because no remote is configured; the
first push will provide the first hosted confirmation. Local runs execute the
same commands through `scripts/check.sh`.

## 4. Fixtures and helpers

- `tests/conftest.py` provides `make_prices` (synthetic business-day OHLCV
  factory for one or more tickers) and `make_earnings` (earnings frame
  factory), plus the `earnings_row` helper matching the 16-column source
  schema.
- `tests/fixtures/prices_tiny.csv` and `tests/fixtures/earnings_tiny.csv` are
  small fixtures used by loader/alignment tests.

## 5. Test suite map

| File | Invariants protected |
|---|---|
| `test_clean.py` | Ticker inclusion/exclusion precedence (`missing_prices` → `insufficient_history` → `late_listing` → `invalid_prices`), inclusive `min_history_days` boundary, non-positive price rejection, deterministic sort and duplicate handling with conflict counts, independent return/ratio anomaly thresholds and `keep_flagged`/`exclude` policies, isolated NaN row drop without excluding a ticker, all-NaN ticker yields empty frame with flag columns, frozen input, exclusion timestamps. |
| `test_cli.py` | `tda-extract-earnings` and `tda-fetch-ohlcv` success paths, output logging, `--help`, and documentation that `--end` is exclusive. |
| `test_config.py` | Frozen protocol defaults (`stride=1`, `adj_close`, labels, splits, embedding), configured paths reporting, legacy YAML fallback defaults, missing/invalid path keys and invalid schema values rejected, optional integration check that configured inputs exist. |
| `test_earnings.py` | `dedup_earnings` prefers original `8-K` over amendments, ties by earliest accepted, preserves `n_filings`; `effective_trading_date` session mapping (`before_open`/`during_session` same day, `after_close` next session, weekend roll-forward, unknown conservative) and missing trading days error. |
| `test_earnings_raw.py` | Raw comment-prefixed CSV parser skips comments/short rows/invalid CIK rows, strips company quotes, writes all 16 columns; raises when no header exists. |
| `test_io.py` | Price CSV/Parquet loading, sorting, filters, missing files/columns; earnings string identifiers/dates; multi-symbol and flat market-frame normalization, placeholder row removal, save/load roundtrip, missing explicit symbol error, transient download retry and retry exhaustion. |
| `test_labels.py` | Forward drawdown V-shape math, binary labels, incomplete forward window is `NaN` not zero, label at `t` ignores prices after `t + horizon` (leakage), price inside window changes label, monotonic threshold property, invalid arguments rejected, duplicate/unsorted/negative levels rejected, Hypothesis property tests. |
| `test_leakage.py` | Causal-checker meta-tests: causal features pass; centered rolling and shifted negative features are caught; constant path passes safely. |
| `test_manifest.py` | Manifest records rows and columns, `--check` accepts matching files while ignoring timestamp, detects tampered content and missing manifest. |
| `test_ohlcv_fetch.py` | `unique_tickers` strips/sorts/deduplicates; batch retry and missing-symbol failure CSV; empty response exhausting retries; exhausted failures mark batches failed; total failure with existing output warns and leaves parquet untouched; `pause_seconds` sleeps only between batches. |
| `test_phase1_packaging.py` | Dependency sources agree and every requirement is `==` pinned; ripser/persim exact pins; project Python floor >= 3.15 satisfies all installed pinned distributions; mypy/ruff target 3.15; pytest markers registered; strict mypy flags enabled; topology dependencies importable with exact versions. |
| `test_pipeline.py` | End-to-end Phase 0 writes processed files/reports; external index preferred; `--no-write` mode; index uses adjusted close with explicit close fallback; index-based label alignment with shuffled market dates; config-driven event-rate grid and all-NaN rate; provenance fields and relative `manifest_path`; custom reports directory; raw files left byte-identical; writes inside `raw` refused; anomaly policy/cleaning stats in reports (including duplicate stats); frozen `Phase0Result`. |
| `test_project_hygiene.py` | CI workflow installs pinned requirements, checks `pip check`, supports Python 3.15 and runs all gates; `scripts/check.sh` documents pinned install and gates; legacy root scripts removed; scripts don't mutate `sys.path`; all console entry points resolve; clean `.gitignore` and `data/README.md`; `DATA.md` references existing commands and Phase 1 artifacts; TODO has no stale hardcoded test count and feature contract is in P1.5; H2 benchmark artifact recorded; integration provenance check; documentation pack exists/links, README covers entry points/docs, Phase 1 plan status is in progress, project status matches tracked reports, data docs reconcile snapshot numbers, architecture covers every module and this testing guide lists every suite; Phase 3 status docs preserve the exact rejected H1 result and blocked audit/G5 distinction without retroactively passing G5 or changing the frozen primary rule. |
| `test_splits.py` | Walk-forward folds ordered and non-overlapping, purge/embargo gap measured in trading days, expanding/rolling train starts, short/empty dates yield no folds, invalid parameters raise. |
| `test_validate.py` | Price validation errors (missing column, critical NaN, duplicate ticker/date, non-positive prices) and warnings/infos (weekend rows, short history, return outliers, adjustment discontinuity, OHLC violations, unsorted rows); earnings validation warnings/infos; NaN breaks return series without forward fill; thresholds independent; frozen report and functional `add()` that does not mutate original issues. |
| `test_volatility.py` | Log/simple returns known values, realized volatility window math and annualization, zero volatility for constant returns, invalid inputs rejected, `simple_returns` does not forward-fill NaN, `min_periods` validated. |
| `test_normalization.py` (`tests/features/`) | Exact median/IQR oracles, IQR=0 mean/std fallback, zero-dispersion NaN, finite-only `min_periods`/warm-up, current-NaN propagation, future-change no-effect and past-change lookback propagation, no centering/partial warm-up, non-mutation/read-only output and input validation. |
| `test_topological.py` (`tests/features/`) | Exact direct oracles for all primary/secondary/exploratory columns, scaled derivative and identical-window zero derivative, constant/all-NaN/embedding-short/short-series degenerate contracts, mixed-NaN derivative reset, tier selection, frozen primary set/aliases/schema artifact versioning (`1.1.0`), strict `(0, 1)` homology-dimension rejection, stride 5/10 daily trading-day normalization alignment and truncation/future-poisoning causality, stride-1 causality for every feature, determinism/read-only/non-mutation, named tolerance constants, input/config validation and synthetic runtime budget. |
| `test_baseline.py` (`tests/features/`) | Frozen seven-column order and package exports, default/invalid config (including bool rejection), exact RV20/RV60/CSD-variance/CSD-AR(1) direct oracles and warm-up/NaN rules, `rv60**2 == 252*csd_var_60`, AR(1) phi=0.8 trailing ACF calibration, common-factor panel rho/eigenvalue and independent-return Monte Carlo tolerances, complete-panel NumPy correlation oracle, missing-point pairwise-complete and constant-ticker exclusion, minimum overlap/ticker eligibility boundaries, tiny 0/1-ticker panels, VIX forward-fill limit/no-backfill/zero-limit behavior, duplicate/invalid timestamp/infinite/non-positive-VIX validation, non-mutation/determinism/output copies, truncation and future-poisoning causality for all seven features including panel-level truncation, exact bool row-mask alignment, and the 583×120 realistic-panel runtime budget read from `reports/phase1_benchmark.json` with BLAS/OpenMP pools capped at one thread via `threadpoolctl` so the 5s wall-clock budget is not distorted by host oversubscription. |
| `test_metrics.py` (`tests/evaluation/`) | Average precision (including group-tie oracle), ROC-AUC, Brier, log loss, calibration intercept/slope with unpenalized logit fit and separation/non-convergence NaN fallback, lift at top fraction, recall at fixed FPR, confusion counts and rates with inclusive `p >= threshold`, empty/single-class NaN handling, length/finiteness/binary/range validation and exact `sklearn` oracle agreement where applicable. |
| `test_bootstrap.py` (`tests/evaluation/`) | Non-circular contiguous moving-block indices, default block length/replicates/seed, deterministic seed reproducibility, paired bootstrap metric difference and percentiles, invalid replicate exclusion and counts, empty valid replicate NaN behavior, alpha/seed/length/parameter validation. |
| `test_controls.py` (`tests/evaluation/`) | Fresh deterministic scaled logistic/tree model factory and unknown-kind validation, purged walk-forward training-only fitting/shared test mask/single-class fold NaN counting/prediction frame contract, baseline-versus-augmented shared-fold comparison and sign counts, shuffled-k-fold leaky-dataset separation from purged walk-forward, block label permutation preservation/non-mutation/seed determinism, and event-block lead-time helper validation. |
| `test_lab.py` (`tests/evaluation/`) | Deterministic N0/N1/P1/P2 scenario dispatch and generator regime/crash semantics, quick-versus-full lengths, unknown scenario rejection, causal prefix-stable/non-mutating baseline plus primary TDA feature assembly with warm-up NaNs and label alignment, quick strict-JSON report schema, runner output/exit-code behavior, and committed `reports/phase1_lab.json` seed counts/thresholds/scenario passes/control passes. |
| `test_benchmark_contract.py` (`tests/evaluation/`) | Committed `reports/phase1_benchmark.json` strict JSON contract: legacy H2 decision/oracles/cutoff/four timings/environment fields, `window_benchmarks` for d3/d5 with 100 windows and H0/H1 median/p95/memory, six-thousand-window stride 1/5/10 extrapolations, 900-second budget and `within_budget`, feature-battery/persistence-image timings, deferred GARCH without fit timing, and machine/package provenance metadata. |
| `test_phase1_report.py` | Phase 1 P1.8 documentary contract: `reports/phase1_synthetic.md` coverage of methods, oracle matrix, N0/N1/P1/P2, controls, benchmark, H2 decision, limitations, reproduction and sign-off slots; strict-JSON cross-checks of schema `1.1.0`/43-column tiers/aliases, lab seeds/thresholds/CIs/failures, negative-control numbers, benchmark/H2/memory/version values; three-role sign-off state (all three approved 2026-12-26, closing G8 locally with hosted CI pending initial remote push); zero-event seed lists, effective-denominator disclosure and mixed-denominator P2 diagnostic provenance; status-doc transition for plan/results/TODO/CONTEXT/README/PROJECT_STATUS; absence of unsupported market/CI/GARCH/Cao claims; and documented reproduction commands. |
| `test_phase2_artifacts.py` | Phase 2 snapshot/episode artifacts: deterministic peak-to-trough `>=10%` drawdown episodes with 252-session rolling peak, recovery deduplication and open-episode status; shallow-move and input validation; snapshot hash/shape/provenance build and write; committed snapshot consistency with `data/manifest.json`; committed episode table matching the detector and provisional event list; frozen episode columns and provisional-table contract. |
| `test_phase2_features.py` | Phase 2 frozen feature pipeline: date-aligned schema/column-order/mask contract (`B`, `T_primary`, `B ∩ T_primary`), earnings exploratory tier and `primary_test_allowed=false`, deterministic fold-parameter/audit/feature content, snapshot hash-drift detection (inputs, config, schema, episodes, manifest), artifact/manifest write contract with explicit no-predictive-evaluation scope, input alignment/duplicate rejection, causality under future poisoning, and the committed-output/manifest/audit/report contract integration check. |
| `test_phase3_data.py` (`tests/evaluation/`) | Phase 3 frozen feature space (`B`, `B + T_primary`, `B_vol`, forbidden features), synthetic and committed date/fold alignment, identical masks on locked rows, excluded pre-test rows, per-fold event counts, zero-event/ineligible folds and strict mismatch rejection. |
| `test_phase3_metrics.py` (`tests/evaluation/`) | Phase 3 literal §9 gate boundaries and `ceil(2/3)` fold rounding, strict positive fold signs excluding ineligible folds/ties, G5 remains false/NOT_ESTABLISHED without explicit pre-registration, decision classification precedence for SUPPORTED/REJECTED/NOT_SUPPORTED_BELOW_PRACTICAL_SIGNIFICANCE/INVALID_RUN, paired bootstrap defaults and forwarding, pooled diagnostic metrics reuse and synthetic shared-mask `evaluate_primary` contract. |
| `test_phase3_controls.py` (`tests/evaluation/`) | Phase 3 fixed shuffled/permutation/surrogate constants and seeds; shuffled k-fold pass rule; permuted walk-forward parity with frozen feature-set evaluation and train-only `seed + fold_id` composition; permutation/surrogate summary boundaries and complete-grid checks; four deterministic surrogate generators with leading-NaN preservation; fold-locked causal surrogate TDA block reconstruction. |
| `test_phase3_episodes.py` | Phase 3 episode window/events/alarm diagnostics, first-chronological alarms, positive-before-peak leads, misses and after-peak lags, tied feature argmax timing, train-only fold alarm quantiles matching primary OOS predictions and refit parity rejection. |
| `test_phase3_artifacts.py` | Phase 3 strict JSON sanitization/writing, Phase 2 manifest output hash/size drift detection, fixed output file set and manifest entry contract, current manifest decision adjudication (G5 false/NOT_ESTABLISHED absent pre-registration), legacy-`g5=true` report rejection, report section/token coverage and the committed Phase 3 manifest/artifact/report integration contract. |
| `test_phase3_run_paths.py` | Phase 3 isolated run outputs and manifest provenance: default mode preserves the historical artifact/report/manifest destinations and H1 REJECTED/G5 false/NOT_ESTABLISHED classification; explicit `--output-dir` routes artifacts, report and manifest under a separate run root, leaves historical first-run bytes untouched and rejects escaping or historical-root-colliding destinations before evaluation; the manifest records relative run-root paths, hashes and the canonical command. |
| `test_earnings_exploratory.py` (`tests/features/`) | Causal exploratory earnings extensions: trailing 1/5/20-session counts, 20-session density over eligible tickers, today/post/pre-effective indicators and density-by-baseline interactions; `effective_date` roll-forward alignment; pre-effective indicator requires `announcement_date <= t`; truncation and future-poisoning invariance; non-session/pre-/post-calendar handling; mask behavior with missing baseline and invalid inputs. |
| `test_market.py` (`tests/features/`) | Phase 2 market features: lightweight primary-TDA extractor matches the frozen Phase 1 extractor bit-for-bit; training-only AMI/FNN fold selection with test-row locking; frozen schema/column order/aliases; causal trailing normalization and masks; fold-locked parameter assignment; truncation/future-poisoning invariance; mask/warm-up audit consistency; input and fold validation. |
| `test_p1_7_audit_followup.py` (`tests/evaluation/`) | P1.7 audit follow-up contracts without editing auditor tests: required `lead_times` threshold and frozen `max_lead=252`, default `block_length=20, seed=0` block permutation, named short-series lab splitter report matching `_lab_splitter()` while `evaluate_walk_forward` keeps the frozen 5y/6m/20/252 `WalkForwardSplit`, benchmark separation of direct H0/H0+H1 times from explicitly derived incremental H1 with warmed isolated-subprocess VmHWM/RSS probes (`measurement_method="isolated_subprocess_vmhwm"`, `warmup_performed=true`, separate one-time `warmup_delta_mb = max(0, VmHWM_warm - VmHWM_0)`, recurring `native_peak_delta_mb = max(0, VmHWM_after - VmHWM_warm)`, `cold_total_delta_mb = max(0, VmHWM_after - VmHWM_0)`, post-warmup `vmhwm_before_mb`/`rss_before_mb` baseline, and `memory_mb`/`legacy_memory_mb = max(python_tracemalloc_peak_mb, native_peak_delta_mb, 1e-6)`) plus Python `tracemalloc`, schema-compatible informational `ru_maxrss` marked `ru_maxrss_isolated=false` and excluded from formulas, strict JSON without NaN/Infinity, and section wall times, and committed lab calibration/confusion diagnostics, aligned `per_seed` records, aggregate consistency and control per-seed entries. |
| `test_takens.py` (`tests/embedding/`) | Exact linear-ramp algebraic oracle, constant finite series allowed, non-mutation, read-only result arrays, exact positional end-index/timestamp alignment for DatetimeIndex and string labels, native timestamp dtype preservation (`datetime64`/unicode/integer), timestamp length/rank/null validation, multivariate lag-major/variable-fastest layout, harmonic circle persistent H1 oracle, and invalid dimension/delay/rank/finiteness/short-series rejection. |
| `test_windows.py` (`tests/embedding/`) | Stride 1/5/10 alignment with window 100 and business-day timestamps, default end-index timestamps, default full-window warm-up plus explicit growing partial windows, option/rank/timestamp validation, lazy iteration with future NaN, lazy per-window timestamp null rejection, read-only private window slices, truncation/future-poisoning bit equality, changed `t+1` does not affect window at `t`, and a deliberately leaky helper is caught by the alignment oracle. |
| `test_diagnostics.py` (`tests/embedding/`) | Manual histogram AMI oracle in nats and constant-series zero warning, delay local-minimum/platform/tie/fallback rules, brute-force NumPy FNN oracle over deterministic small duplicate/tie/seeded-quantized series, deterministic FNN smallest-index tie-break and Theiler exclusion, duplicate-cloud tie-break correctness, pre-validation of the highest requested dimension before neighbor search, finite inclusive FNN curve and validation, dimension threshold/fallback selection, periodic/white-noise/Lorenz/Rossler deterministic diagnostic oracles (periodic quarter-period delay, FNN dimension, fixed deterministic Rossler dimension/delay with `d=2`, `tau=11`, persistent or absent H1, normalized Lorenz bottleneck distance), immutable composed diagnostics, package public-API re-exports, and selector spy training-only isolation plus deliberately leaky selector metatest. |
| `test_embedding_causality.py` (`tests/embedding/`) | Univariate/multivariate Takens truncation and future poisoning are bit-identical for rows up to `t`; causal windows under truncation and NaN/extreme future poisoning are bit-identical up to `t`; changing only `t+1` leaves windows ending at `t` unchanged and changes later rows. |
| `test_backend.py` (`tests/topology/`) | Topological oracles and properties: square H1 closed form, H0 essential cap, two-point H0 equals distance, triangle no H1, pentagon/circle/two circles H1 counts, clusters merge separation and no H1, translation/rotation invariance, scaling multiplies coordinates, deterministic output, pairwise diameter, identical points, invalid cloud/arguments errors, truncation caps H1 death at threshold and sets `truncated`, default oracles not truncated, sphere/torus H2 oracles, non-default Manhattan metric. |
| `test_diagrams.py` (`tests/topology/`) | `PersistenceDiagram` empty/zero-size, `from_triples` sorting/validation and non-integer dim rejection, `for_dimension`, `finite()` clearing infinite deaths, invalid/mismatched inputs rejected, essential-H0 count invariants and metadata propagation (`finite`, `for_dimension`), `positive_bars` drops zero-persistence bars and zero-only diagrams become empty. |
| `test_vectorize.py` (`tests/topology/`) | Square single-tent landscape L1/L2/Linf closed forms, grid evaluation and descending layers, multi-interval additive norms, top-k layer restriction, exact analytical Lp integration for arbitrary finite p (no fixed-order numerical quadrature), equal/zero/opposite-sign/large-p segment integration, empty/zero-persistence diagrams, half-open Betti endpoint convention and summaries, persistence entropy bounds/scale invariance, descriptor birth/death geometry and `inv`, cloud scale/rigid-motion covariance, and grid/p/diagram validation. |
| `test_distances.py` (`tests/topology/`) | Closed-form single-bar/or diagonal Wasserstein-1/2 and bottleneck distances, p-exponent difference and diagonal matching, landscape and Betti exact metric properties, sign-changing landscape Lp distances via analytical exact integration checked against a high-precision `scipy.integrate.quad` oracle, entropy difference, scale covariance powers, homological derivative NaN/zero/wrapper behavior with p validation before the first-window return, zero-persistence/duplicate bars, and dimension/p/type validation. |
| `test_persistence_images.py` (`tests/topology/`) | Secondary-tier fixed-grid image shape, finite non-negative deterministic output, empty/zero-bar zeros, linear-versus-constant weighting scaling, out-of-range bars contributing only Gaussian tails without rescaling, and resolution/sigma/range/type validation. |
| `test_dynamics.py` (`tests/synthetic/`) | Periodic sine definition, seeded white noise calibration, AR(1) positive autocorrelation, non-stationary phi rejected, Lorenz/Rossler deterministic bounded/non-constant trajectories, parameter validation. |
| `test_manifolds.py` (`tests/synthetic/`) | Geometry oracles for square corners, circle radius/spacing, polygon vertices, separated circles, figure-eight lobes, seeded Gaussian clusters, annulus band bounds, torus parameterization, sphere radius, uniform square bounds, noisy circle proximity, degenerate cloud, generator input validation. |
| `test_market.py` (`tests/synthetic/`) | Shared `MarketSimulation` shape/index/finite/positive-price/label-tail-NaN contract across generators; centralized Gaussian/Student-t calibration of mean/variance/kurtosis and multi-seed event-rate intervals; GARCH-t clustering, shared `garch_t_returns` defaults and unconditional-variance calibration; `df` validated only for Student-t; volatility-planted P2 stressed-regime volatility/mean separation and trailing-volatility event separation, plus `crash_drift=0` pure-volatility stress mode with pooled multi-seed trailing-volatility separation; topology-planted P1 explicit crash mask and lead/crash schedule, matched volatility/AR(1) excluding crash sessions, local cycle phase restart on non-multiple lead/spacing, event labels inside crash-implied windows, no volatility-baseline separation contrasted with P2, and parameter validation. |
| `test_surrogates.py` (`tests/synthetic/`) | Phase-randomized spectrum/mean/circular-ACF preservation for odd and even lengths (minimum length 3) plus constant-series identity; IAAFT exact marginal, approximate ACF, deterministic output, `converged == (final_change <= tol and spectrum_error <= spectrum_tol)` including insufficient `max_iter`, stabilized-rank/high-spectrum-error non-convergence, constant/zero/tied series; moving-block bootstrap length/value/reproducibility, short-range dependence retention and constant/long-sample handling; GARCH-t clustering, zero-burn-in unconditional-variance calibration with centralized GARCH constants/bounds and parameter validation. |

## 6. Adding tests

1. Identify the invariant (data policy, causality, oracle value, contract
   validation, CLI behavior, documentation drift).
2. Add the test first and run it to confirm the expected failure.
3. Implement the smallest change that satisfies it.
4. Run `bash scripts/check.sh`; keep the suite and quality gates green.
5. If the test needs local data, mark it `@pytest.mark.integration` and skip
   cleanly when the snapshot is absent; never require network access in
   default unit tests.
