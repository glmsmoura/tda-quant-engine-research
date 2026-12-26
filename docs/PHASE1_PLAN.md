# Phase 1 Plan — Topological Feature Engine and Synthetic Validation Lab

Status: **complete** (P1.0–P1.8 complete; G1–G8 pass locally; all three role
sign-offs recorded 2026-12-26; hosted CI pending the initial remote push; see
[PROJECT_STATUS.md](PROJECT_STATUS.md) and
[PHASE1_RESULTS.md](PHASE1_RESULTS.md))
Version: 1.0
Date: 2026-12-19
Pre-requisites: Phase 0 complete (data pipeline, labels, walk-forward splits,
205 tests at Phase 1 kickoff), `docs/ANALYSIS_PLAN.md` frozen,
`docs/INSPIRATIONS.md`.

Related project documents: [README.md](../README.md),
[CONTEXT.md](../CONTEXT.md), [TODO.md](../TODO.md), [AGENTS.md](../AGENTS.md),
[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md), [INSPIRATIONS.md](INSPIRATIONS.md),
[ARCHITECTURE.md](ARCHITECTURE.md), [TESTING.md](TESTING.md),
[PROJECT_STATUS.md](PROJECT_STATUS.md), [PHASE1_RESULTS.md](PHASE1_RESULTS.md),
[DATA.md](DATA.md).

---

## 1. Objective

Phase 1 builds and proves the mathematical and engineering correctness of the
topological feature engine **before** any market TDA result is computed or
interpreted. It delivers:

1. A tested H0/H1 (and optionally H2) Vietoris-Rips persistence backend with
   explicit diagram conventions.
2. A tested causal Takens embedding, AMI/FNN parameter diagnostics and
   sliding-window timestamp alignment.
3. A frozen feature contract covering the primary TDA block, secondary
   vectorizations, causal trailing normalization and homological derivatives.
4. A tested baseline/CSD feature contract matching `docs/ANALYSIS_PLAN.md`.
5. A synthetic ground-truth lab (manifolds, dynamical systems, surrogates,
   planted/null market-like processes) with oracle tests and null/power
   calibration.
6. A runtime/memory benchmark and a recorded decision on H2 and expensive
   vectorizations.
7. Tracked Phase 1 artifacts: schema, lab report, benchmark report and updated
   documentation.

Time is not the binding constraint; correctness, testability and honest
validation are. Scope is nevertheless bounded by the exit gates in Section 11:
the objective is a trustworthy engine, not a finished market study. Market
evaluation, earnings-conditioned TDA, strategy backtests and dashboards belong
to Phase 2/3.

### 1.1 Relationship to the rest of the project

```
Phase 0 (done)            Phase 1 (this plan)              Phase 2/3 (later)
─────────────────         ─────────────────────────        ───────────────────
raw data -> clean         ripser/persim backend            causal features on
prices/earnings           Takens + AMI/FNN diagnostics     ^GSPC + Quant500
labels (H=20, 7%)         topology + baseline feature      purged walk-forward
walk-forward splits       contract + causal normalizer     baseline vs +TDA
volatility baseline       synthetic oracle lab             episode lead/lag
205 tests (baseline)      null/surrogate calibration       negative result allowed
```

Phase 1 must not consume market labels to tune features. Synthetic data and
contract tests are the only inputs to design decisions. A smoke run on real
`^GSPC` prices after the feature contract is frozen is allowed only as a
runtime/sanity check and must not be reported as an empirical result.

---

## 2. Non-negotiable principles

1. **Test-first always.** For every work package, write or update the tests
   that encode the invariant first, run them to observe the expected failure,
   then implement. After every change, run the full suite and lint; never
   leave the suite red and never weaken an existing test to force a pass.
2. **Causality is a tested invariant.** A feature at timestamp `t` uses only
   observations with date `<= t`. Every feature has a truncation-invariance
   test and a future-poisoning test.
3. **Oracle first.** Every topological primitive is validated against point
   clouds or dynamical systems with known topology and, where possible,
   closed-form descriptors.
4. **One frozen primary contract, many exploratory tiers.** The primary block
   is the two-feature H1 block in `docs/ANALYSIS_PLAN.md` Section 4. All other
   descriptors are clearly tagged secondary/exploratory in the schema.
5. **No silent data changes.** NaN rows are explicit masks, diagrams
   conventions are documented, exclusions are counted, and artifacts are
   reproducible from fixed seeds.
6. **Negative results are valid.** If the synthetic lab shows the pipeline has
   no power or the null is miscalibrated, fixing that is the Phase 1 work.
7. **Repository language is English** in code, comments, docs, tests and
   commit messages. Conversation remains Portuguese.
8. **No modification of `data/raw/`** and no large derived data committed.
   Reports and schemas under `reports/` are tracked.

---

## 3. Target module architecture

Proposed additions under `src/tda_engine/` (names may be adjusted during
implementation only if documented in the schema/README):

```
src/tda_engine/
├── topology/
│   ├── __init__.py
│   ├── diagrams.py        # PersistenceDiagram, validation, sorting, conventions
│   ├── backend.py         # ripser wrapper, truncation and essential-bar policy
│   ├── vectorize.py       # landscapes, persistence entropy, Betti, descriptors
│   ├── distances.py       # Wasserstein, bottleneck?, landscape/Betti/entropy distances
│   └── persistence_images.py  # secondary vectorization (optional tier)
├── embedding/
│   ├── __init__.py
│   ├── takens.py          # delay embedding (univariate and multi-series)
│   ├── diagnostics.py     # AMI delay selection, FNN dimension selection
│   └── windows.py         # causal sliding windows with end timestamps
├── features/
│   ├── baseline.py        # VIX, correlation/network, CSD, GARCH contract
│   ├── normalization.py   # causal trailing robust/standard z-scores
│   └── topological.py     # window aggregation, derivative, frozen feature schema
├── evaluation/
│   ├── metrics.py         # PR-AUC, ROC-AUC, Brier, log loss, lift, lead/lag
│   ├── bootstrap.py       # moving-block bootstrap for pooled metric differences
│   └── controls.py        # shuffled-split / permutation / surrogate harness
└── synthetic/
    ├── manifolds.py       # circle, annulus, clusters, figure-eight, torus, sphere
    ├── dynamics.py        # Lorenz, Rossler, periodic/white-noise, planted transitions
    ├── market.py          # null and planted market-like return generators
    └── surrogates.py      # phase randomization, IAAFT, block bootstrap, GARCH-t
```

Proposed scripts:

- `scripts/run_phase1_lab.py` — runs deterministic synthetic lab and writes
  `reports/phase1_lab.json`, `reports/phase1_synthetic.md`.
- `scripts/benchmark_topology.py` — measures runtime/memory per window and
  full-market extrapolation; writes `reports/phase1_benchmark.json`.
- `scripts/export_feature_schema.py` — writes `reports/phase1_feature_schema.json`.

Proposed tests:

```
tests/
├── synthetic/            # manifold/dynamics/surrogate generators
├── topology/             # backend, vectorizations, distances, persistence images
├── embedding/            # Takens, AMI/FNN, windows, causality
├── features/             # topo pipeline, normalization, baselines, GARCH
└── evaluation/           # metrics, block bootstrap, calibration, controls
```

Existing `tests/` files remain untouched except imports/config compatibility.

Dependencies to add to `pyproject.toml` and `requirements.txt`:

- `ripser` (main backend; expected `>=0.6`)
- `persim` (distance utilities and cross-checks; expected `>=0.3`)
- optional extra `arch` (GARCH(1,1) baseline; pinned and documented)
- existing `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyarrow`, `yaml`,
  `matplotlib`, `pytest`, `hypothesis`, `ruff`

`CONTEXT.md` records the chosen stack (`ripser` + `persim`) and why (lighter,
maintained, reliable H0/H1, reproducible oracle tests). `giotto-tda` is not a
project dependency.

---

## 4. Frozen mathematical and data conventions

These conventions are fixed in `src/tda_engine/topology/diagrams.py` and the
schema JSON during P1.2/P1.5.

### 4.1 Input validation

- Point cloud input is a 2D finite float array of shape `(n, d)` with
  `n >= 2`, `d >= 1`; reject NaN, `+/-inf`, wrong rank/dtype.
- Identical points are allowed; zero-persistence bars may be dropped by the
  backend but must not produce NaN or negative lifetimes.
- Duplicate-row handling is deterministic; optional deduplication is not
  applied by default (documented).

### 4.2 Persistence diagram representation

- Internal representation: `PersistenceDiagram` dataclass storing arrays
  `dim`, `birth`, `death`, sorted lexicographically by
  `(dim, birth, death)`.
- Validation: `0 <= birth <= death` (within float tolerance), finite values
  after convention handling, non-empty dims restricted to requested values.
- `ripser` returns H0 essential bars with infinite death. **Fixed convention:**
  cap essential H0 death at the maximum finite-bar H0 death in that diagram
  (or at the filtration `threshold`, whose default is the point-cloud diameter,
  when no finite H0 bar exists). Record essential counts in metadata; never
  silently mix raw and capped diagrams.
- H1/H2 with truncated filtration: in Phase 1 we run ripser with a filtration
  `threshold` (default equal to the point-cloud diameter, the full finite
  complex for Euclidean points) so H1/H2 bars are finite; if a backend returns
  a non-finite H1/H2 death, cap it at `threshold` and set `truncated=True`
  rather than emitting NaN or leaving an infinite lifetime.
- Empty diagram is valid: all finite norms/counts are `0.0`; distances to empty
  follow the standard diagonal matching convention; entropy is `0.0`.
- Descriptor formulas:
  - lifetime `l = death - birth`; persistence diagram with finite bars only
    for descriptors.
  - total persistence `sum(l)`; max persistence `max(l)`; mean/median lifetime;
    feature count.
  - persistence entropy `H = -sum(p_i log p_i)` with `p_i = l_i / sum(l_j)`
    for `n` finite positive-lifetime bars; `0` for `n <= 1` or empty.
  - persistence landscape tent for each interval: `f_i(t) = max(0, min(t -
    b_i, d_i - t))`; landscape `lambda_k(t)` is the k-th largest value across
    tents at `t`.
  - closed-form single-tent norms:
    - `L1 = (d - b)^2 / 4` (also additive across intervals for the landscape
      L1 norm),
    - `L2^2 = (d - b)^3 / 12` (additive across tents after squaring),
    - `L_inf = (d - b) / 2` (maximum landscape value).
  - Betti curve `beta(t) = #{i: b_i <= t < d_i}` on a frozen evaluation grid;
    endpoint convention fixed in code and tests.
  - diagram geometry descriptors (secondary): height, width and
    `inv = height * width` with precise bounding-box definitions frozen in the
    schema and tested for scale covariance.
  - `h1_homological_derivative` (secondary general name) is the
    Wasserstein-2 distance between consecutive-window H1 diagrams; primary
    column is `h1_wasserstein2_prev_z`.

### 4.3 Window, embedding and time alignment

- Primary window `W = 100` trading days of `^GSPC` daily log returns ending at
  and including timestamp `t`.
- Given `d` and `tau`, the embedded point cloud of a window has
  `n = W - (d - 1) * tau` points in `R^d`; rows are
  `(x_i, x_{i+tau}, ..., x_{i+(d-1)tau})` and the feature timestamp is the last
  return's date in the window (`t`). If `n < 2`, output is NaN.
- Primary evaluation stride is `1` trading day (daily); strides 5 and 10 are
  sensitivity only.
- Embedding parameter selection (AMI for `tau`, FNN for `d`) is fitted on
  training data only and then frozen for all test rows in that fold. Phase 1
  implements the selector and proves the no-test-selection contract with tests
  and a future-poisoning test.
- Trailing normalization: primary robust z uses a trailing 252-day window
  ending at `t` (inclusive) with median and IQR; if IQR is zero or too few
  observations, fallback to trailing mean/std or NaN as fixed in
  `features/normalization.py` and tested for exact behavior. No centered,
  full-sample, or test-fitted normalization is allowed.

---

## 5. Work packages

Dependencies are ordered; work packages can be developed in parallel once
their inputs are frozen. Each WP lists tasks, tests and acceptance.

### P1.0 — Governance, dependencies, config, repository hygiene

Tasks:

1. Add `ripser`, `persim` to `pyproject.toml` dependencies and
   `requirements.txt`; optionally add `arch` extra for GARCH; install and
   record exact installed versions in the Phase 1 benchmark/report.
2. Extend `config/parameters.yaml` and `src/tda_engine/config.py` with typed
   Phase 1 settings (embedding search range, window/stride, homology dims,
   trailing normalizer length, Betti grid, primary feature toggles, seeds,
   bootstrap settings). Keep Phase 0 config tests passing.
3. Add a frozen `config/phase1_contract.yaml` (or equivalent generated schema)
   containing the primary feature names, formulas IDs, warm-up lengths, NaN
   rules and tier tags; test that config loader rejects invalid values.
4. Keep the `CONTEXT.md` stack note aligned; add links from `docs/` (no
   README exists currently; optionally add `docs/README.md` if useful).
5. Add a single local check command (documented, e.g. `scripts/check.sh` or
   equivalent) for ruff + pytest; do not rely on CI being available.

Acceptance:

- Clean install imports `ripser`, `persim` and `tda_engine`.
- `python3 -m pytest -q` and `python3 -m ruff check ...` pass.
- Config schema tests cover defaults, invalid ranges and backward
  compatibility with Phase 0.

### P1.1 — Synthetic manifolds, dynamics, market-null and surrogate generators

Tasks:

1. `synthetic/manifolds.py` (deterministic generators with fixed seeds):
   - unit circle `S1`, dense `n = 24/48/80`;
   - annulus (circle + small radial noise);
   - two separated circles / figure-eight (wedge of two loops);
   - regular pentagon and unit square (exact small oracles);
   - two and three Gaussian clusters;
   - torus grid `T2` (e.g. 12x12) and Fibonacci-lattice sphere `S2` (e.g. 64
     points) for conditional H2 oracles;
   - uniform square cloud (noise baseline) and noisy circle.
2. `synthetic/dynamics.py`:
   - white noise, AR(1), periodic sine/cosine with configurable period;
   - Lorenz and Rossler attractors (RK4 or `scipy.integrate.solve_ivp` with
     fixed step and burn-in, deterministic parameters);
   - plantable regime/transition generators for calibration (Section 7).
3. `synthetic/market.py`:
   - price/return simulators with configurable volatility clustering and
     forward-drawdown labels using the same definition as Phase 0
     (`H = 20`, `delta = 0.07` or calibrated to target event rate);
   - pure i.i.d. Gaussian/t null, GARCH(1,1)-t null;
   - volatility-planted stress signal (stressed regime combines higher
     volatility with negative drift; no cyclic topology; baseline should
     predict, TDA should not add signal);
   - topology-planted signal where cyclic/loop structure changes ahead of
     drawdowns while marginal volatility and/or AR(1) are held comparable, so
     a baseline-only model lacks the signal; explicit crash masks and local
     per-window cycle phase support non-default schedules.
4. `synthetic/surrogates.py`:
   - phase-randomized surrogates (FFT phase shuffle preserving power
     spectrum);
   - IAAFT (preserve marginal distribution and autocorrelation);
   - moving-block bootstrap (block lengths 20 and 60);
   - GARCH(1,1)-t simulation from given parameters;
   - fixed seed handling and reproducibility tests.

Acceptance:

- Every generator test checks shape, determinism, finite values, requested
  seed reproducibility, and known simple invariants (period, mean/variance
  approx, label rate in expected interval).
- Surrogate tests check spectrum/marginal preservation where applicable and
  documented failure modes.
- Oracle manifests (expected topology per manifold) are stored as structured
  test fixtures and used by P1.2/P1.3.

### P1.2 — Persistence backend and diagram contract

Tasks:

1. `topology/diagrams.py`: dataclass, validation, canonical sorting, metadata
   (`essential_h0_count`, `truncated`, `threshold`), conversion helpers to and
   from `(dim, birth, death)` arrays and ripser output.
2. `topology/backend.py`: wrapper around `ripser.ripser` with configurable
   `maxdim`, `thresh` (default diameter), metric Euclidean; deterministic
   output; cache-friendly pure function API.
3. Essential H0 capping, finite threshold handling, empty/duplicate/degenerate
   cloud behavior, error messages for invalid input.
4. Cross-check against analytic oracles: square, pair, triangle, regular
   pentagon, circle, clusters; optional cross-check with `persim`/`gudhi` if
   available only as research verification, not required runtime dependency.

Acceptance:

- All oracle diagram tests pass:
  - square corners: H1 has exactly one positive bar with `(birth, death) =
    (1, sqrt(2))` within tolerance; H0 has 4 finite/capped bars;
  - two points distance `r`: one H0 finite bar `(0, r)` plus capped essential
    bar; H1 empty;
  - equilateral triangle: no positive-persistence H1 bar;
  - dense circle: exactly one persistent H1 bar whose lifetime is clearly
    positive and stable across `n` and small noise;
  - two separated circles: two persistent H1 bars;
  - two clusters: one long H0 merging bar near cluster separation; H1 empty;
  - scaling/translation/rotation invariance as specified;
  - invalid inputs raise `ValueError`/`TypeError` consistently.
- H2 conditional oracle (sphere β2=1, torus β1=2 β2=1) is run if `ripser`
  supports it within the benchmark budget; otherwise the decision is recorded
  in `reports/phase1_benchmark.json` and H2 stays secondary/off.

### P1.3 — Vectorizations and diagram distances

Tasks:

1. `topology/vectorize.py`:
   - landscape evaluation on a grid and exact piecewise-linear norms
     (`L1`, `L2`, `L_inf`, top-k layers);
   - persistence entropy;
   - Betti curves on a frozen grid and Betti summaries;
   - total/max/mean/median persistence, counts, birth/death stats,
     height/width/inv;
   - persistence images (sklearn `PersistenceImage`-style or explicit
     implementation) with fixed grid, sigma and weighting.
2. `topology/distances.py`:
   - Wasserstein-1 and -2 between diagrams of same dimension;
   - landscape Lp distance, Betti-curve distance, entropy difference;
   - optional bottleneck if supported by `persim`/library; otherwise document
     omission;
   - homological derivative wrapper comparing consecutive windows.
3. Numerical edge cases: empty diagrams, single bar, unequal cardinalities,
   duplicate bars, zero-length bars, scale/units.

Acceptance:

- Closed-form square oracle:
  `b = 1`, `d = sqrt(2)`, `l = d - b`.
  `L1 = l^2 / 4`, `L2 = sqrt(l^3 / 12)`, `L_inf = l / 2`,
  total persistence = `l`, count = 1, entropy = 0, Betti curve = 1 on
  `[b, d)` and 0 elsewhere.
- Multi-interval landscape L1/L2 match sum of closed-form tent contributions.
- Entropy bounds `0 <= H <= log(n)`; scale invariance; single/empty values.
- Distance metric properties on small diagrams: non-negativity, symmetry,
  identity of indiscernibles (within tolerance), triangle inequality for
  Wasserstein/landscape/Betti distances where mathematically valid.
- Scale covariance: scaling cloud by `c` scales lifetimes/norms by documented
  powers; entropy and counts invariant; translation/rotation invariant.
- Persistence image: shape, non-negativity, deterministic output, finite values
  on empty/degenerate inputs; tests tagged secondary.

### P1.4 — Takens embedding, AMI/FNN diagnostics, causal windows

Status: **complete** — causal delay embeddings, deterministic AMI/FNN
diagnostics, lazy causal sliding windows and selection-isolation tests are
implemented in `src/tda_engine/embedding/` and validated in
`tests/embedding/`; G3 passes locally. Optional Cao E1/E2 diagnostics were
deliberately omitted and are never reported as computed.

Tasks:

1. `embedding/takens.py`:
   - univariate delay embedding returning rows and corresponding last-index
     timestamps; rejects invalid `d`, `tau`, short series;
   - optional multivariate embedding (series matrix with dimensions
     concatenated per lag) tested on simple linear systems; primary feature
     remains univariate `^GSPC` returns.
2. `embedding/diagnostics.py`:
   - AMI curve for lags `1..max_delay` (deterministic binning rule; handle
     constant series) and first-local-minimum selection with documented
     fallback (e.g., argmin or max_delay) and tie rule;
   - false-nearest-neighbors (Kennel) selector with fixed tolerance and
     Theiler-window default; optional Cao E1/E2 diagnostic for reporting;
   - `select_embedding_parameters(series, dim_range, max_delay)` returning
     `(d, tau, diagnostics)`.
3. `embedding/windows.py`:
   - causal sliding-window iterator yielding `(timestamp, window_values)` with
     configurable `window`, `stride`, warm-up behavior;
   - strict end-timestamp alignment; no look-ahead.

Acceptance:

- Takens algebraic oracle: on a linear ramp, embedded rows reproduce delayed
  values exactly; dimensions/delays validated.
- Periodic signal: AMI first minimum near one quarter period (tolerance based
  on discrete period); FNN selects `d = 2`; Takens embedded cloud has a
  persistent H1 loop; white noise has no persistent H1 and FNN does not
  saturate below cap.
- Lorenz: FNN selects `d = 3` (within documented robustness); Takens embedding
  reproduces the direct-coordinate topology (diagram distance below a
  calibrated tolerance in tests); AMI delay positive and finite.
- Future-poisoning: truncating input after window end leaves values/timestamps
  unchanged; modifying a value after `t` cannot change windows at `t`.
- Window alignment tests cover stride 1/5/10 and incomplete warm-up.

### P1.5 — Topological feature extraction contract and schema

Tasks:

1. `features/topological.py`:
   - configure extractor with window, stride, `d`, `tau`, `maxdim`,
     homology dims, normalization window, feature tiers;
   - for each evaluation timestamp: window returns -> Takens cloud -> diagrams
     -> raw vectorizations -> homological derivatives vs previous evaluated
     window -> causal trailing normalization -> row output;
   - primary columns exactly:
     `h1_landscape_l2_norm`, `h1_landscape_l2_norm_z`,
     `h1_wasserstein2_prev`, `h1_wasserstein2_prev_z`
     (plus diagnostic metadata/row masks);
   - secondary battery columns for landscape L1/L2/Linf H0/H1, entropy, Betti
     summaries, counts, total/max persistence, inv, raw vs normalized
     fraction/flag, distance variants, persistence images (optional tier).
2. `features/normalization.py`: trailing robust z and standard z fallback,
   exact min-period and IQR=0 behavior; never centered or future-aware.
3. Schema export: names, dtype, tier (`primary`/`secondary`/`exploratory`),
   formula ID, window/warm-up/staleness rule, NaN policy, units/target.
   Store `reports/phase1_feature_schema.json`.
4. Determinism and caching: identical input + config => bit-identical output;
   no global mutable state; optional caching keyed by hash for lab speed.

Acceptance:

- Primary and secondary outputs pass causality tests:
  - truncation invariance at many timestamps for every feature;
  - future-poisoning test (replace future with NaN/large values);
  - causal normalization test (change a past value only affects/does not
    affect future rows as expected; change a future value affects nothing).
- Degenerate windows: constant returns -> empty H1, finite zeros/NaN as
  defined, no crash; all-NaN / too-short windows -> consistent NaN rows.
- Homological derivative: identical consecutive windows -> 0; first row has
  documented NaN; known scaled diagram -> expected scaled distance.
- Schema test checks exact primary column set and tiers; a change to the
  primary set requires explicit version bump and analysis-plan change log.
- Performance acceptable on synthetic run; benchmark in P1.7.

### P1.6 — Baseline and critical-slowing-down contract

Tasks:

1. Keep/expand `features/volatility.py` or add `features/baseline.py` with
   frozen causal functions:
   - `realized_volatility` windows 20 and 60 (annualized, ddof=1,
     min_periods fixed);
   - VIX log level with documented forward-fill limit (only past values) and
     explicit NaN when unavailable;
   - CSD variance and lag-1 autocorrelation over trailing 60 sessions with
     exact formulas and minimum-observation rules;
   - cross-sectional correlation features: rolling 60-day mean pairwise
     correlation and leading eigenvalue of Quant500 daily log-return
     correlation matrix, with defined eligibility, missing-data and constant
     ticker rules, pairwise-complete handling, and deterministic eigen
     ordering (`np.linalg.eigvalsh`);
   - optional GARCH(1,1) conditional variance baseline: implemented via
     `arch` with parameters estimated using training-fold data only and
     filtered causally; if dependency/portability blocks this, record as
     deferred secondary baseline with a documented gate decision (do not
     silently claim it exists).
2. Unified `BaselineFeatureBuilder` producing the exact columns in
   `docs/ANALYSIS_PLAN.md` Section 3, with a shared row-mask contract.
3. Panel-level tests with synthetic stock panels (common-factor model,
   independent returns, missing points, constant ticker, tiny panel).
4. Causal tests for all baseline features, including panel truncation tests
   (future rows removed/changed do not affect earlier rows).

Acceptance:

- Exact analytic synthetic oracles:
  - AR(1) with known phi -> rolling lag-1 autocorrelation near phi in
    stationary regime and within tolerance;
  - common-factor panel with known loading -> leading eigenvalue > 1 and mean
    pairwise correlation approximately matches the analytic value within
    Monte Carlo tolerance;
  - independent returns -> mean pairwise correlation near 0, leading
    eigenvalue near 1 within tolerance;
  - missing VIX/panel values obey missingness policy and never backfill from
    the future.
- All baseline features pass truncation-invariance and future-poisoning tests.
- Phase 0 tests still pass; baseline naming matches ANALYSIS_PLAN.
- On realistic-size synthetic panel, feature computation completes within the
  benchmark budget recorded in `reports/phase1_benchmark.json`.

### P1.7 — Evaluation utilities, calibration lab, negative controls, benchmark

Status: **complete** — `evaluation/metrics.py`, `evaluation/bootstrap.py`,
`evaluation/controls.py`, `evaluation/lab.py` and
`scripts/run_phase1_lab.py` implement metrics, moving-block bootstrap, purged
walk-forward comparison, negative controls and the N0/N1/P1/P2 calibration lab
with committed `reports/phase1_lab.json`; `scripts/benchmark_topology.py` and
`reports/phase1_benchmark.json` record per-window d3/d5 timings, stride 1/5/10
extrapolations, the <=15-minute primary budget, feature-battery and
persistence-image costs, machine/package provenance and deferred GARCH(1,1)
status. Memory probes run in warmed isolated subprocesses
(`measurement_method="isolated_subprocess_vmhwm"`, `warmup_performed=true`):
`warmup_delta_mb` records one-time backend initialization,
`native_peak_delta_mb` records the recurring per-call native delta above the
post-warmup baseline, `cold_total_delta_mb` records warmup plus measured call,
`native_peak_rss_mb` records the absolute child peak, `memory_mb`/
`legacy_memory_mb` take `max(python_tracemalloc_peak_mb,
native_peak_delta_mb, 1e-6)`, and `ru_maxrss` stays informational and excluded
from formulas (`ru_maxrss_isolated=false`) because Linux fork/exec can inherit
the parent high-water mark. RSS deltas measure additional resident memory, not
total native allocated bytes; allocator page reuse can legitimately yield
zero. P1.8 reports `reports/phase1_synthetic.md` and
`docs/PHASE1_RESULTS.md` are written; all three role sign-offs are recorded
(2026-12-26); hosted CI remains pending the initial remote push.

The N=720 synthetic lab series cannot support the frozen market protocol's
five-year training window, so the lab uses the named short-series splitter
exception (`train_years=1, test_months=3, embargo_days=5, horizon_days=20,
min_train_days=100, expanding=True`, `purge_days=25`) and records every
effective parameter plus an explanatory note in `reports/phase1_lab.json`
under `config["splitter"]`. This is a synthetic lab exception only: the
frozen primary/market evaluation default `5y/6m/20/252` (and purge gap 40
trading days) remains unchanged in `WalkForwardSplit` and
`evaluate_walk_forward`.

Tasks:

1. `evaluation/metrics.py`:
   - PR-AUC (average precision), ROC-AUC, Brier, log loss, calibration
     intercept/slope or decile table, lift at top risk quantiles, recall at
     fixed false-positive rate, confusion metrics at specified thresholds;
   - explicit NaN/prevalence edge handling (single-class folds -> NaN and
     counted, not silently zero).
2. `evaluation/bootstrap.py`:
   - moving-block bootstrap for differences of pooled metrics (`Delta_PR_AUC`,
     `Delta_ROC_AUC`) with block length 60 and configurable seed/replicates;
   - deterministic seed reproducibility; input-order/label alignment tests.
3. `evaluation/controls.py` and `evaluation/lab.py`:
   - generic purged walk-forward evaluation on synthetic datasets using the
     existing `WalkForwardSplit`, logistic regression (primary) and optional
     tree model (secondary);
   - shuffled k-fold negative-control experiment showing inflated validation
     metrics on an explicitly constructed leaky/overlapping-window case while
     purged walk-forward does not;
   - label-permutation null and surrogate-data controls;
   - lead/lag helper for planted events and episode diagnostics.
4. Calibration experiments (fixed seeds; run in `scripts/run_phase1_lab.py`):
   - **N0 (i.i.d. Gaussian/t null):** no signal, no volatility clustering;
     labels by forward drawdown rule at calibrated threshold; baseline-only
     and baseline+TDA both at chance (pooled OOS ROC-AUC ~0.5, PR-AUC ~event
     rate; bootstrap CI includes chance). Across >= 100 seeds, empirical
     one-sided false-positive rate of the decision rule at nominal 5% is
     <= 10% and mean `Delta_PR_AUC` near 0.
   - **N1 (GARCH-t null):** volatility clustering exists, so baseline
     volatility legitimately has out-of-sample signal; the test is that TDA
     adds **no incremental signal**: `Delta_PR_AUC` centered ~0 with
     controlled false-positive rate across seeds (<= 10% at nominal 5%,
     exact tolerance pre-specified in lab JSON before looking at market).
   - **P1 (planted topology-only signal):** a deterministic cyclic/loop
     regime whose topological signature (e.g., loop persistence/landscape norm
     or homological derivative) rises ahead of injected forward drawdowns,
     while marginal volatility/AR(1) are matched between pre-crash and
     control periods as closely as possible; pipeline must detect with
     >= 80% power across replications, positive bootstrap CI lower bound for
     `Delta_PR_AUC`, and positive mean lead time in trading steps. This
     proves the pipeline can find signal when it exists.
   - **P2 (volatility-planted stress signal, optionally with negative stress
     drift):** baseline features should carry the signal and no cyclic
     topology is planted; TDA must not be credited as uniquely necessary
     (sanity check that ablation logic attributes signal correctly).
   - **Surrogate checks:** phase-randomized/IAAFT/block-bootstrap surrogates
     destroy planted nonlinear topology and should remove incremental TDA
     power while preserving baseline-appropriate structure; document results
     and runtime.
5. Benchmark (`scripts/benchmark_topology.py`):
   - per-window runtime/memory for W=100 windows at `d in {3,5}`, `tau` from
     selected values, H0/H1; 100-window timing with median/p95;
   - extrapolation to daily `^GSPC` ~6,000 windows (primary) and strides 5/10;
   - H2 small-cloud benchmark (sphere/torus) with cutoff; record decision
     (include H2 secondary or defer) with measured numbers.
   - persistence image / full feature battery timing; GARCH fit timing if
     implemented;
   - record machine info and package versions (no claims across machines).

Acceptance:

- Metrics verified against `sklearn.metrics` on hand-built cases (ties,
  single class, perfect separation); block bootstrap tests deterministic and
  alignment-safe.
- Negative-control test demonstrably separates leaked random split from
  purged walk-forward on the constructed dataset.
- Calibration lab passes N0, N1, P1, P2 thresholds above, using fixed seeds
  stored in `reports/phase1_lab.json`; report includes per-scenario seed
  counts, uncertainties and failures if any.
- Shuffled k-fold control fails loudly if a leaky preprocessing path is
  introduced into the lab.
- Benchmark JSON records runtimes/memory and H2 decision; full primary
  feature extraction fits the agreed runtime budget (target: <= 15 minutes for
  ~6,000 daily `^GSPC` windows on this machine for H0/H1; if exceeded, profile
  before Phase 2).

### P1.8 — Reports, documentation, final review and exit gate

Status: **complete** on 2026-12-26 — `reports/phase1_synthetic.md` and
`docs/PHASE1_RESULTS.md` are written, schema/lab/benchmark JSON artifacts are
tracked, local checks pass, and the three-role sign-offs are recorded. Hosted
CI remains pending the initial remote push.

Tasks:

1. Write `reports/phase1_synthetic.md`: methods, oracle matrix results,
   calibration results (N0/N1/P1/P2), negative controls, benchmark, H2
   decision, known limitations, commands to reproduce.
2. Commit tracked artifacts: `reports/phase1_feature_schema.json`,
   `reports/phase1_benchmark.json`, `reports/phase1_lab.json`,
   `reports/phase1_synthetic.md`.
3. Update docs: `CONTEXT.md` stack note, `docs/PHASE1_PLAN.md` status/gates,
   and a short `docs/PHASE1_RESULTS.md` or link to the report; document how
   to run tests and scripts.
4. Run full check: `python3 -m pytest -q` (new + old tests) and
   `python3 -m ruff check ...`; ensure clean; no big data tracked.
5. Role review sign-off recorded in report:
   - **TDA Architect:** conventions, math oracles, embedding/Takens validity,
     null/planted design;
   - **Quant Developer:** architecture, performance, determinism, test
     coverage, no leakage paths;
   - **Financial Validator:** baseline/CSD contract matches ANALYSIS_PLAN,
     metrics/lead-lag/evaluation harness are fit for later market evaluation.

---

## 6. Test oracle matrix (minimum required)

All tests use deterministic fixtures unless a fixed-seed randomized oracle is
specified. Tolerances are explicit numeric constants.

| Fixture | Construction | Required oracle assertions |
|---|---|---|
| Two points | `(0,0)`, `(r,0)` | H0 has one finite bar `(0,r)` plus capped essential; H1 empty; all distances closed form |
| Unit square | four corners `(0,0),(1,0),(1,1),(0,1)` | H1 exactly one positive bar `(1, sqrt(2))`; landscape norms closed forms in §4.2; Betti curve `1` on `[1,sqrt(2))`; total persistence `sqrt(2)-1`; entropy `0`; count `1` |
| Equilateral triangle | side `s` | No positive-persistence H1 bar |
| Regular pentagon / polygon | on unit circle, n=5/12 | H1 exactly one positive bar; lifetime stable |
| Dense circle S1 | n=24/48/80, radius 1 | H1 rank 1 persistent; β0 connected; scale/rotation/translation invariance; diagrams approx match dense limit |
| Noisy circle | circle + small Gaussian noise, fixed seed | H1 main bar persists above noise threshold; lifetime decreases smoothly with noise |
| Two separated circles | centers distance >> radius | H1 has two persistent bars |
| Figure-eight | lemniscate-style dense sampling | H1 rank 2 persistent (exact threshold calibrated in fixture; document if finite sampling differs) |
| Two/three clusters | Gaussian clusters, fixed seed | H0 merging structure matches cluster separation; H1 empty or short-lived only |
| Annulus | circular ring with radial width | H1 rank 1 persistent; H0 connected |
| Uniform square cloud | n=100, fixed seed | Max H1 lifetime far smaller than ring with equal n (separation threshold pre-set in test) |
| Torus T2 | 12x12 grid parametrization | If H2 enabled: H1 rank 2, H2 rank 1 persistent |
| Sphere S2 | Fibonacci lattice, n=64 | If H2 enabled: H1 no positive bars, H2 rank 1 |
| Scaling/rigid motion | square/circle transformed | Diagrams and descriptors transform by documented scale/invariants |
| Degenerate cloud | all identical points / constant series | H1 empty; zero-length H0; descriptors finite 0 or documented NaN; no exception |
| Sine Takens | `sin(2*pi*t/T)` | AMI first minimum near `T/4`; FNN selects `d=2`; embedded cloud has persistent H1 loop |
| White noise Takens | iid normal fixed seed | No persistent H1; FNN does not under-select below cap |
| Lorenz | RK4/solve_ivp, fixed params/burn-in | FNN selects `d=3`; Takens-aware diagrams agree with direct 3D coordinate diagrams within calibrated distance; finite `tau` |
| Rossler | deterministic integration | H1 persistent loop in embedding; diagnostics finite |
| AR(1) | known phi | rolling lag-1 correlation recovers phi within tolerance; baseline causal |
| Factor panel | common factor + idio noise, fixed seed | `corr_mean_60`, `corr_eig1_60` match analytic/Monte Carlo expectations; causal |
| Surrogates | phase-randomized/IAAFT/block/GARCH-t | Preserve intended properties; deterministic with seed; difference from original documented |

Causality/oracle tests are mandatory for every row of the feature and baseline
contracts; they are not optional slow tests.

---

## 7. Synthetic calibration design details

1. **Labels:** all synthetic market-like processes use the same forward
   drawdown rule as Phase 0 (minimum future close over next `H=20` steps at
   least `-delta`; tune the synthetic crash amplitude or `delta` so event
   rates are not degenerate, target ~5–15%).
2. **Scenario N0:** i.i.d. Gaussian and Student-t returns; no serial
   dependence and no clustering. Both baseline and TDA should be chance.
3. **Scenario N1:** GARCH(1,1) with Student-t innovations. Volatility
   clustering creates real baseline predictability; calibration target is
   incremental `Delta_PR_AUC ~ 0` with controlled false positives. This
   avoids the incorrect assumption that baseline AUC must equal 0.5 under
   clustered volatility.
4. **Scenario P1:** build a return/price process where a latent topological
   state (e.g., a slowly varying cyclic oscillation or coupling whose loop
   persistence/landscape norm changes) drives crash probability or directly
   injects drawdowns after a lead window, while volatility and AR(1) are
   approximately matched between high- and low-topology state windows. Start
   with a simple deterministic construction for unit tests (exact timing,
   then noisy version for power). Verify at least 80% power for detecting
   positive `Delta_PR_AUC` with the frozen logistic pipeline and positive
   lead time. If P1 cannot be built without leaking volatility information,
   document the failure and revise the synthetic design before Phase 2 (this
   is a gate issue, not something to paper over).
5. **Scenario P2:** volatility-planted stress (e.g., time-varying scale
   jumps/regime shifts, optionally with negative stress drift as in the
   generator, visible to baseline models but with no cyclic topology-only
   feature); verifies ablation attribution and that TDA is not falsely
   credited.
6. **Replication and seeds:** fixed master seed; at least 100 seeds for N0/N1
   null calibration and at least 50 for P1/P2 power, unless runtime forces a
   documented reduction; report empirical rejection rates with binomial
   uncertainty. All seeds and summary distributions saved in JSON.
7. **Decision rule in lab:** mirror ANALYSIS_PLAN: logistic regression primary
   model, pooled OOS PR-AUC difference, moving-block bootstrap, same folds and
   masks; no test-period tuning.

---

## 8. Causality and leakage test checklist

For every feature in `reports/phase1_feature_schema.json`:

1. **Truncation invariance:** computing feature at `t` on full series vs
   series truncated at `t` gives equal values within tolerance.
2. **Future poisoning:** replacing all observations after `t` with NaN or
   extreme values does not change feature at `t` or any row `<= t`.
3. **Normalizer causality:** trailing `z` at `t` depends only on raw values in
   `[t-251, t]`; early rows are NaN as specified.
4. **Embedding selection isolation:** selected `(d, tau)` from a training
   slice is unchanged when test/future data is appended or poisoned; a test
   with a spy/recording selector asserts no test data is passed in.
5. **Window alignment:** window rows map to end timestamp `t`; changing value
   at `t+1` cannot affect feature at `t`.
6. **Baseline panel causality:** removing/changing future panel rows does not
   affect earlier correlation/eigenvalue features; no backfills.
7. **Evaluation split integrity:** check every walk-forward fold has
   `train_label_end < test_start` with purge/embargo respected; shuffled-kfold
   negative control is isolated to its test.

Every checklist item must have at least one negative test that proves the
checker catches a deliberately leaky stub (as in Phase 0 `test_leakage.py`).

---

## 9. Runtime and resource budget

- Unit/property test suite: must stay fast enough for routine local runs;
  slow calibration and benchmark scripts are separate from default pytest
  (use markers if needed, but all correctness/oracle/causality tests run by
  default).
- Primary market feature extraction target: **<= 15 minutes** for ~6,000 daily
  `^GSPC` windows (W=100, H0/H1, primary + core secondary battery) on this
  machine; if exceeded, profile/fix before Phase 2 or document an approved
  plan change.
- Memory target: peak well below available RAM; process windows streaming
  rather than materializing all point clouds at once.
- H2 included in Phase 1 only if small-cloud oracle tests pass within
  reasonable runtime and full-market extrapolation is below a documented
  threshold; otherwise H2 is explicitly secondary/off (decision recorded in
  benchmark JSON and report).
- Persistence images / full exploratory feature battery can be slower but
  must have measured per-window costs.

---

## 10. Deliverables

| Artifact | Content |
|---|---|
| `src/tda_engine/topology/...` | Validated persistence backend, diagrams, vectorizations, distances |
| `src/tda_engine/embedding/...` | Takens embedding, AMI/FNN diagnostics, causal windows |
| `src/tda_engine/features/...` | Topological feature extractor, normalization, baseline/CSD/GARCH contract |
| `src/tda_engine/synthetic/...` | Manifolds, dynamics, market-null generators, surrogates |
| `src/tda_engine/evaluation/...` | Metrics, moving-block bootstrap, controls, lab harness |
| `scripts/run_phase1_lab.py` | Reproducible synthetic calibration runner |
| `scripts/benchmark_topology.py` | Runtime/memory benchmark and H2 decision |
| `scripts/export_feature_schema.py` | Schema export |
| `tests/...` | Oracle, property, causality, calibration and control tests |
| `reports/phase1_feature_schema.json` | Frozen feature contract schema with tiers |
| `reports/phase1_lab.json` | Synthetic lab numerical results, seeds, verdicts |
| `reports/phase1_benchmark.json` | Runtime/memory measurements and H2 decision |
| `reports/phase1_synthetic.md` | Human-readable Phase 1 report and limitations |
| Updated config/docs | `config/parameters.yaml`, config loader, `CONTEXT.md`, Phase 1 docs |

---

## 11. Exit gates (all must pass before Phase 2)

| Gate | Criterion |
|---|---|
| G1 — Hygiene | Dependencies installed/pinned and documented; config tests pass; ruff and pytest clean from a clean environment; no raw/large data tracked |
| G2 — Topological oracles | All required rows of Section 6 oracle matrix pass; closed-form descriptors and metric properties pass; H2 decision recorded |
| G3 — Embedding diagnostics | Takens/AMI/FNN oracles pass (periodic, white noise, Lorenz, Rossler); window alignment and selection-isolation tests pass |
| G4 — Feature contract | Primary and secondary schema frozen; all topological features pass truncation/future-poisoning/normalization/degenerate tests; schema exported and versioned |
| G5 — Baselines/CSD | ANALYSIS_PLAN baseline columns implemented and tested causally (RV 20/60, VIX, correlation/leading eigenvalue, CSD; GARCH status documented) |
| G6 — Calibration and controls | Negative-control split test catches leakage; N0/N1 null calibration controlled; P1 power >= 80%; P2 attribution sanity passes |
| G7 — Runtime | Benchmark recorded; primary extraction extrapolation <= 15 min or approved documented exception; memory and H2 decision recorded |
| G8 — Review | Three-role review sign-off recorded; `reports/phase1_synthetic.md` lists known limitations and exact reproduction commands; no unresolved leakage or correctness bug |

Gate status at 2026-12-26: G1–G8 are verified locally, with the three-role
sign-off closing G8 locally. Hosted GitHub Actions CI remains pending the
initial remote push; no hosted CI pass is claimed. Failure of any gate blocks
Phase 2 market feature rollout. Fixing a failure is Phase 1 work; gates are
not waived silently.

---

## 12. Out of scope for Phase 1 (Phase 2/3)

- Computing and interpreting TDA features on real market labels or reporting
  market PR-AUC/AUC (Phase 3; data snapshot and feature contract must be
  frozen first).
- Earnings announcement integration into TDA (Phase 2/3 exploratory).
- Strategy/backtest or portfolio construction.
- Dashboards/Streamlit UI.
- Persistence images or H2 in the primary decision (secondary/optional only).
- Full correlation-network TDA exploration beyond baseline correlation
  features; that is a Phase 2 exploratory extension.
- Final model selection/hyperparameter search on market data.

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Backend edge cases (essential H0, empty diagrams, duplicate points) | Explicit diagram contract + oracle matrix + property tests before feature extraction |
| Leakage through normalization, embedding selection or scaling | Trailing-only normalization, fold-scoped selection, truncation and future-poisoning meta-tests, negative controls |
| H2/persistence image runtime explosion | Benchmark before enabling; default H2 secondary with decision gate |
| Synthetic planted signal too easy or leaks volatility | P1 matched-volatility design, P2 volatility/stress control (no cyclic topology; baseline should predict), report failures and revise |
| Null calibration wrong because baseline legitimately predicts under GARCH | Separate N0 (both chance) and N1 (baseline signal, TDA incremental null) |
| Cross-sectional features expensive or fragile with missing tickers | Deterministic eligibility rules, pairwise-complete windows, optimized rolling computation, benchmark, unit tests |
| Scope creep | Frozen deliverables and gates; secondary tiers tagged exploratory |
| Reproducibility drift | Fixed seeds, pinned versions, report command lines, manifest snapshot before Phase 2/3 |

---

## 14. Execution order and checkpoints

1. **Checkpoint A (after P1.0–P1.2):** dependencies/config clean; diagram backend
   and synthetic manifold oracles pass.
2. **Checkpoint B (after P1.3–P1.4):** vectorization/distance oracles pass;
   Takens/AMI/FNN/window causality tests pass. **Reached locally:** P1.3 and
   P1.4 are complete and their tests/lint pass; G2 and G3 pass locally.
3. **Checkpoint C (after P1.5–P1.6):** topological and baseline feature
   contracts frozen and schema exported; all causality/baseline tests pass.
4. **Checkpoint D (after P1.7–P1.8):** synthetic calibration lab (N0/N1/P1/P2),
   negative controls and benchmark pass; reports written; three-role review
   sign-off; Phase 2 may start. **Completed locally (2026-12-26):** P1.7 and
   P1.8 complete; G1–G8 pass locally; all three role sign-offs recorded;
   hosted CI pending the first remote push; Phase 2 not started.

Each checkpoint should be committed once tests/lint pass, with an English
commit message describing the completed work package(s). Any deviation from
this plan is recorded in `docs/PHASE1_PLAN.md` or the report with date and
reason.
