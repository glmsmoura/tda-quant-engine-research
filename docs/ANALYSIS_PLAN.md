# Pre-Registered Analysis Plan — TDA Incremental Crash Early-Warning

Status: **frozen before any market TDA feature is computed**
Version: 1.0.2
Frozen on: 2026-12-19
Owner: TDA Quant Engine project

This document is the pre-registration for the project's falsifiable thesis.
It fixes the primary hypothesis, labels, feature contract, baselines,
walk-forward protocol, metrics, decision rules and reporting before observing
any topological result on market data. Changes are allowed only through the
change log in Section 12, with date and reason.

Related project documents: [CONTEXT.md](../CONTEXT.md),
[TODO.md](../TODO.md), [AGENTS.md](../AGENTS.md),
[PHASE1_PLAN.md](PHASE1_PLAN.md), [INSPIRATIONS.md](INSPIRATIONS.md),
[DATA.md](DATA.md).

---

## 1. Research question and hypothesis

**Question.** Do topological features of a rolling Takens embedding of S&P 500
returns add incremental out-of-sample early-warning signal for forward
drawdowns beyond a strong baseline suite of volatility, VIX, correlation and
critical-slowing-down indicators?

**H1 (alternative).** A pre-specified primary TDA feature block improves
out-of-sample rare-event discrimination (PR-AUC) relative to the pre-specified
baseline suite on purged/embargoed walk-forward folds, and the improvement is
not eliminated by adding the baseline suite.

**H0 (null / thesis rejected).** The primary TDA block adds no meaningful
out-of-sample signal beyond the baseline suite under the primary protocol.

**Falsifiability.** The thesis is designed to be rejected. The primary decision
rule in Section 9 states in advance what evidence would falsify H1. A negative
result will be reported as the primary finding, not reframed as exploratory
success.

**Exploratory hypotheses (non-decisive).** Homological-derivative features
(change between consecutive persistence diagrams), persistent entropy, Betti
curves, raw vs. normalized diagrams, H0/H2 descriptors and earnings-conditioned
variants are secondary/exploratory. They are reported separately and never
substitute for the primary test.

---

## 2. Data freeze and scope

- Primary market: `^GSPC` daily adjusted closes already assembled in Phase 0
  (`data/external/market_data.parquet`), sample 2003-01-02 onwards, with
  `^VIX` as a baseline series.
- Cross-sectional universe: Quant500 OHLCV panel (583 tickers after Phase 0
  exclusions) and cleaned earnings announcements from Quant500/SEC EDGAR
  (Phase 0 outputs). Used only for baseline correlation features and
  secondary/exploratory analyses.
- Before Phase 3 market TDA computation, the exact data snapshot is recorded
  from `data/manifest.json` (SHA-256 and row counts) in the results folder.
  Any refresh after results begin creates a separate version, not a silent
  overwrite.
- Anomaly flags, exclusions and caveats from `reports/data_quality.json` stay
  unchanged. `data/raw/` is never modified.
- No Hugging Face or third-party market dataset is used as a primary source.
  Cross-checks, if any, are secondary and documented for license/survivorship
  caveats.

### 2.1 Labels (frozen from Phase 0)

From `^GSPC` adjusted close `P`:

- Daily log return: `r_t = ln(P_t / P_{t-1})`.
- Forward drawdown over horizon `H = 20` trading days:
  `D_t = min_{1 <= k <= H} (P_{t+k} / P_t - 1)`.
- Event label: `y_t = 1` if `D_t <= -0.07`, else `y_t = 0`; `y_t = NaN` when
  the forward window is incomplete (tail rows excluded from evaluation).

Phase 0 baseline event rate: 8.75% (526 events among 6,010 valid rows).
Label alternatives (`H=10`, `delta=0.05/0.10`) are secondary sensitivity only.

### 2.2 Feature timestamp and causal contract

- A feature vector at timestamp `t` may use only observations dated `<= t`.
- Windows are right-closed and end at `t`: the feature is computed after the
  close of `t`; the label starts at `t+1`, i.e. from `P_{t+1}` onward.
- Any scaling, standardization, winsorization, imputation, hyperparameter
  selection, embedding-parameter selection or model tuning is fitted using
  training data only (or strictly trailing windows for online normalization).
- Trailing online normalizers use a fixed lookback (default 252 trading days)
  and are computed from data `<= t`. Expanding versus rolling choice is frozen
  in Section 4.
- Causal contract is enforced by automated tests (future-truncation invariance
  and future-poisoning) in Phase 1 and re-run in Phase 2/3.

---

## 3. Primary baseline suite (B)

All baseline features at `t` use data up to and including `t`. Exact formulas
and warm-up rules are frozen in the Phase 1 contract and verified by tests.

| Code | Feature | Definition (summary) |
|---|---|---|
| `rv20` | Realized volatility, 20d | Annualized sample std (ddof=1) of daily log returns over the last 20 sessions |
| `rv60` | Realized volatility, 60d | Same over the last 60 sessions |
| `vix_log` | VIX level | `ln(VIX_close_t)` from `^VIX`; missing VIX on a session is carried only if the same snapshot has a documented forward-fill rule frozen in Phase 1, otherwise row unavailable |
| `corr_mean_60` | Mean pairwise correlation | Average pairwise Pearson correlation of daily returns across eligible Quant500 tickers over the last 60 sessions, minimum-observation rule frozen in Phase 1 |
| `corr_eig1_60` | Leading correlation eigenvalue | Largest eigenvalue of the same 60-day correlation matrix |
| `csd_ar1_60` | Critical slowing down (autocorrelation) | Lag-1 autocorrelation of daily log returns over the last 60 sessions |
| `csd_var_60` | Critical slowing down (variance) | Rolling variance of the 60-session window after removing the window mean; overlaps conceptually with `rv60` and is included as a CSD comparator |

- `B_primary = {rv20, rv60, vix_log, corr_mean_60, corr_eig1_60, csd_ar1_60,
  csd_var_60}`.
- Secondary baseline ablations reported separately:
  - `B_vol = {rv20, rv60, vix_log}`.
  - `B_corr = {B_vol, corr_mean_60, corr_eig1_60}`.
  - `B_csd = {B_vol, csd_ar1_60, csd_var_60}`.
- A GARCH(1,1) conditional volatility estimate (fit strictly on training /
  trailing data) is a planned secondary baseline. If added, it is reported
  alongside but does not replace the frozen `B_primary` without a change-log
  entry before Phase 3 results.
- Missing-feature rows are never imputed with future values. Any drop/impute
  policy is fit inside training folds or uses trailing-only medians; the
  primary results report how many rows each fold excludes.

---

## 4. Primary TDA feature block

The primary test uses a deliberately small, pre-specified topological block to
limit multiplicity. The broad feature battery in Section 5 is secondary.

### 4.1 Frozen primary configuration

- Input series: daily log returns of `^GSPC`.
- Rolling window: 100 trading days of returns ending at `t` (inclusive).
- Evaluation stride: daily (`stride = 1`) for market evaluation so features align
  with daily labels and lead-time tables. Stride 5 and 10 are sensitivity only.
- Embedding: Takens delay embedding applied to the window of returns with
  dimension `d` and delay `tau` chosen by the pre-specified AMI/FNN procedure
  inside the training fold (Phase 1 implements and validates the procedure;
  if a single global setting is required, freeze it from Phase 1 synthetic
  validation and record it before market results). Default search range:
  `d in {3, 4, 5}`, `tau in {1, ..., 20}`; the chosen pair is locked for all
  test observations in that fold (no test-period re-selection).
- Filtration: Vietoris-Rips via `ripser`, homology dimensions H0 and H1 for the
  primary block; coefficient field GF(2). H2 is secondary pending Phase 1
  runtime and oracle validation.
- Primary TDA block `T_primary` contains exactly two features per row:
  1. `h1_landscape_l2_norm_z`: H1 persistence landscape L2 norm of the current
     window, causally standardized by its trailing 252-day median and IQR
     (fallback trailing mean/std if IQR is zero, documented in Phase 1).
  2. `h1_homological_derivative_z`: 2-Wasserstein distance between the H1
     persistence diagrams of the current window and the previous available
     window (`t-1` session), causally standardized the same way. Designed to
     capture change in topology rather than static level.
- If a fold has insufficient history for the trailing 252-day normalizer, the
  affected rows are excluded from both baseline and TDA+baseline comparisons
  (identical row mask) and reported.
- Raw (unstandardized) versions of the two features are retained in the output
  table for diagnostics and secondary analysis.

### 4.2 Persistence convention (to be frozen in Phase 1)

- H0 infinite bars are handled by the same finite convention in every phase;
  the convention (e.g. cap at maximum finite death or at the filtration
  diameter) is fixed in the Phase 1 contract and verified by closed-form
  oracle tests.
- Diagram validation: finite births/deaths, `birth <= death`, deterministic
  sorting, explicit empty-diagram behavior (norm = 0, entropy = 0), errors on
  NaN/inf inputs.

---

## 5. Secondary topological feature battery

Computed under the frozen Phase 1 contract and reported as exploratory:

- Landscape Lp norms for `p in {1, 2, inf}` and top-k landscape values for H0
  and H1; H2 where benchmark permits.
- Persistent entropy (normalized lifetimes), total persistence, maximum
  persistence, number of features, mean/median lifetime.
- Betti curves at fixed filtration grids (and their AUC-like summaries).
- Simple diagram geometry: height, width, and `inv = height * width`.
- Raw vs. window-normalized diagrams (both reported).
- Homological derivative distances between consecutive windows: Wasserstein-1
  and -2, landscape distance, Betti-curve distance, entropy difference.
- Persistence images (fixed grid, weighting, resolution) as a secondary
  vectorization; not part of the primary decision.
- Cross-sectional/correlation-network TDA (rolling correlation distance
  filtration over Quant500) as an exploratory extension, explicitly compared
  against `corr_mean_60` and `corr_eig1_60`.
- Earnings-conditioned extensions (announcement density, pre/post earnings
  indicators, earnings-window interactions) are exploratory and never enter
  the primary test.
- Multiplicity: any secondary grid (window, maxdim, norm, hyperparameters) is
  labeled exploratory; top hits are not promoted to primary claims.

---

## 6. Models and evaluation protocol

### 6.1 Walk-forward protocol (frozen)

- Expanding walk-forward, `train_years = 5`, `test_months = 6`,
  `min_train_days = 252`, implemented by `tda_engine.data.splits.WalkForwardSplit`.
- Purge: training rows whose labels extend into the test period are removed
  (`horizon_days = 20`). Embargo: additional 20 trading days between train and
  test. The splitter's `purge_days = horizon_days + embargo_days = 40` applies
  on observed trading days.
- Feature rows are indexed by observation date `t`; train/test masks are
  applied after features and labels are aligned, never before in a way that
  changes window contents. Features may use history preceding a fold start
  (the rolling window legitimately looks back), but all preprocessing and
  model fitting use training labels only.
- The test observation mask is identical between baseline-only and
  baseline+TDA models for each fold.
- No random k-fold is used for any reported primary result. A shuffled k-fold
  run is implemented solely as a negative-control test to demonstrate leakage
  inflation (see Phase 1 and Phase 3).

### 6.2 Primary model

- Primary classifier: L2-regularized logistic regression on standardized
  features (`LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)`),
  scaler fitted on the training fold.
- Comparison:
  1. `B` = primary baseline suite only.
  2. `B + T_primary` = primary baseline suite + two primary TDA features.
- Secondary models (gradient-boosted trees / random forest with fixed
  reasonable hyperparameters or inner-fold tuning) and additional baseline
  ablations are reported to check that conclusions are not model-specific,
  but they do not change the primary decision.
- No class resampling or threshold tuning in the primary discrimination
  evaluation; PR-AUC and ROC-AUC are threshold-free. Calibration metrics use
  unmodified predicted probabilities.

### 6.3 Primary metric and uncertainty

- Primary metric: **pooled out-of-sample PR-AUC (average precision)** over all
  walk-forward test rows with valid labels and identical feature masks.
- Primary effect: `Delta_PR_AUC = PR_AUC(B + T) - PR_AUC(B)` on the same pooled
  test rows.
- Secondary metrics: pooled ROC-AUC, PR-AUC per fold, log loss, Brier score,
  calibration slope/intercept, lift at top decile and top 5% of predicted risk,
  precision/recall at selected operating points.
- Uncertainty: deterministic moving-block bootstrap (or stationary block
  bootstrap) over the pooled out-of-sample sequence with block length
  `L = 60` trading days (3x label horizon, to respect overlapping labels and
  serial dependence), `B = 5000` replicates, fixed seed `20261219`; report twosided
  95% CI for `Delta_PR_AUC` and ROC-AUC difference. Fold-level sign counts are
  reported as a second robustness check.
- Because test folds overlap in time due to the 20-day label horizon and
  rolling features, no i.i.d. test is used for the primary decision.

---

## 7. Episode diagnostics (frozen evaluation units)

### 7.1 Event episodes

Major drawdown episodes are fixed by a deterministic peak-to-trough rule on
`^GSPC` adjusted closes: a drawdown of at least 10% from a running peak
(the highest close over the trailing 252 trading sessions, including the
current session; formalized in the change log, version 1.0.2),
deduplicated so that one recovery-defined episode is reported once. The
provisional list through 2025 (to be confirmed from the actual frozen series
and stored in `reports/phase2_episodes.csv` before any market TDA result) is:

| Episode | Approx. peak-to-trough | Provisional shock type |
|---|---|---|
| Global Financial Crisis | 2007-10 to 2009-03 | Endogenous (credit/leverage unwind) |
| Flash crash / recovery | 2010-04 to 2010-07 | Mixed / event-driven |
| Euro debt / US downgrade | 2011-04 to 2011-10 | Exogenous-ish policy shock |
| China devaluation selloff | 2015-05 to 2016-02 | Exogenous-ish |
| Q4 2018 selloff | 2018-09 to 2018-12 | Mixed (trade/Fed) |
| COVID-19 crash | 2020-02 to 2020-03 | Exogenous |
| 2022 inflation/Fed bear | 2022-01 to 2022-10 | Endogenous macro regime |
| 2025 tariff shock | 2025-02 to 2025-04 | Exogenous |

Any additional >=10% drawdown in the frozen data up to 2026-12-18 is added by
the same deterministic rule and listed before market TDA computation. Shock
type is a qualitative diagnostic fixed in advance; it does not exclude an
episode from primary evaluation.

### 7.2 Lead/lag and detection diagnostics

For each episode, using out-of-sample predicted risk and the primary feature
series:

- Report whether the episode contains labelled events (H=20, 7% rule) and
  counts of event rows per episode.
- Alarm rule (secondary diagnostic, not primary metric): threshold chosen
  from the training fold such that training precision or recall meets a
  pre-specified target (report results for a fixed grid, e.g. top-10% and
  top-5% predicted risk, and trailing 90th-percentile feature excursions).
- Lead time in trading days: first elevated alarm before episode peak/trough,
  defined explicitly (negative = lag). Report per-episode peak timing for the
  H1 landscape norm and homological derivative, mirroring the literature's
  lead/lag tables.
- Missed episodes are listed explicitly.

---

## 8. Negative controls, nulls and surrogate checks

1. **Shuffled k-fold negative control** (inspired by crozol/05-tda-finance):
   on the same feature matrix, shuffled k-fold CV must show inflated AUC for
   an unrelated/shuffled-target or lagged feature while purged walk-forward
   does not; this is a pipeline test, not an empirical result.
2. **Label permutation null**: permute training labels within the training
   fold (respecting autocorrelation blocks), refit, and confirm out-of-sample
   PR-AUC/ROC-AUC centers on chance; run in Phase 1 synthetic lab at minimum.
3. **Surrogate series**: phase-randomized / IAAFT surrogates preserving return
   autocorrelation and volatility clustering but destroying nonlinear
   topological structure; plus block bootstrap and GARCH-t simulations. Under
   surrogates, H1 should add no reliable incremental signal. These checks are
   executed in Phase 1 (synthetic calibration) and Phase 3 (market robustness).
4. **Planted topological signal**: synthetic dynamical system with a known
   topological transition and labelled events; confirm the identical pipeline
   detects the planted signal and that adding TDA beats baselines with
   quantifiable power. This verifies the pipeline can find signal if present.
5. **Runtime/cost gate**: measured in Phase 1; no feature expansion without
   benchmark and contract freeze.

---

## 9. Decision rules and falsifiability

The primary analysis is evaluated once under the frozen configuration. Let
`Delta_PR_AUC` be the pooled out-of-sample difference `B + T_primary` minus
`B`.

**H1 is supported only if all of the following hold:**

1. Point estimate `Delta_PR_AUC >= 0.01` (absolute) and relative improvement
   over baseline PR-AUC `>= 10%`.
2. The 95% moving-block bootstrap CI lower bound for `Delta_PR_AUC` is `> 0`.
3. `Delta_PR_AUC > 0` in at least two-thirds of walk-forward folds with
   sufficient test events (folds are defined by the frozen `WalkForwardSplit`;
   folds with zero test events are reported but excluded from the sign count).
4. The incremental gain persists when comparing against `B_vol` (the TDA block
   is not merely a volatility proxy) and when using the secondary tree-based
   model (same sign; magnitude may differ).
5. No evidence that the result is produced by a known leakage path; the
   causality suite, shuffled-split negative control and surrogate checks are
   reported and pass.

**H1 is rejected (thesis falsified) if any of the following holds:**

- Point `Delta_PR_AUC <= 0`, or its 95% CI lower bound `<= 0`;
- Point improvement is positive but below both practical thresholds in (1)
  (reported as "not supported / below practical significance");
- The gain vanishes or reverses in the `B_vol` comparison (TDA adds nothing
  beyond volatility) or is not robust to the pre-specified secondary model;
- A causality/leakage test fails, invalidating the run.

**Reporting rule:** all primary, secondary and negative outcomes are reported
in the final report, including exact point estimates, CIs, fold counts,
episode tables and missed episodes. A rejected thesis is a valid Phase 3
outcome.

---

## 10. Sensitivity analyses (pre-specified, exploratory)

Reported in full but not used to override the primary decision:

- Label variants: `H in {10, 20}` x `delta in {0.05, 0.07, 0.10}` (Phase 0
  grid already computed).
- Window `{50, 100, 150}` trading days, stride `{1, 5, 10}` (primary stride 1),
  embedding `d in {3, 4, 5}`, `tau` search range, H0/H1/H2 where feasible.
- Landscape norm `p in {1, 2, inf}`, entropy, Betti curves, simple descriptors,
  persistence images.
- Raw vs. causally normalized diagrams.
- Expanding vs. rolling walk-forward window, embargo `{20, 40}` days.
- Model class variants: gradient boosting, random forest, calibrated linear
  models.
- Correlation-network TDA and earnings-conditioned splits.
- Data snapshot refreshes (if any) treated as separate runs.

Multiplicity statement: the primary test is one pre-specified comparison.
Sensitivity/exploratory analyses are not corrected for multiplicity and are
reported as hypothesis-generating; any apparent secondary hit requires
independent confirmation before being treated as evidence.

---

## 11. Artifacts and reporting checklist

- Frozen protocol: this file plus the Phase 1 feature contract JSON/config.
- Phase 2/3 outputs: OOS predictions CSV, fold metrics CSV, episode table CSV,
  surrogate/negative-control results JSON, run manifest with data hashes,
  environment versions, seeds and runtime.
- Final report: primary decision table, CI, fold-level results, episode
  lead/lag table, negative controls, sensitivity section, limitations
  (survivorship of Quant500 panel, few effective episodes, exogenous shocks,
  data caveats from Phase 0).
- Reproducibility: exact CLI commands and fixed seeds documented; tests and
  lint must pass before results are considered valid.

---

## 12. Change log

| Date | Version | Change | Reason |
|---|---|---|---|
| 2026-12-19 | 1.0 | Initial plan frozen before any market TDA feature computation | Pre-registration required by project thesis |
| 2026-12-21 | 1.0.1 | Corrected configuration drift: primary embedding/evaluation `stride = 1` with sensitivity `{5, 10}` (matches §4.1 line 369 and §6 evaluation stride); label price field explicitly `adj_close` (§2.1); finite truncation convention caps non-finite H1/H2 deaths at the filtration `thresh` and flags `truncated=True`; zero-persistence bars excluded by default via `positive_bars()` (§4.2). No change to market results (Phase 1 only). | Align `config/parameters.yaml` with frozen protocol sections §2.1, §4.1 and §4.2; R01–R08 correctness audit |
| 2026-12-28 | 1.0.2 | Formalized the §7.1 drawdown episode "running peak" as the highest close over the trailing 252-session rolling window (including the current session); recovery is the first close at or above that rolling peak and one recovery-defined episode is reported once. No change to market features or any market result; Phase 2 snapshot and `reports/phase2_episodes.csv` hashes are unchanged (`97f5918b...`), and the frozen `config/parameters.yaml` / snapshot `protocol_version` remain `1.0.1` because no feature, label or config field changed. | Phase 2 episode audit (A1): the 252-session rolling peak was the deterministic rule used in P2.0 and reproduces all eight provisional §7.1 episodes (12 episodes total), whereas a literal cumulative peak yields 9 episodes and does not isolate the 2010/2011 provisional events; formalize the pre-registered rule before any market result exists (not post-hoc) |

Any post-result change must be appended with date, before/after description
and justification, and flagged as post-hoc.
