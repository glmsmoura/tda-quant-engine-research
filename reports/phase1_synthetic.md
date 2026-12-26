# Phase 1 Synthetic Validation Report

Date: 2026-12-26  
Code baseline: `9f5cd76`  
Protocol version: `1.0.1`

## 1. Executive summary and scope

This report closes Phase 1 and gate G8 locally, with all three role sign-offs
recorded, at the honest limit of the available evidence. **This is synthetic
validation only.** It does not validate the method in the market, does not
establish profitability or predictive power, and does not start Phase 2.
**No market TDA feature has been computed or interpreted**, and no market TDA
result exists.

All numbers in this report are taken from the committed JSON artifacts
`reports/phase1_feature_schema.json`, `reports/phase1_lab.json` and
`reports/phase1_benchmark.json`. The Phase 0 snapshot numbers are from
`reports/data_quality.json`. The presentation material under
`data_visualization/` was used only as a clarity guide and is not a source of
official numbers. This report is authored from the committed artifacts; the
Phase 1 runner scripts do not generate it.

Gates G1–G8 pass **locally** on this machine. Hosted GitHub Actions CI remains
pending the initial remote push (first hosted run not yet executed); only the
local quality gate `bash scripts/check.sh` is claimed. The frozen protocol
[`docs/PHASE1_PLAN.md`](../docs/PHASE1_PLAN.md) and
[`docs/ANALYSIS_PLAN.md`](../docs/ANALYSIS_PLAN.md) were not modified.

## 2. Methods and frozen contracts

- **Topological pipeline:** causal trailing window of `^GSPC` daily log
  returns (W = 100 trading days in the frozen market contract), Takens delay
  embedding, Vietoris–Rips persistence via `ripser` over GF(2), H0 and H1 for
  the primary contract. `PersistenceDiagram` rows are finite and sorted with
  `0 <= birth <= death`; essential H0 bars are capped at the maximum finite H0
  death or at filtration `threshold` and counted; non-finite H1/H2 deaths are
  capped at `threshold` with `truncated=True`; zero-persistence bars are
  excluded from descriptors by the frozen `positive_bars()` view. Entropy is in
  nats; landscape tent norms have the closed forms `L1 = l²/4`,
  `L2 = sqrt(l³/12)` and `L_inf = l/2`; Betti curves use the half-open
  convention `[birth, death)`.
- **Frozen feature schema:** `reports/phase1_feature_schema.json`, schema
  version `1.1.0`, protocol `1.0.1`, 43 columns in feature order:
  **4 primary**, **36 secondary**, **3 exploratory**. The primary block is
  exactly `h1_landscape_l2_norm`, `h1_landscape_l2_norm_z`,
  `h1_wasserstein2_prev` and `h1_wasserstein2_prev_z`. The
  `ANALYSIS_PLAN` derivative aliases `h1_homological_derivative` and
  `h1_homological_derivative_z` map to the Wasserstein columns. The three
  exploratory columns are `h1_persistence_image_sum`,
  `h1_persistence_image_l2_norm` and `h1_persistence_image_max`.
  Trailing robust z-scores use a 252-trading-day trailing window with
  median/IQR and a documented mean/std fallback; no centered, full-sample or
  test-fitted normalization is used.
- **Baseline suite:** seven frozen columns (`rv20`, `rv60`, `vix_log`,
  `corr_mean_60`, `corr_eig1_60`, `csd_ar1_60`, `csd_var_60`) implemented
  causally in `features/baseline.py`.
- **Evaluation protocol:** L2-regularized logistic regression with training-fold
  scaling; pooled out-of-sample PR-AUC primary metric; moving-block bootstrap
  with block length 60, 5000 replicates, seed `20261219` and alpha `0.05`;
  nominal alpha `0.05`, maximum false-positive rate `0.10`, minimum power
  `0.80`, minimum practical `Delta_PR_AUC` `0.01`. The primary splitter in
  `WalkForwardSplit` and `evaluate_walk_forward` remains the frozen market
  default (5-year training, 6-month test, 20-day label horizon, minimum 252
  training days, purge gap 40 trading days).
- **Synthetic lab splitter exception:** the N = 720 synthetic lab cannot support
  a five-year training window. It explicitly uses the named short-series
  splitter exception reported in `reports/phase1_lab.json` under
  `config["splitter"]`: `train_years=1`, `test_months=3`, `embargo_days=5`,
  `horizon_days=20`, `min_train_days=100`, `expanding=true`, `purge_days=25`.
  The frozen market default is unchanged. The lab also uses reduced synthetic
  settings (window 22, `d=2`, `tau=1`, normalization minimum periods 10), so it
  does not exercise the frozen W=100 AMI/FNN selector, the 252-day normalizer
  or the 5-year splitter.
- **Deferred and omitted items:** GARCH(1,1) is explicitly deferred as a
  secondary baseline (`garch_status: deferred`), with no `arch` dependency,
  no GARCH column and no GARCH fit timing. Optional Cao E1/E2 diagnostics were
  omitted and are never reported as computed. Persistence images are
  secondary/exploratory only and never enter the primary decision.

## 3. Oracle matrix results (G2)

Every required row of the Phase 1 oracle matrix in `docs/PHASE1_PLAN.md`
Section 6 maps to committed tests in `docs/TESTING.md` and passes locally.

| Oracle fixture | Protecting tests | Status |
|---|---|---|
| Two points | `topology/test_backend.py` | Pass |
| Unit square | `topology/test_backend.py`, `topology/test_vectorize.py`, `topology/test_distances.py` | Pass |
| Equilateral triangle | `topology/test_backend.py` | Pass |
| Regular pentagon / polygon | `topology/test_backend.py` | Pass |
| Dense circle S1 | `topology/test_backend.py`, `topology/test_vectorize.py` | Pass |
| Noisy circle | `topology/test_backend.py`, `synthetic/test_manifolds.py` | Pass |
| Two separated circles | `topology/test_backend.py` | Pass |
| Figure-eight | `topology/test_backend.py` | Pass |
| Two/three clusters | `topology/test_backend.py`, `synthetic/test_manifolds.py` | Pass |
| Annulus | `topology/test_backend.py` | Pass |
| Uniform square cloud | `topology/test_backend.py` | Pass |
| Torus T2 and sphere S2 (H2) | `topology/test_backend.py` | Pass (small-cloud oracles) |
| Scaling / translation / rotation | `topology/test_backend.py`, `topology/test_vectorize.py`, `topology/test_distances.py` | Pass |
| Degenerate cloud | `topology/test_backend.py`, `topology/test_diagrams.py`, `topology/test_vectorize.py` | Pass |
| Sine Takens | `embedding/test_takens.py`, `embedding/test_diagnostics.py` | Pass |
| White noise Takens | `embedding/test_diagnostics.py` | Pass |
| Lorenz | `embedding/test_diagnostics.py`, `embedding/test_takens.py` | Pass |
| Rossler | `embedding/test_diagnostics.py` | Pass |
| AR(1) baseline | `features/test_baseline.py` | Pass |
| Factor panel | `features/test_baseline.py` | Pass |
| Surrogates | `synthetic/test_surrogates.py`, `evaluation/test_lab.py` | Pass |

Closed-form descriptor oracles, diagram distance metric properties,
scale/rigid-motion covariance, degenerate-input contracts and causality tests
pass. H2 sphere and torus oracles pass, but H2 remains `secondary_only`.

## 4. Calibration lab: N0, N1, P1 and P2

Source: `reports/phase1_lab.json` (`all_passed = true`, lab runtime
`325.3` seconds, master seed `20261224`, `scenario_n = 720`, bootstrap block
length 60 with 5000 replicates at seed `20261219`). Every scenario records zero
failures (`failures: none`); all per-seed failure fields are null.

| Scenario | Seeds | Mean Delta_PR_AUC | 95% bootstrap CI | Event rate | FPR field | Power field | Chance CI inclusion | Valid bootstrap replicates |
|---|---|---|---|---|---|---|---|---|
| N0 | 20261224–20261323 (100 seeds) | 0.0004 | [-0.0299, 0.0261] | 0.0830 | 0.05 | 0.05 | 0.90 | 4891.35 |
| N1 | 20262224–20262323 (100 seeds) | 0.0008 | [-0.0302, 0.0317] | 0.0668 | 0.01 | 0.01 | 0.85 | 4331.72 |
| P1 | 20263224–20263273 (50 seeds) | 0.4097 | [0.1150, 0.6768] | 0.1292 | 0.90 | 0.90 | 0.10 | 4965.96 |
| P2 | 20264224–20264273 (50 seeds) | -0.0033 | [-0.0377, 0.0364] | 0.1130 | 0.02 | 0.02 | 0.84 | 4548.10 |

Each scenario has 438 mean test rows. The threshold policy is nominal alpha
`0.05`, maximum false-positive rate `0.10`, minimum power `0.80` and minimum
practical `Delta_PR_AUC` `0.01`.

- **N0 (i.i.d. null, 100 seeds):** both models are near chance; the null
  rejection rate (`false_positive_rate`) is `0.05` and the bootstrap CI
  includes chance in `0.90` of seeds.
- **N1 (GARCH-t null, 100 seeds):** volatility clustering gives the baseline
  legitimate signal while incremental TDA stays centered near zero
  (`Delta_PR_AUC = 0.0008`, CI `[-0.0302, 0.0317]`); the null rejection rate
  is `0.01`.
- **P1 (topology-planted signal, 50 seeds):** power is `0.90` (>= 0.80), mean
  `Delta_PR_AUC = 0.4097` with positive CI lower bound `0.1150`, and mean lead
  time `32.69` trading days. Under the planted alternative, the reported
  `false_positive_rate` value `0.90` is the decision-positive rate, not a
  false-positive rate; it equals the power field.
- **P2 (volatility-planted stress, 50 seeds):** the baseline carries skill over
  the event rate (`baseline_skill_over_event_rate = 0.0358`) and TDA adds
  nothing (`Delta_PR_AUC = -0.0033`, CI `[-0.0377, 0.0364]`);
  `attribution_sanity = true`.

**Effective denominators and zero-event seeds (frozen lab aggregation).**
Per-seed records in `reports/phase1_lab.json` include zero-event seeds whose
PR-AUC/CI fields are null while their `failure` field is null:

- **N1:** 6/100 seeds (`20262236`, `20262238`, `20262250`, `20262289`,
  `20262293`, `20262294`) have zero events. `mean_delta_pr_auc`, bootstrap CI
  limits and the baseline/augmented mean metrics are means over the 94 valid
  seeds, while `mean_event_rate`, `false_positive_rate`/`power`,
  `chance_ci_inclusion_rate` and `mean_bootstrap_valid_replicates` use all 100
  seeds. Consequently `mean_event_rate = 0.0668` (valid-94 mean `0.0711`),
  `mean_bootstrap_valid_replicates = 4331.72` (valid-94 mean `4608.21`), and
  the rates `0.01`/`0.85` are counts over 100 (1/100 decision-positive,
  85/100 chance-CI inclusion).
- **P2:** 1/50 seed (`20264238`) has zero events. `mean_delta_pr_auc`,
  bootstrap CI limits and the baseline/augmented mean metrics are means over
  the 49 valid seeds, while `mean_event_rate`, `false_positive_rate`/`power`,
  `chance_ci_inclusion_rate` and `mean_bootstrap_valid_replicates` use all 50
  seeds. Consequently `mean_event_rate = 0.1130` (valid-49 mean `0.1153`),
  `mean_bootstrap_valid_replicates = 4548.10` (valid-49 mean `4640.92`), and
  the rates `0.02`/`0.84` are counts over 50. The recorded
  `baseline_skill_over_event_rate = 0.0358` is a mixed-denominator diagnostic
  (49-seed mean baseline PR-AUC minus 50-seed mean event rate); on the common
  49 valid seeds the derived value is `0.0335`. `attribution_sanity = true`
  still holds. This frozen-lab aggregation is disclosed rather than changed in
  P1.8; aligning the mask is a controlled P1.7 follow-up if pursued.

Single-class folds and non-finite bootstrap replicates are counted in the
per-seed records and excluded from metric means; zero-event seeds remain in
rate denominators and are listed above. Caveat: the lab uses the reduced
settings and the short-series splitter exception described above, so P1 power
and lead time do not transfer to market data.

## 5. Negative controls

Source: `reports/phase1_lab.json` (`controls`), all `passed = true`,
`failures: none`.

- **Negative control — shuffled k-fold:** leaky shuffled split ROC-AUC
  `1.000` versus purged walk-forward `0.504`, separation `0.496`. The leakage
  is detected and the purged protocol does not inherit it.
- **Negative control — label permutation (5 seeds):** mean PR-AUC `0.1273`,
  mean ROC-AUC `0.4661`, consistent with chance after block permutation.
- **Negative control — surrogates (5 seeds each):** all three methods remove
  incremental TDA power: `iaaft` mean Delta_PR_AUC `-0.0036`,
  `moving_block_bootstrap` `-0.0017`, and `phase_randomized` `-0.0056`.
  Every per-method control passed with no failures.

## 6. Benchmark, H2 decision and resource methodology

Source: `reports/phase1_benchmark.json`. Testing used synthetic data only.

### H2 decision and oracles

- `h2_decision = secondary_only`
- `h2_oracles_passed = true`
- per-case cutoff `budget_seconds_per_case = 5.0`
- H2 oracle timings (seconds): sphere n=64 maxdim1 `0.004330`, sphere n=64
  maxdim2 `0.012976`, torus 12x12 maxdim1 `0.010127`, torus 12x12 maxdim2
  `0.159703`.

H2 is supported by the backend and small-cloud oracles but stays
`secondary_only`, outside the primary feature schema; no H2 columns are
emitted and no market-scale H2 runtime is claimed.

### Window benchmark and extrapolation

Synthetic W=100 windows, 100 samples per dimension, `tau=1`:

| Dimension | Direct H0 median / p95 (s) | Direct H0+H1 median / p95 (s) | Derived incremental H1 median / p95 (s) |
|---|---|---|---|
| d3 | 0.000821 / 0.000864 | 0.001592 / 0.001780 | 0.000773 / 0.000951 |
| d5 | 0.000807 / 0.000893 | 0.001734 / 0.001964 | 0.000894 / 0.001105 |

Derived incremental H1 is explicitly labeled derived (maxdim1 minus paired
maxdim0), not a direct timing. Extrapolation to 6,000 daily windows gives
`67.861` s at stride 1, `13.572` s at stride 5 and `6.786` s at stride 10
against a `900` s primary extraction budget (`within_budget = true`). The
`67.861` s figure is a topology window-extraction extrapolation only, not an
end-to-end market pipeline runtime (baseline and I/O are outside it). Single
`feature_battery_seconds = 0.464` and `persistence_image_seconds = 0.000256`
were measured on synthetic data.

### Memory methodology

Each representative memory probe runs in a fresh Python subprocess with
`measurement_method = isolated_subprocess_vmhwm` and
`warmup_performed = true`. One-time initialization is separated into
`warmup_delta_mb`; the recurring per-call cost is `native_peak_delta_mb`;
legacy `memory_mb` is explicitly
`max(python_tracemalloc_peak_mb, native_peak_delta_mb, 1e-6)`. Fields
`ru_maxrss` are informational only (`ru_maxrss_isolated = false`) and excluded
from every formula because Linux fork/exec can inherit the parent high-water
mark. Resident-RSS deltas measure additional resident memory, not total native
bytes allocated; allocator page reuse can legitimately yield zero.

| Dimension | maxdim | warmup_delta_mb | native_peak_delta_mb | legacy_memory_mb |
|---|---|---|---|---|
| d3 | 0 | 4.644531 | 0.000000 | 0.279787 |
| d3 | 1 | 4.679688 | 0.000000 | 0.279787 |
| d5 | 0 | 4.597656 | 0.000000 | 0.268682 |
| d5 | 1 | 4.703125 | 0.000000 | 0.268682 |

Environment and package pins: Python `3.15.3`, numpy `2.5.5`, pandas
`3.1.2`, scipy `1.18.1`, scikit-learn `1.10.0`, ripser `0.7.1`, persim
`0.4.3`; single Linux x86_64 machine. `garch_status = deferred`; no GARCH fit
timing exists.

## 7. Known limitations

- **Synthetic validation only:** no market TDA feature has been computed or
  interpreted. Synthetic P1 power and lead time do not establish predictive
  power, market validation, profitability or a trading signal. Phase 2 has not
  started.
- **Lab configuration caveat:** the lab uses N = 720, window 22, `d=2`,
  `tau=1`, normalization minimum periods 10 and the named short-series
  splitter exception (`train_years=1`, `test_months=3`, `embargo_days=5`,
  `purge_days=25`) instead of the frozen 5-year/6-month/20/252 market splitter
  and W=100 AMI/FNN selector. This validates pipeline mechanics and calibration,
  not the frozen market configuration.
- **Statistical limits:** 438 mean test rows per seed, modest event rates, and
  single-class folds/bootstrap non-finite replicates that are counted and
  excluded. In P1 the topology matching of volatility and AR(1) is approximate
  and excludes crash sessions; P1 lead time is a synthetic diagnostic only.
- **H2 and persistence images:** H2 is `secondary_only` with small-cloud
  oracles only; persistence images are secondary/exploratory only. Neither is
  in the primary decision block.
- **GARCH(1,1) deferred:** no `arch` dependency was added, no GARCH column or
  feature was emitted and no GARCH fit timing was measured. Revisiting requires
  dependency/portability review and change control.
- **Cao E1/E2 omitted:** the optional diagnostics were not implemented or
  computed.
- **Benchmark limits:** timings and memory are single-machine measurements
  with pinned packages; the extrapolation is topology extraction only;
  `ru_maxrss` is informational and excluded.
- **Hosted CI pending:** no repository remote is configured, so hosted GitHub
  Actions CI remains pending the initial remote push. Only local
  `bash scripts/check.sh` evidence is recorded. The Phase 1 calibration lab was
  run locally to produce the committed JSON artifact; JSON reports have no
  provenance block except `reports/data_quality.json`, and report timestamps
  are informational.

## 8. Reproduction commands

```bash
# Environment
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
python -m pip check

# Local quality gate and test suites
bash scripts/check.sh
python -m pytest -q
python -m pytest -q -m "not integration"

# Synthetic calibration lab and negative controls (writes reports/phase1_lab.json)
python scripts/run_phase1_lab.py

# Topology benchmark and H2 decision (writes reports/phase1_benchmark.json)
python scripts/benchmark_topology.py

# Feature schema export (canonical schema contract)
python -c "from tda_engine.features.topological import export_feature_schema; export_feature_schema('reports/phase1_feature_schema.json')"
```

`scripts/run_phase1_lab.py` does not generate this report; the report is
authored from the committed artifacts.

## 9. Role sign-offs

| Role | Verdict | Date | Evidence / scope |
|---|---|---|---|
| TDA Architect | APPROVED | 2026-12-26 | Reviewed diagram conventions and truncation caps, closed-form landscape/Betti/entropy oracles, oracle matrix coverage in docs/TESTING.md, causal Takens embedding and AMI/FNN diagnostics, null/planted N0/N1/P1/P2 design and controls, H2 secondary_only decision, persistence images exploratory-only tier, deferred GARCH and omitted Cao E1/E2. Mathematical validity accepted for synthetic validation only; no market transfer claimed; hosted CI not yet executed on the initial remote push. |
| Quant Developer | APPROVED | 2026-12-26 | Reviewed module architecture, determinism and fixed-seed reproducibility, causal window/selection isolation, leakage controls, benchmark runtime/memory methodology with isolated warmed subprocess probes, strict-JSON artifact contracts, and test coverage. Implementation accepted with no open leakage or correctness defect; scope limited to P1.8 docs/tests/report, frozen code/config/JSONs unchanged; hosted CI not yet executed. |
| Financial Validator | APPROVED | 2026-12-26 | Independent audit verified baseline/CSD contract fidelity against ANALYSIS_PLAN (seven frozen causal columns), metrics/bootstrap/purged walk-forward and lead/lag evaluation harness fitness for future market evaluation (not market validation), and report/JSON consistency. Disclosed limitations accepted: synthetic validation only; no market TDA feature computed or interpreted; lab short-series splitter exception (N=720, `train_years=1`, `test_months=3`, `embargo_days=5`, `horizon_days=20`, `min_train_days=100`, `purge_days=25`, window 22, `d=2`, `tau=1`, normalization minimum periods 10); zero-event/effective-denominator and mixed P2 diagnostic values disclosed; GARCH(1,1) deferred; Cao E1/E2 omitted; H2 `secondary_only`; persistence images secondary/exploratory; hosted GitHub Actions CI pending the initial remote push. Approved for synthetic validation scope only; Phase 2 has not started. |
