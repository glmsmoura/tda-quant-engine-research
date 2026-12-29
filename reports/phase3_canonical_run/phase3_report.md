# Phase 3 Walk-Forward Evaluation Report

## Executive decision

**H1 decision: `REJECTED`.** H1 is not supported under the pre-registered conjunctive §9 rule.

The primary thesis H1 is that adding the frozen primary TDA features (`h1_landscape_l2_norm_z`, `h1_wasserstein2_prev_z`) to the baseline `B` improves out-of-sample crash early-warning under the frozen purged walk-forward protocol.

Decision reasons:

- G5 not established: operational criteria were not pre-registered
- Delta_PR_AUC <= 0 or non-finite
- 95% bootstrap CI lower bound <= 0
- incremental gain did not persist against B_vol and secondary tree

## Snapshot and frozen inputs

- Analysis plan version: `1.0.2`
- Manifest check OK: `True`
- Snapshot verified: `True`
- Generated at: `2026-12-29T17:52:31+00:00`
- Git commit at run: `bc3894f5809700e55c6a7ff12cb8bac06761ea4a`

| Frozen input | SHA-256 |
|---|---|
| `market_features` | `2efff028b930f04b104768f79e4e287edfebbdc057335a45b1fb994369dfaebf` |
| `earnings_features` | `a438e7221a8ca2c486f2e39304ffe6ffd7a400de5ba8ba181695460484e7a3fd` |
| `fold_parameters` | `54b32a316c66793eda90331e43b4d06799799375156ebf47010ed1ea5dfbde80` |
| `audit` | `1112f465d1884e5a2d8c428fc48c6eb097213846744b2c43d3b5daa3cdd4ec1c` |
| `market_data` | `2c73023cb27db0e642e8d8fcf7697a306fa51f97cd9badb809bdeef07d8e72e3` |
| `prices_clean` | `a3bfbc34e5326111c42bf084eb8d5421e7719671fd444fc80d3867d07a481e5b` |
| `earnings_clean_parquet` | `9ad915167e2b637e9681ff0def7b4d6d2fc482c197e8eb900a524da491599054` |
| `labels_parquet` | `13434bc009deaad715db61f468fa87eefe56f822c25af62c8b7a2df8773cd51e` |
| `parameters` | `bd08bfc6e54ffe6ee2d8cdb55a38671c8c50ed6b906f682a1c6f915b6987fda0` |
| `paths` | `ae991b940d8e7b9750b63c50fe4954b21c9f186ac54edecc596b9b2496d3471e` |
| `feature_schema` | `bbc92e9902b6a6a8c179a0135350bc62b6a5b6723859d640577bf28da46f47c9` |
| `episodes` | `97f5918b0dd76be9a992abec42706f9b7fccc4182904a3678ee163d54566f745` |
| `analysis_plan` | `3a1a10234f3a479171c193d612b1dd686d367eb1ea18afac881d78268e2c75f8` |
| `phase2_snapshot` | `26260bcda682b32e59703bd2cb8a9f1ee5409caffeacd6e5386256373908e7c9` |
| `phase2_feature_manifest` | `b87ad4837af4a18d33ce37054299dec90ef6725e3e7349686433a8036ad1a2a9` |

| Artifact | Path | SHA-256 | Rows |
|---|---|---|---|
| `primary_predictions` | `runs/phase3_canonical_reproduction/data/processed/phase3/primary_predictions.csv` | `5441740a78c42d98883af99b6c04ed533394936cae80e264e16245a38426ab64` | 4752 |
| `fold_metrics` | `runs/phase3_canonical_reproduction/data/processed/phase3/fold_metrics.csv` | `9a3671d47aad72215d77b1640d6a6217cff3e706b2282bc5545b45b8aaba4689` | 38 |
| `fold_deltas` | `runs/phase3_canonical_reproduction/data/processed/phase3/fold_deltas.csv` | `badff920123380d625974be12fc9e9d0c33b39aaae693f06797b9df74ce179e2` | 38 |
| `primary_metrics` | `runs/phase3_canonical_reproduction/data/processed/phase3/primary_metrics.json` | `8f786ed4afc073abdfc9509ffd5ff55bca75111db68368265a6e7a75d92a6018` | 380 |
| `controls` | `runs/phase3_canonical_reproduction/data/processed/phase3/controls.json` | `2d81d1829ad30915579326374eb62ea025f0ea03c1bd464628ae99de1ed14ce8` | 588 |
| `episode_diagnostics` | `runs/phase3_canonical_reproduction/data/processed/phase3/episode_diagnostics.csv` | `2cf862214bc34616ac313df032c2331d317a6407b7954c1ea4cdcd4e4b2acdf1` | 12 |
| `episode_feature_timing` | `runs/phase3_canonical_reproduction/data/processed/phase3/episode_feature_timing.csv` | `2357d4eace842695b26530f11acc484a0bc575194c7c2f7aca21b1e31cc77f63` | 24 |
| `episode_alarm_thresholds` | `runs/phase3_canonical_reproduction/data/processed/phase3/episode_alarm_thresholds.csv` | `07b04802af988b4b70463e0e078a530a2dc1dc712cf482dda89b11c9c509594c` | 38 |
| `sensitivities` | `runs/phase3_canonical_reproduction/data/processed/phase3/sensitivities.json` | `bbfd48a04059fe9b10fe3c975e83c70a7655ad6ef9611c196358123540d86452` | 183 |

## Design and counts

- Primary model: `logistic`; secondary model: `tree`.
- Baseline columns `B`: `rv20, rv60, vix_log, corr_mean_60, corr_eig1_60, csd_ar1_60, csd_var_60`.
- Primary TDA columns: `h1_landscape_l2_norm_z, h1_wasserstein2_prev_z`.
- Walk-forward: train_years=5, test_months=6, embargo_days=20, horizon_days=20, expanding=True, min_train_days=252.
- Paired moving-block bootstrap: block_length=60, n_replicates=5000, seed=20261219, alpha=0.05.

- Dates: 6030; folds: 38; locked test rows: 4772; pre-first-test rows excluded: 1258.
- Locked rows with valid labels: 4752; missing labels: 20; events: 486; event rate: 0.1023.
- Zero-event/single-class folds: [3, 6, 10, 11, 12, 14, 16, 17, 18, 19, 22, 23, 26, 31, 35]; eligible folds: [0, 1, 2, 4, 5, 7, 8, 9, 13, 15, 20, 21, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37].

## Primary result and §9 decision gates

- PR-AUC `B`: 0.1787; PR-AUC `B + T_primary`: 0.1670; Delta_PR_AUC: -0.0116; relative improvement: -0.0650.
- Paired bootstrap 95% CI for Delta_PR_AUC: [-0.0286, -0.0002], valid replicates: 5000/5000.
- Positive/eligible folds: 12/23; required positive folds: 16; negative: 11; tied or missing: 0.

| Gate | Criterion | Outcome |
|---|---|---|
| G1 | Delta_PR_AUC >= 0.01 and relative improvement >= 10% | FAIL (delta=-0.0116, relative=-0.0650) |
| G2 | 95% paired bootstrap CI lower bound > 0 | FAIL (ci_low=-0.0286, n_valid=5000) |
| G3 | Delta_PR_AUC > 0 in at least 2/3 of eligible folds | FAIL (positive=12/23) |
| G4 | Gain persists against B_vol and the secondary tree model | FAIL (B_vol delta=-0.0382, tree delta=-0.0041) |
| G5 | No leakage evidence under pre-registered operational criteria | NOT_ESTABLISHED (g5=false; descriptive controls all_passed=True) |
| All | Conjunctive §9 rule | FAIL |
- G5 operational thresholds: operational criteria were not pre-registered; G5 is `NOT_ESTABLISHED` and `g5=false`. The negative-control results remain descriptive and do not establish this gate.
- Current G5 adjudication: `G5_STATUS=NOT_ESTABLISHED`, `g5=false`; legacy `g5=true` values without pre-registration are not accepted.

## Secondary metrics (pooled out-of-sample)

| Metric | B | B + T_primary |
|---|---|---|
| `average_precision` | 0.1787 | 0.1670 |
| `roc_auc` | 0.5341 | 0.4990 |
| `brier_score` | 0.1120 | 0.1154 |
| `log_loss` | 0.4329 | 0.4538 |
| `calibration_intercept` | -2.0848 | -2.1714 |
| `calibration_slope` | 0.0372 | 0.0003 |
| `lift_top_decile` | 1.3968 | 1.3352 |
| `lift_top_5pct` | 2.3007 | 2.0542 |
| `recall_at_fpr_10pct` | 0.1420 | 0.1358 |
| `precision_at_0_5` | 0.1966 | 0.2007 |
| `recall_at_0_5` | 0.1173 | 0.1111 |
| `fpr_at_0_5` | 0.0546 | 0.0504 |
| `accuracy_at_0_5` | 0.8607 | 0.8638 |
| `tp` | 57.0000 | 54.0000 |
| `fp` | 233.0000 | 215.0000 |
| `tn` | 4033.0000 | 4051.0000 |
| `fn` | 429.0000 | 432.0000 |
- ROC-AUC delta: -0.0351; paired bootstrap 95% CI: [-0.0847, 0.0051].

### Persistence checks

- `B_vol`: PR-AUC B=0.2494, B+T=0.2112, delta=-0.0382, relative=-0.1533, ROC delta=-0.0923.
- `tree`: PR-AUC B=0.1075, B+T=0.1034, delta=-0.0041, relative=-0.0385, ROC delta=-0.0167.

## Negative controls and leakage checks

### Shuffled k-fold: pass=yes
- n_splits=5, seed=0, same_rows=yes; shuffled B AP/ROC=0.2729/0.7295; shuffled B+T AP/ROC=0.2751/0.7320; purged B+T AP/ROC=0.1670/0.4990.

### Block label permutation: pass=yes
- seeds=[20262219, 20262220, 20262221, 20262222, 20262223, 20262224, 20262225, 20262226, 20262227, 20262228, 20262229, 20262230, 20262231, 20262232, 20262233, 20262234, 20262235, 20262236, 20262237, 20262238], block_length=60, train_only=True, per_fold_seed=seed + fold_id; runs=20; mean Delta_PR_AUC=0.0031, mean |Delta_PR_AUC|=0.0093, mean PR-AUC B/T=0.1013/0.1044, mean ROC-AUC B/T=0.3980/0.3985.

### Surrogate controls: pass=yes
- methods=['phase_randomized', 'iaaft', 'moving_block_bootstrap', 'garch_t'], block_length=60, scope=TDA-on-surrogate-returns; real baseline and labels; runs=12; global mean Delta_PR_AUC=0.0004, max method mean Delta_PR_AUC=0.0030.

| Surrogate method | Runs | Mean Delta_PR_AUC |
|---|---|---|
| `phase_randomized` | 3 | 0.0002 |
| `iaaft` | 3 | 0.0030 |
| `moving_block_bootstrap` | 3 | 0.0006 |
| `garch_t` | 3 | -0.0023 |

- Causality test suite: passed=yes (returncode=0); real TDA parity: passed=yes (max_abs_diff=0.0000).

Leakage checks summary:

- `verification_passed`: yes
- `shuffled_control_passed`: yes
- `permutation_control_passed`: yes
- `surrogate_control_passed`: yes
- `causality_suite_passed`: yes
- `real_tda_parity_passed`: yes
- `all_passed`: yes

## Episode diagnostics

- Episodes analyzed: 12.
- Detected counts by rule: `{'B_top10': 6, 'B_top5': 4, 'B_T_top10': 7, 'B_T_top5': 5, 'feature_landscape_p90': 4, 'feature_wasserstein_p90': 10}`.
- Missed episode ids by rule: `{'B_top10': [1, 2, 5, 6, 7, 8], 'B_top5': [1, 2, 5, 6, 7, 8, 10, 12], 'B_T_top10': [1, 2, 5, 6, 8], 'B_T_top5': [1, 2, 5, 6, 8, 10, 12], 'feature_landscape_p90': [1, 2, 3, 6, 9, 10, 11, 12], 'feature_wasserstein_p90': [1, 2]}`.

| episode_id | name | shock_type | peak_date | trough_date | recovery_date | recovery_status | drawdown | window_start_date | window_end_date | scored_rows | events | events_in_search_window | detected_B_top10 | first_alarm_B_top10 | lead_to_peak_B_top10 | lead_to_trough_B_top10 | detected_B_top5 | first_alarm_B_top5 | lead_to_peak_B_top5 | lead_to_trough_B_top5 | detected_B_T_top10 | first_alarm_B_T_top10 | lead_to_peak_B_T_top10 | lead_to_trough_B_T_top10 | detected_B_T_top5 | first_alarm_B_T_top5 | lead_to_peak_B_T_top5 | lead_to_trough_B_T_top5 | detected_feature_landscape_p90 | first_alarm_feature_landscape_p90 | lead_to_peak_feature_landscape_p90 | lead_to_trough_feature_landscape_p90 | detected_feature_wasserstein_p90 | first_alarm_feature_wasserstein_p90 | lead_to_peak_feature_wasserstein_p90 | lead_to_trough_feature_wasserstein_p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Additional drawdown 2003-01 | Additional (deterministic rule) | 2003-01-14 | 2003-03-11 | 2003-05-06 | recovered | -0.14053409661238037 | 2003-01-02 | 2003-03-11 | 0 | 0 | 0 | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a |
| 2 | Global Financial Crisis | Endogenous (credit/leverage unwind) | 2007-10-09 | 2009-03-09 | 2009-10-12 | recovered | -0.5677538774277282 | 2006-10-06 | 2009-03-09 | 298 | 137 | 137 | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a |
| 3 | Flash crash / recovery | Mixed / event-driven | 2010-04-23 | 2010-07-02 | 2010-11-04 | recovered | -0.15994677274011782 | 2009-04-23 | 2010-07-02 | 302 | 20 | 35 | yes | 2009-04-23 | 252.0 | 301.0 | yes | 2009-04-23 | 252.0 | 301.0 | yes | 2009-04-23 | 252.0 | 301.0 | yes | 2009-04-23 | 252.0 | 301.0 | no | n/a | n/a | n/a | yes | 2009-04-30 | 247.0 | 296.0 |
| 4 | Euro debt / US downgrade | Exogenous-ish policy shock | 2011-04-29 | 2011-10-03 | 2012-02-24 | recovered | -0.19388242072358453 | 2010-04-30 | 2011-10-03 | 361 | 28 | 45 | yes | 2010-05-27 | 233.0 | 341.0 | yes | 2010-06-02 | 230.0 | 338.0 | yes | 2010-05-28 | 232.0 | 340.0 | yes | 2010-07-06 | 207.0 | 315.0 | yes | 2010-08-23 | 173.0 | 281.0 | yes | 2010-06-16 | 220.0 | 328.0 |
| 5 | China devaluation selloff | Exogenous-ish | 2015-05-21 | 2016-02-11 | 2016-07-08 | recovered | -0.14160750444640424 | 2014-05-21 | 2016-02-11 | 436 | 33 | 35 | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | yes | 2015-01-05 | 95.0 | 278.0 | yes | 2014-10-17 | 148.0 | 331.0 |
| 6 | Additional drawdown 2018-01 | Additional (deterministic rule) | 2018-01-26 | 2018-02-08 | 2018-08-24 | recovered | -0.10159530548956275 | 2017-01-26 | 2018-02-08 | 262 | 5 | 14 | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | yes | 2017-12-08 | 32.0 | 41.0 |
| 7 | Q4 2018 selloff | Mixed (trade/Fed) | 2018-09-20 | 2018-12-24 | 2019-04-23 | recovered | -0.19778210435681998 | 2017-09-20 | 2018-12-24 | 318 | 28 | 44 | no | n/a | n/a | n/a | no | n/a | n/a | n/a | yes | 2018-04-06 | 116.0 | 181.0 | yes | 2018-04-18 | 108.0 | 173.0 | yes | 2018-03-09 | 135.0 | 200.0 | yes | 2017-12-08 | 196.0 | 261.0 |
| 8 | COVID-19 crash | Exogenous | 2020-02-19 | 2020-03-23 | 2020-08-18 | recovered | -0.3392496000265327 | 2019-02-19 | 2020-03-23 | 276 | 20 | 34 | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | no | n/a | n/a | n/a | yes | 2019-02-19 | 252.0 | 275.0 | yes | 2019-02-21 | 250.0 | 273.0 |
| 9 | 2022 inflation/Fed bear | Endogenous macro regime | 2022-01-03 | 2022-10-12 | 2023-06-12 | recovered | -0.2542509661923039 | 2021-01-04 | 2022-10-12 | 448 | 78 | 83 | yes | 2021-01-04 | 252.0 | 447.0 | yes | 2021-01-04 | 252.0 | 447.0 | yes | 2021-01-04 | 252.0 | 447.0 | yes | 2021-01-04 | 252.0 | 447.0 | no | n/a | n/a | n/a | yes | 2021-01-21 | 240.0 | 435.0 |
| 10 | Additional drawdown 2023-07 | Additional (deterministic rule) | 2023-07-31 | 2023-10-27 | 2023-12-01 | recovered | -0.10276617093291363 | 2022-07-28 | 2023-10-27 | 316 | 0 | 32 | yes | 2022-08-02 | 249.0 | 312.0 | no | n/a | n/a | n/a | yes | 2022-07-29 | 251.0 | 314.0 | no | n/a | n/a | n/a | no | n/a | n/a | n/a | yes | 2022-07-29 | 251.0 | 314.0 |
| 11 | 2025 tariff shock | Exogenous | 2025-02-19 | 2025-04-08 | 2025-06-27 | recovered | -0.1890220618428401 | 2024-02-15 | 2025-04-08 | 287 | 27 | 40 | yes | 2024-08-05 | 135.0 | 169.0 | yes | 2024-08-05 | 135.0 | 169.0 | yes | 2024-08-05 | 135.0 | 169.0 | yes | 2024-08-05 | 135.0 | 169.0 | no | n/a | n/a | n/a | yes | 2024-05-10 | 193.0 | 227.0 |
| 12 | Additional drawdown 2026-10 | Additional (deterministic rule) | 2026-10-06 | 2026-12-15 | n/a | unrecovered | -0.11836276754463781 | 2025-10-03 | 2026-12-15 | 285 | 15 | 19 | yes | 2025-11-20 | 218.0 | 267.0 | no | n/a | n/a | n/a | yes | 2025-11-20 | 218.0 | 267.0 | no | n/a | n/a | n/a | no | n/a | n/a | n/a | yes | 2026-03-03 | 150.0 | 199.0 |

## Sensitivities (exploratory only)

- Scope: `exploratory_only_not_used_for_primary_decision`.

| Label variant | Horizon | Threshold | Rows | Events | Delta PR-AUC | Positive/eligible |
|---|---|---|---|---|---|---|
| `H10_delta0.05` | 10 | 0.05 | 4762 | 431 | -0.0182 | 16/27 |
| `H10_delta0.07` | 10 | 0.07 | 4762 | 208 | -0.0104 | 8/14 |
| `H10_delta0.10` | 10 | 0.1 | 4762 | 108 | 0.0016 | 6/10 |
| `H20_delta0.05` | 20 | 0.05 | 4752 | 839 | -0.0398 | 16/33 |
| `H20_delta0.10` | 20 | 0.1 | 4752 | 219 | -0.0118 | 8/13 |

- Raw versus causally normalized TDA: rows=4752, Delta_PR_AUC=-0.0045, B/T PR-AUC=0.1789/0.1744.

| Walk-forward variant | Expanding | Embargo | Folds | Delta PR-AUC | Positive/eligible |
|---|---|---|---|---|---|
| `rolling_embargo20` | no | 20 | 38 | -0.0101 | 12/23 |
| `expanding_embargo40` | yes | 40 | 38 | -0.0065 | 11/23 |
| `rolling_embargo40` | no | 40 | 38 | -0.0073 | 11/23 |

Omitted sensitivities:

- `window_50_150_stride_5_10_embedding_variants`: requires recomputing frozen TDA features and frozen embedding selection; Phase 3 must reuse frozen Phase 2 artifacts without regenerating features
- `landscape_p_entropy_betti_descriptors_persistence_images`: secondary/exploratory vectorizations are not present in the frozen primary feature table and persistence images were never promoted past Phase 1
- `gradient_boosting_random_forest_calibrated_linear_models`: not frozen in the primary artifacts; only the pre-specified secondary tree model is evaluated and no hyperparameter search is allowed
- `correlation_network_tda_and_earnings_conditioned_splits`: requires new cross-sectional/earnings feature construction outside the frozen Phase 2 primary inputs
- `data_snapshot_refresh`: the data snapshot is frozen for Phase 3; no refresh is permitted

## Limitations

- Survivorship: the equity panel consists of current index constituents and survivorship bias cannot be excluded from the frozen data snapshot.
- Limited number of episodes: the episode table contains few independent crash episodes, so episode-level diagnostics have low statistical power.
- Exogenous shocks: some drawdown episodes are driven by exogenous shocks whose onset may not be visible in market-derived features or TDA topology.
- Normalization discontinuities: expanding rolling normalization windows can introduce discontinuities or warm-up effects across folds.
- Surrogate scope: the surrogate controls replace only the TDA block from surrogate index returns while keeping real baseline features and labels; they are a TDA-on-surrogate control rather than a full correlation-matrix simulation.
- Few zero-event folds: 15 of 38 locked folds have zero events, leaving 23 eligible folds for fold-sign criteria and widening uncertainty.

## Reproduction

- Primary command: `python scripts/run_phase3_evaluation.py --output-dir runs/phase3_canonical_reproduction`
- Verify frozen inputs only: `python scripts/run_phase3_evaluation.py --verify-only`
- Data manifest check: `.venv/bin/python scripts/make_data_manifest.py --check`
- Quality gate: `bash scripts/check.sh`
- Fixed seeds: bootstrap=20261219; permutation seeds=20262219..20262238 with per-fold seed+fold_id; surrogate seeds per method grid fixed pre-run.

**Final decision for H1: `REJECTED`.**
