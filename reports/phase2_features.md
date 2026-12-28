# Phase 2 — Market Feature Generation, Freeze and Audit

Status: Phase 2 feature generation complete locally; market and exploratory
earnings feature tables are frozen from the Phase 2 snapshot. **No market
predictive evaluation was performed**; Phase 3 has not started.

This report documents the generated market baseline and primary topological
features, the exploratory earnings extensions, the fold-locked embedding
selection, the warm-up/missingness audit and the artifact checksums. It contains
no predictive model, no market PR-AUC/ROC-AUC/lift/Brier metric, no bootstrap
evaluation, no episode lead time and no backtest.

**Revision note (2026-12-28, change control):** the TDA Architect review found
that `earnings_pre_effective_1d` counted post-close (`after_close`)
announcements dated at the same session, so a record announced after the close
of `t` affected row `t` although its effective session is `t+1` (the first
session of the frozen label window). The exploratory earnings table, audit and
manifest were regenerated with the strict known-by-close rule, and the market
table gained an explicit `is_locked_test_row` flag so pre-first-test rows can
no longer be mistaken for locked test observations. The primary `B +
T_primary` features and fold parameters are unchanged.

**Revision note 2 (2026-12-28, change control):** the `revisor` audit found
stale manifest `earnings_exploratory` metadata (`pre_window_sessions` and an
old `announcement_date <= t` wording), missing defensive validation rejecting
`announcement_date > effective_date`, and an integration test that skipped all
tracked-artifact checks when the Git-ignored parquet files were absent. The
manifest metadata and builder validation were corrected (outputs byte-identical)
and the integration test now always verifies tracked manifest/audit/fold
artifacts and verifies parquet contents only when the local processed outputs
are present. The `revisor` A1 finding (drawdown episode "running peak"
definition in `ANALYSIS_PLAN §7.1`) was closed by explicit change control:
entry 2026-12-28 version 1.0.2 in `ANALYSIS_PLAN §12` formalizes the
252-session rolling peak window used since P2.0; snapshot/episode hashes and
all feature outputs are unchanged.

## 1. Snapshot and frozen inputs

The Phase 2 snapshot was committed in `reports/phase2_snapshot.json` before any
market TDA computation. It records the manifest checksum, frozen input files,
config and schema hashes, protocol version, environment and UTC timestamp.

| Item | Value |
|---|---|
| Snapshot version | `1.0.0` |
| Protocol version | `1.0.1` |
| Model/feature schema | `1.1.0` (`reports/phase1_feature_schema.json`) |
| Snapshot generated at | `2026-12-27T03:05:49+00:00` |
| Snapshot code baseline commit | `8b956b92f99c4b52bf47bd745c50f5de3e924d95` |
| `reports/phase2_snapshot.json` SHA-256 | `26260bcda682b32e59703bd2cb8a9f1ee5409caffeacd6e5386256373908e7c9` |
| `data/manifest.json` SHA-256 | `8a5e7a9570755a94c3cca38dd986c21067a881f36b996a53ff0342758ca54e4f` |
| `config/parameters.yaml` SHA-256 | `bd08bfc6e54ffe6ee2d8cdb55a38671c8c50ed6b906f682a1c6f915b6987fda0` |
| `config/paths.yaml` SHA-256 | `ae991b940d8e7b9750b63c50fe4954b21c9f186ac54edecc596b9b2496d3471e` |
| `reports/phase1_feature_schema.json` SHA-256 | `bbc92e9902b6a6a8c179a0135350bc62b6a5b6723859d640577bf28da46f47c9` |
| `reports/phase2_episodes.csv` SHA-256 | `97f5918b0dd76be9a992abec42706f9b7fccc4182904a3678ee163d54566f745` |

Frozen input files verified against the snapshot before feature construction:

| Input | Path | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| Market series (`^GSPC`, `^VIX`) | `data/external/market_data.parquet` | 12,063 | 8 | `2c73023cb27db0e642e8d8fcf7697a306fa51f97cd9badb809bdeef07d8e72e3` |
| Clean Quant500 panel | `data/processed/prices_clean.parquet` | 3,119,743 | 10 | `a3bfbc34e5326111c42bf084eb8d5421e7719671fd444fc80d3867d07a481e5b` |
| Clean earnings | `data/processed/earnings_clean.parquet` | 64,754 | 20 | `9ad915167e2b637e9681ff0def7b4d6d2fc482c197e8eb900a524da491599054` |
| Labels (reference; not used in feature build) | `data/processed/labels.parquet` | 6,030 | 5 | `13434bc009deaad715db61f468fa87eefe56f822c25af62c8b7a2df8773cd51e` |

No data fetch or refresh was performed; the snapshot is the frozen Phase 2
dataset (6,030 `^GSPC` sessions from 2003-01-02 to 2026-12-18, 583 Quant500
panel tickers and `^VIX` aligned to the `^GSPC` calendar).

The Phase 2 drawdown episode table `reports/phase2_episodes.csv` contains the
12 deterministic peak-to-trough episodes at the `>=10%` threshold on `^GSPC`
(rolling 252-session peak, deduplicated by recovery; formalized in
`ANALYSIS_PLAN` change log 1.0.2, while the frozen snapshot/config
`protocol_version` remains `1.0.1`): the eight `ANALYSIS_PLAN` §7.1
provisional events confirmed in the snapshot plus four additional episodes
through the snapshot end.

## 2. Methods

### 2.1 Alignment and baseline block `B`

`^GSPC` adjusted closes are converted to daily log returns
`log(P_t / P_{t-1})` (first session `NaN`). `^VIX` is aligned to the `^GSPC`
calendar and the panel is pivoted to a wide `date x ticker` adjusted-close
frame (583 tickers). The frozen `BaselineFeatureBuilder` produces the seven
baseline columns in the frozen Phase 1 order with the frozen causal VIX
forward-fill rule and no backfill beyond that rule:

`rv20`, `rv60`, `vix_log`, `corr_mean_60`, `corr_eig1_60`, `csd_ar1_60`,
`csd_var_60`.

### 2.2 Primary TDA block `T_primary`

The frozen Phase 1 contract (`1.1.0`) is used: window `100` trading sessions,
daily stride `1`, homology dimensions `{0, 1}`, primary H1 columns:

`h1_landscape_l2_norm`, `h1_landscape_l2_norm_z`,
`h1_wasserstein2_prev`, `h1_wasserstein2_prev_z`.

Naming, order and aliases (`h1_homological_derivative` →
`h1_wasserstein2_prev`, `h1_homological_derivative_z` →
`h1_wasserstein2_prev_z`) are preserved from the frozen schema. The lightweight
extractor is tested to be bit-identical to `extract_topological_features` on
the primary tier for the same fixed `(d, tau)`.

Embedding parameters `(d, tau)` are **not** hard-coded. For each walk-forward
fold, AMI/FNN selection runs only on that fold's finite training return rows
inside `3 <= d <= 5` and `1 <= tau <= 20`; the selected pair is locked for the
fold's test rows. No test row contributes to selection. The 38 folds select
four distinct pairs: `(4, 2)`, `(4, 3)`, `(5, 3)` and `(5, 4)`, with no
dimension or delay fallback. The parameter table is
`reports/phase2_fold_parameters.csv`. In that table `train_rows` is the fold's
training index length (`fold.n_train`); AMI/FNN consumes finite log returns,
which is one row fewer because the first log return is undefined. All folds
stay inside the frozen `dim_range`; 31/38 selected the grid ceiling `d=5`
(legitimate FNN threshold passes, never a fallback), and sensitivity to a
wider dimension grid is future work outside the frozen protocol.

Rows before the first locked test fold (the first 1,258 sessions) are populated
with the fold-0 locked parameters so the exported table is complete; they are
flagged `is_locked_test_row = false` and excluded from per-fold audit counts,
which filter on `is_locked_test_row` inside each fold's test window. The first
locked test fold starts 2008-01-02 after the 5-year minimum training window,
purge and embargo.

Causal normalization uses a trailing robust z-score over 252 sessions with
`normalization_min_periods = 60` (median/IQR with mean/std fallback), computed
causally for each raw primary series at daily stride. Normalization is applied
per extracted `(d, tau)` series: each row's z-score uses the trailing history
produced under the `(d, tau)` locked for its own regime, so different parameter
regimes are never mixed in one normalization window (this can create a
distribution shift at parameter-change boundaries, observed around the four
switches in 2008–2012). Features at `t` use data `<= t`; labels (not used here)
start at `t+1` per the frozen protocol.

### 2.3 Walk-forward folds

Frozen `WalkForwardSplit` settings: `train_years=5`, `test_months=6`,
`embargo_days=20`, `horizon_days=20`, `expanding=True`,
`min_train_days=252` (40-session purge/embargo). The snapshot yields 38 folds
covering 2008-01-02 to 2026-12-18; total locked test rows = 4,772. The frozen
fold parameters used are also recorded in the output manifest.

## 3. Per-fold locked embedding parameters

| Fold | Train rows | Test start | Test end | Test rows | d | tau | Fallback |
|---:|---:|---|---|---:|---:|---:|---|
| 0 | 1218 | 2008-01-02 | 2008-07-01 | 126 | 4 | 2 | no |
| 1 | 1344 | 2008-07-02 | 2008-12-31 | 127 | 4 | 3 | no |
| 2 | 1471 | 2009-01-02 | 2009-07-01 | 125 | 4 | 3 | no |
| 3 | 1596 | 2009-07-02 | 2009-12-31 | 127 | 4 | 3 | no |
| 4 | 1723 | 2010-01-04 | 2010-07-02 | 126 | 5 | 4 | no |
| 5 | 1849 | 2010-07-06 | 2011-01-05 | 129 | 5 | 4 | no |
| 6 | 1978 | 2011-01-06 | 2011-07-05 | 124 | 4 | 3 | no |
| 7 | 2102 | 2011-07-06 | 2012-01-05 | 128 | 4 | 3 | no |
| 8 | 2230 | 2012-01-06 | 2012-07-05 | 125 | 4 | 3 | no |
| 9 | 2355 | 2012-07-06 | 2013-01-04 | 125 | 5 | 3 | no |
| 10 | 2480 | 2013-01-07 | 2013-07-05 | 125 | 5 | 3 | no |
| 11 | 2605 | 2013-07-08 | 2014-01-07 | 128 | 5 | 3 | no |
| 12 | 2733 | 2014-01-08 | 2014-07-07 | 124 | 5 | 3 | no |
| 13 | 2857 | 2014-07-08 | 2015-01-07 | 128 | 5 | 3 | no |
| 14 | 2985 | 2015-01-08 | 2015-07-07 | 124 | 5 | 3 | no |
| 15 | 3109 | 2015-07-08 | 2016-01-07 | 128 | 5 | 3 | no |
| 16 | 3237 | 2016-01-08 | 2016-07-07 | 125 | 5 | 3 | no |
| 17 | 3362 | 2016-07-08 | 2017-01-06 | 127 | 5 | 3 | no |
| 18 | 3489 | 2017-01-09 | 2017-07-07 | 125 | 5 | 3 | no |
| 19 | 3614 | 2017-07-10 | 2018-01-09 | 128 | 5 | 3 | no |
| 20 | 3742 | 2018-01-10 | 2018-07-09 | 124 | 5 | 3 | no |
| 21 | 3866 | 2018-07-10 | 2019-01-09 | 127 | 5 | 3 | no |
| 22 | 3993 | 2019-01-10 | 2019-07-09 | 124 | 5 | 3 | no |
| 23 | 4117 | 2019-07-10 | 2020-01-09 | 128 | 5 | 3 | no |
| 24 | 4245 | 2020-01-10 | 2020-07-09 | 125 | 5 | 3 | no |
| 25 | 4370 | 2020-07-10 | 2021-01-08 | 127 | 5 | 3 | no |
| 26 | 4497 | 2021-01-11 | 2021-07-09 | 125 | 5 | 3 | no |
| 27 | 4622 | 2021-07-12 | 2022-01-11 | 129 | 5 | 3 | no |
| 28 | 4751 | 2022-01-12 | 2022-07-11 | 123 | 5 | 3 | no |
| 29 | 4874 | 2022-07-12 | 2023-01-11 | 128 | 5 | 3 | no |
| 30 | 5002 | 2023-01-12 | 2023-07-11 | 123 | 5 | 3 | no |
| 31 | 5125 | 2023-07-12 | 2024-01-11 | 128 | 5 | 3 | no |
| 32 | 5253 | 2024-01-12 | 2024-07-11 | 124 | 5 | 3 | no |
| 33 | 5377 | 2024-07-12 | 2025-01-10 | 126 | 5 | 3 | no |
| 34 | 5503 | 2025-01-13 | 2025-07-11 | 124 | 5 | 3 | no |
| 35 | 5627 | 2025-07-14 | 2026-01-13 | 128 | 5 | 3 | no |
| 36 | 5755 | 2026-01-14 | 2026-07-13 | 123 | 5 | 3 | no |
| 37 | 5878 | 2026-07-14 | 2026-12-18 | 112 | 5 | 3 | no |

Distinct-pair counts across folds: `(4, 2)` × 1, `(4, 3)` × 6, `(5, 4)` × 2,
`(5, 3)` × 29. `dimension_fallback` and `delay_fallback` are false for all 38
folds.

## 4. Artifacts, row counts and manifests

Processed feature tables are written outside Git under
`data/processed/phase2/`; tracked reports and the manifest record their
checksums:

| Artifact | Path | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| Market features | `data/processed/phase2/market_features.parquet` | 6,030 | 19 | `2efff028b930f04b104768f79e4e287edfebbdc057335a45b1fb994369dfaebf` |
| Earnings features | `data/processed/phase2/earnings_features.parquet` | 6,030 | 13 | `a438e7221a8ca2c486f2e39304ffe6ffd7a400de5ba8ba181695460484e7a3fd` |
| Fold parameters | `reports/phase2_fold_parameters.csv` | 38 | 11 | `54b32a316c66793eda90331e43b4d06799799375156ebf47010ed1ea5dfbde80` |
| Audit | `reports/phase2_audit.json` | 2,259 lines | n/a | `1112f465d1884e5a2d8c428fc48c6eb097213846744b2c43d3b5daa3cdd4ec1c` |
| Feature manifest | `reports/phase2_feature_manifest.json` | n/a | n/a | recorded in the manifest's own output entry set |

Market table columns (19): `date`, the seven baseline columns, the four primary
TDA columns and seven metadata columns (`embedding_fold`, `embedding_dim`,
`embedding_delay`, `is_locked_test_row`, `mask_B`, `mask_T_primary`,
`mask_B_T_primary`).
Earnings table columns (13): `date`, seven base earnings columns, three
interaction columns and two row-mask columns. The output manifest records
schema/version (`1.1.0`), protocol (`1.0.1`), parameters, per-output rows,
columns, sizes, SHA-256 checksums, runtime, environment and the explicit
`evaluation_scope` flags (`predictive_evaluation_performed=false`,
`phase3_started=false`).

The Phase 2 manifest is `reports/phase2_feature_manifest.json` (manifest
version `1.0.0`); it embeds the Phase 2 snapshot and config/schema hashes and
is regenerated deterministically aside from its `generated_at`, `git_commit`
and runtime metadata. The two processed parquet tables, the fold-parameter CSV
and the audit JSON are fully content-deterministic: runtime measurements live
only in build stats and the manifest, never inside tracked artifacts, so
repeated full builds produce byte-identical files with identical SHA-256
checksums for those four artifacts.

## 5. Warm-up, missingness and mask audit

Overall table (all 6,030 sessions, including 1,258 pre-first-test rows):

| Column | Non-missing | Missing | First finite index | Leading warm-up loss |
|---|---:|---:|---:|---:|
| `rv20` | 6,010 | 20 | 20 | 20 |
| `rv60` | 5,970 | 60 | 60 | 60 |
| `vix_log` | 6,030 | 0 | 0 | 0 |
| `corr_mean_60` | 5,971 | 59 | 59 | 59 |
| `corr_eig1_60` | 5,971 | 59 | 59 | 59 |
| `csd_ar1_60` | 5,970 | 60 | 60 | 60 |
| `csd_var_60` | 5,970 | 60 | 60 | 60 |
| `h1_landscape_l2_norm` | 5,930 | 100 | 100 | 100 |
| `h1_landscape_l2_norm_z` | 5,871 | 159 | 159 | 159 |
| `h1_wasserstein2_prev` | 5,929 | 101 | 101 | 101 |
| `h1_wasserstein2_prev_z` | 5,870 | 160 | 160 | 160 |

Row-mask counts for `B` and `B + T_primary`:

| Mask | Rows true | Fraction of 6,030 | Definition |
|---|---:|---:|---|
| `mask_B` | 5,970 | 99.00% | all seven baseline columns finite |
| `mask_T_primary` | 5,870 | 97.35% | all four primary TDA columns finite |
| `mask_B_T_primary` | 5,870 | 97.35% | `mask_B & mask_T_primary` (equality verified) |

Per-fold audit of the 4,772 locked test rows (folds 0–37, filtered by
`is_locked_test_row` inside each fold's test window; the 1,258 pre-first-test
rows, although parameterized by fold 0, are flagged `is_locked_test_row =
false` and excluded) shows zero missing values for every baseline and primary
column, and every locked test row has `mask_B`, `mask_T_primary` and
`mask_B_T_primary` true. The leading warm-up losses above occur entirely in
the pre-first-test sessions. Overall mask compatibility
`mask_B_T_primary == mask_B & mask_T_primary` is `true`, and per-fold counts
sum to 4,772 rows (112–129 rows per fold). The audit file contains overall,
per-fold and per-column counts plus `first_finite_by_column`,
`leading_missing_by_column` and `locked_test_rows`.

## 6. Exploratory earnings-conditioned extensions

`ANALYSIS_PLAN` §5 specifies earnings-conditioned extensions as exploratory
only. They are exported in `earnings_features.parquet` with metadata
`tier="exploratory"` and `primary_test_allowed=false`, and must never enter the
primary `B + T_primary` test. The frozen primary test remains baseline plus
the four primary TDA columns.

Seven base columns use the 583 eligible Quant500 tickers and the frozen
`earnings_clean` calendar: trailing 1-, 5- and 20-session announcement counts
(`earnings_count_1d`, `earnings_count_5d`, `earnings_count_20d`), trailing
20-session density per eligible ticker (`earnings_density_20d`, denominator
583), an event-today indicator (`earnings_event_today`), a trailing 5-session
post-announcement indicator (`earnings_post_5d`) and a pre-effective indicator
(`earnings_pre_effective_1d`). Three pre-specified interactions multiply
`earnings_density_20d` by contemporaneous frozen baseline columns:
`earnings_density_20d_x_rv20`, `earnings_density_20d_x_vix_log`,
`earnings_density_20d_x_csd_ar1_60`.

Alignment and causality: announcement records are mapped by
`effective_date` to the first trading session at or after it; post-calendar
records are dropped (none in this snapshot). A session may use only records
known by its close: records dated before `t`, or dated `t` with a session
timing other than `after_close` (`before_open`, `during_session`, `unknown`);
post-close records dated `t` become known only from `t+1` onward. The
pre-effective indicator therefore counts only records already known by the
close of `t` whose effective session is later than `t`; `after_close` records
dated `t` never affect row `t` (their effective session is `t+1`, when they
are already effective). In this frozen snapshot the Phase 0 effective-date
mapping leaves no session where a known announcement is still pre-effective,
so `earnings_pre_effective_1d` is identically `0.0` (`pre_effective_announcements
= 0`); the column is retained for contract completeness. The builder records
64,754 input announcement rows, 50,666 eligible-ticker rows, 0 missing
effective dates, 0 rows dropped before/after calendar, first effective date
2003-04-28, last effective date 2026-12-16, and 50,666 counted effective
events. The earnings masks are `mask_earnings_base` (all seven base
columns finite, all 6,030 rows) and `mask_earnings_with_baseline` (also finite
interactions, 5,970 rows, implication `with_baseline => base` verified); all
4,772 locked test rows satisfy both. Future-poisoning, truncation, post-close
and non-session alignment tests cover the earnings builder.

## 7. Versions, runtime and reproduction

Environment recorded by the output manifest: Python `3.15.3`, numpy `2.5.5`,
pandas `3.1.2`, scipy `1.18.1`, scikit-learn `1.10.0`, pyarrow `27.0.0`,
ripser `0.7.1`, persim `0.4.3`.

Runtime recorded by the manifest: selection 2.64 s, extraction 47.01 s,
earnings 0.22 s, load 1.13 s, build 223.20 s, total 224.33 s on the local
machine (wall-clock timing; varies slightly across runs). Full rebuilds at
commits `d7357b0` and `1487a91` reproduced byte-identical market/earnings
feature tables, fold parameters and audit checksums; the manifest
`generated_at`, `git_commit` and `runtime` fields are the only run-specific
metadata.

Reproduction commands (from repository root, using the local virtualenv):

```bash
python scripts/make_data_manifest.py --check
python scripts/build_phase2_features.py
python -m pytest tests/test_phase2_artifacts.py tests/features/test_market.py \
  tests/features/test_earnings_exploratory.py tests/test_phase2_features.py -q
python -m pytest -q
bash scripts/check.sh
git diff --check
```

`python scripts/freeze_phase2_snapshot.py` regenerates the snapshot only with
explicit change control; it must not be run to refresh data. Snapshot
verification fails on any manifest, config, schema, input-file or episode hash
drift before feature construction.

## 8. Limitations and scope statement

- **No market predictive evaluation was performed.** No market model was
  trained, no PR-AUC/ROC-AUC/lift/Brier/calibration/bootstrap metric was
  computed, no detection lead time was evaluated and no backtest was run.
  Phase 3 remains entirely unstarted.
- The 1,258 pre-first-test sessions use fold-0 parameters for table
  completeness only; they carry `is_locked_test_row = false` and are not
  locked out-of-sample rows. All reported locked-test audits cover the 4,772
  rows in the 38 test folds.
- `earnings_pre_effective_1d` is identically zero on this snapshot because the
  frozen Phase 0 effective-date mapping makes announcements effective at the
  first session at or after their announcement (or the next session for
  post-close filings); it is retained as a causally correct exploratory column
  but carries no cross-sectional variation here.
- H2 remains `secondary_only` and is not generated; persistence images remain
  exploratory/secondary and are not part of the primary block; GARCH(1,1) is
  deferred; Cao E1/E2 diagnostics remain omitted. Only the frozen primary TDA
  block and frozen seven-column baseline are exported.
- Earnings features are exploratory feature-engineering controls only, inherit
  the Phase 0 effective-date alignment and Quant500 ticker coverage, and never
  enter the primary test.
- The snapshot ends 2026-12-18 and no data refresh was performed. Quant500
  survivorship, limited effective episode count, exogenous shocks and Phase 0
  data caveats remain limitations for Phase 3.
- Runtime reflects the local machine and library versions recorded in the
  manifest; only deterministic output hashes, not timing, are part of the
  frozen contract.
- Process note: after an initial provider free-usage limit, the `arquiteto`
  TDA review and independent `revisor` audit completed. Findings were resolved
  in commits `d7357b0`, `1487a91`, `63ab939`, `8253d23` and `72be1b6`; final
  `revisor` verdict at `72be1b6`: **APROVADO** (Financial Validator).
