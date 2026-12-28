# Architecture and Contracts

Status snapshot: 2026-12-28 (Phase 1 baseline commit `9f5cd76` with P1.8
sign-offs; Phase 2 feature freeze commits `03cd86d`..`72be1b6`, final `revisor`
verdict APROVADO). This document
describes how the code currently in `src/tda_engine/` is structured, which
invariants it enforces and which parts of the plans are not implemented yet.
Related documents:
[README.md](../README.md), [CONTEXT.md](../CONTEXT.md),
[TESTING.md](TESTING.md), [PROJECT_STATUS.md](PROJECT_STATUS.md),
[DATA.md](DATA.md), [PHASE1_PLAN.md](PHASE1_PLAN.md),
[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

## 1. Scope and layering

The package implements the Phase 0 data foundation, the Phase 1 synthetic
laboratory, persistence backend, topology vectorization/distance utilities,
causal embedding diagnostics, the frozen causal topological feature contract,
the causal baseline/CSD feature contract and the evaluation/calibration
utilities (P1.0–P1.7 complete), plus the Phase 2 frozen market feature
pipeline and causal exploratory earnings extensions (P2.0–P2.3 complete
locally). Market feature tables are generated and frozen without regenerating
them in Phase 3. The Phase 3 walk-forward evaluation, controls, episode
diagnostics and exploratory sensitivities are implemented on top of the
frozen artifacts and the explicit H1 decision (REJECTED) is recorded in
`reports/phase3_report.md`.

Layers, from inputs to outputs:

```text
config/parameters.yaml + config/paths.yaml
        │  config.py (typed, validated)
        ▼
io/ (prices, earnings, market, manifest, safety)
        │
        ▼
data/ (validate → clean → earnings dedup/alignment → labels → splits)
features/volatility.py (returns and realized volatility)
features/baseline.py (causal baseline and CSD contract)
        │
        ▼
pipeline.py (Phase 0 assembly, index level, event rates, reports)
        │
        ▼
data/processed/*.parquet, reports/*, cli.py console entry points

synthetic/ (manifolds, dynamics, market-like generators, surrogates)
        │
        ▼
topology/diagrams.py (PersistenceDiagram contract)
        │
        ▼
topology/backend.py (ripser wrapper + truncation conventions)
        │
        ▼
topology/vectorize.py + distances.py + persistence_images.py
(landscapes, entropy, Betti curves, descriptors, diagram distances)
```

## 2. Module reference

| Module | Responsibility | Key public API |
|---|---|---|
| `config.py` | Load and validate YAML configuration into frozen dataclasses. | `load_config`, `ProjectConfig`, `PathsConfig`, `PROTOCOL_VERSION = "1.0.1"` |
| `pipeline.py` | Assemble the Phase 0 dataset, labels, event-rate grid, reports and provenance. | `build_phase0_dataset`, `Phase0Result`, `build_index_level`, `event_rate_grid`, `event_rate_table`, `build_provenance` |
| `cli.py` | Console entry points for dataset preparation, fetching and manifest tooling. | `build_dataset_main`, `fetch_market_main`, `extract_earnings_main`, `fetch_ohlcv_main`, `make_manifest_main` |
| `io/prices.py` | Load and filter OHLCV prices from Parquet or CSV. | `PRICE_COLUMNS`, `load_prices` |
| `io/earnings.py` | Load earnings announcements with string identifiers and parsed dates. | `EARNINGS_COLUMNS`, `load_earnings` |
| `io/market.py` | Fetch/load/save external series (`^GSPC`, `^VIX`) with retries. | `MARKET_COLUMNS`, `fetch_market_data`, `load_market_data`, `save_market_data` |
| `io/manifest.py` | Build and verify `data/manifest.json` (SHA-256, size, rows, columns). | `build_manifest`, `write_manifest`, `check_manifest`, `ManifestCheck`, `sha256` |
| `io/safety.py` | Reject output paths located inside immutable directories. | `ensure_not_within` |
| `data/validate.py` | Structural and statistical validation reports for prices and earnings. | `validate_prices`, `validate_earnings`, `ValidationReport`, `ValidationIssue` |
| `data/clean.py` | Sort, deduplicate, filter and audit the OHLCV panel; anomaly flags and policy. | `clean_prices`, `apply_anomaly_policy`, `Exclusion`, `ANOMALY_POLICY` |
| `data/earnings.py` | Collapse amended filings and map announcements to effective trading dates. | `dedup_earnings`, `effective_trading_date` |
| `data/earnings_raw.py` | Parse the comment-prefixed Quant500 raw announcements CSV. | `extract_earnings_data`, `FIELDNAMES` |
| `data/labels.py` | Forward drawdown and binary crash labels with incomplete-window NaN. | `forward_drawdown`, `make_drawdown_labels` |
| `data/splits.py` | Expanding/rolling walk-forward folds with purge and embargo. | `WalkForwardSplit`, `Fold` |
| `data/episodes.py` | Deterministic >=10% peak-to-trough drawdown episodes on a 252-session rolling peak with recovery deduplication. | `detect_drawdown_episodes`, `EPISODE_COLUMNS`, `ProvisionalEpisode`, `PROVISIONAL_EPISODES` |
| `data/ohlcv_fetch.py` | Batch Yahoo Finance OHLCV download with retries and failed-ticker audit. | `unique_tickers`, `fetch_quant500_ohlcv`, `PRICE_ORDER` |
| `io/snapshot.py` | Phase 2 frozen snapshot provenance (manifest/config/schema/input/episode hashes, shapes, environment, commit). | `SNAPSHOT_VERSION`, `DEFAULT_PHASE2_INPUTS`, `build_phase2_snapshot`, `write_phase2_snapshot` |
| `io/phase2.py` | Phase 2 input loading, snapshot verification, feature table assembly, audit, artifact writing and output manifest. | `verify_phase2_snapshot`, `load_phase2_inputs`, `build_phase2_feature_tables`, `write_phase2_artifacts`, `Phase2Inputs`, `Phase2FeatureBuild` |
| `io/phase3.py` | Phase 3 frozen-input verification, strict JSON sanitization, artifact writers, run manifest and report rendering. | `load_phase3_inputs`, `verify_frozen_phase3_inputs`, `PHASE3_OUTPUT_FILENAMES`, `write_phase3_outputs`, `build_phase3_manifest`, `render_phase3_report`, `sanitize_json`, `strict_json_dumps`, `write_strict_json` |
| `embedding/__init__.py` | Public package namespace re-exporting the Takens, window and diagnostics APIs. | `__all__` (all 12 public symbols) |
| `embedding/takens.py` | Causal univariate and multivariate delay-coordinate Takens embeddings with exact end-index/timestamp alignment, native timestamp dtypes and read-only result arrays. | `TakensEmbedding`, `takens_embedding`, `multivariate_takens_embedding` |
| `embedding/diagnostics.py` | Deterministic AMI delay selection, `cKDTree`-accelerated FNN dimension selection with smallest-index tie-break, and training-only parameter fitting; Cao E1/E2 omitted. | `EmbeddingDiagnostics`, `ami_curve`, `choose_delay`, `false_nearest_neighbor_curve`, `choose_dimension`, `select_embedding_parameters`, `fit_embedding_parameters` |
| `embedding/windows.py` | Lazy causal trailing sliding windows with read-only private copies, structural eager validation and per-window lazy null-timestamp checks. | `CausalWindow`, `iter_causal_windows` |
| `features/volatility.py` | Baseline return and realized-volatility features. | `log_returns`, `simple_returns`, `realized_volatility` |
| `features/baseline.py` | Causal baseline/CSD feature builder (RV 20/60, VIX log, mean pairwise correlation, leading eigenvalue, CSD variance and lag-1 AR(1)). | `BASELINE_FEATURE_COLUMNS`, `BaselineFeatureConfig`, `BaselineFeatureBuilder`, `BaselineFeatureResult`, `build_baseline_features` |
| `features/normalization.py` | Strictly causal trailing robust z-score with median/IQR and mean/std fallback. | `DEFAULT_LOOKBACK`, `trailing_robust_z` |
| `features/topological.py` | Causal topological feature extractor, frozen tiered schema and JSON export. | `FEATURE_SCHEMA_VERSION`, `PRIMARY_FEATURE_COLUMNS`, `DIAGNOSTIC_COLUMNS`, `TopologicalFeatureConfig`, `TopologicalFeatureExtractor`, `TopologicalFeatureResult`, `extract_topological_features`, `feature_schema`, `export_feature_schema` |
| `features/market.py` | Phase 2 causal market feature builder: frozen baseline + primary TDA with per-fold training-only AMI/FNN `(d, tau)` locked for test, masks and mask audit. | `PRIMARY_TDA_COLUMNS`, `MARKET_METADATA_COLUMNS`, `FOLD_PARAM_COLUMNS`, `MarketFeatureBuild`, `extract_primary_tda`, `select_fold_embedding_parameters`, `build_market_features`, `audit_market_feature_masks` |
| `features/earnings.py` | Phase 2 causal exploratory earnings density/pre/post/interaction features (never part of the primary test). | `EARNINGS_BASE_COLUMNS`, `EARNINGS_INTERACTION_COLUMNS`, `EARNINGS_EXPLORATORY_COLUMNS`, `EARNINGS_METADATA_COLUMNS`, `EarningsFeatureBuild`, `build_earnings_features` |
| `evaluation/__init__.py` | Public evaluation namespace exporting metrics, bootstrap, controls and lab APIs. | package re-exports |
| `evaluation/metrics.py` | Binary probability/score metrics, calibration and threshold confusion metrics with explicit NaN edge handling. | `average_precision`, `roc_auc`, `brier_score`, `log_loss_score`, `calibration_slope_intercept`, `lift_at_top_fraction`, `recall_at_fpr`, `confusion_metrics`, `ConfusionMetrics` |
| `evaluation/bootstrap.py` | Deterministic non-circular moving-block bootstrap indices, metric CIs and paired metric differences. | `BootstrapResult`, `iter_moving_block_indices`, `bootstrap_metric_ci`, `bootstrap_metric_difference` |
| `evaluation/controls.py` | Purged walk-forward evaluation, model factory, feature-set comparison, shuffled k-fold leakage control and episode helpers. | `build_model`, `WalkForwardResult`, `evaluate_walk_forward`, `ComparisonResult`, `evaluate_feature_sets`, `shuffled_kfold_evaluate`, `lead_times`, `permute_labels_in_blocks` |
| `evaluation/lab.py` | Deterministic N0/N1/P1/P2 synthetic calibration lab, negative controls and strict-JSON report. | `SCENARIO_NAMES`, `build_scenario_simulation`, `build_lab_features`, `run_lab` |
| `evaluation/phase3.py` | Phase 3 pre-registered shared-mask walk-forward comparison, literal §9 gates, paired bootstrap, controls, surrogate TDA reconstruction and episode diagnostics. | `validate_design`, `evaluate_primary`, `compute_decision_gates`, `classify_decision`, `fold_sign_summary`, `evaluate_shuffled_control`, `evaluate_permuted_walk_forward`, `build_tda_block_from_returns`, `evaluate_surrogate_run`, `compute_fold_alarm_thresholds`, `run_episode_diagnostics` |
| `synthetic/manifolds.py` | Deterministic point clouds with known topology. | `circle`, `regular_polygon`, `unit_square`, `two_circles`, `annulus`, `figure_eight`, `gaussian_clusters`, `torus`, `sphere`, `uniform_square`, `degenerate_cloud`, `noisy_circle` |
| `synthetic/dynamics.py` | Deterministic time series and chaotic systems. | `periodic_series`, `white_noise`, `ar1_series`, `lorenz_attractor`, `rossler_attractor` |
| `synthetic/market.py` | Seeded market-like returns, planted regimes/crash masks and shared Phase 0 forward-drawdown labels. | `MarketSimulation`, `iid_market`, `garch_t_market`, `volatility_planted_market`, `topology_planted_market` |
| `synthetic/surrogates.py` | Spectrum/marginal-preserving surrogates, moving-block bootstrap and GARCH-t returns with explicit convergence reporting. | `phase_randomized_surrogate`, `iaaft_surrogate`, `IAAFTResult`, `moving_block_bootstrap`, `garch_t_returns` |
| `topology/diagrams.py` | Frozen persistence-diagram data contract and filtering conventions. | `PersistenceDiagram` |
| `topology/backend.py` | Vietoris-Rips persistence via `ripser` with explicit finite-bar rules. | `compute_persistence`, `pairwise_diameter` |
| `topology/_diagram_helpers.py` | Private shared validation, bar-extraction, landscape-tent and analytical `|linear|^p` integration helpers (no circular imports). | Internal helpers used by `vectorize.py` and `distances.py` |
| `topology/vectorize.py` | Exact persistence landscapes/norms, entropy, Betti curves, and diagram descriptors. | `LandscapeNorms`, `BettiSummary`, `PersistenceDescriptors`, `persistence_landscape`, `landscape_norm`, `landscape_norms`, `persistence_entropy`, `betti_curve`, `betti_summary`, `diagram_descriptors` |
| `topology/distances.py` | Exact diagram distances and consecutive-window homological derivative. | `wasserstein_distance`, `bottleneck_distance`, `landscape_distance`, `betti_distance`, `entropy_distance`, `homological_derivative` |
| `topology/persistence_images.py` | Secondary-tier fixed-grid persistence image vectorization. | `persistence_image`, `PERSISTENCE_IMAGE_TIER = "secondary"` |

## 3. Data contracts and conventions

### 3.1 Price schema and cleaning

`PRICE_COLUMNS` is the ordered 8-column schema
`ticker, date, open, high, low, close, adj_close, volume`.
`load_prices` sorts by `(ticker, date)`, keeps `ticker` as a plain string and
treats `start`/`end` as inclusive.

`clean_prices` returns `PRICE_COLUMNS` plus two boolean flag columns,
`return_outlier` and `ratio_discontinuity` (10 columns). Rules, in execution
order:

1. Require all `PRICE_COLUMNS` and the configured `price_field`.
2. Sort stably by `(ticker, date)` with merge sort.
3. Resolve duplicate `(ticker, date)` rows deterministically with
   `keep="last"` and count:
   - `duplicate_rows_removed`: total duplicate rows dropped;
   - `duplicate_conflicts`: duplicate groups whose non-key columns disagree.
4. Rows with missing `close` or `adj_close` are treated as absent sessions and
   dropped individually (`missing_price_rows` in `stats_out`); they do not
   exclude a ticker that still has valid rows.
5. Tickers are excluded with explicit precedence and one `Exclusion` record
   (`ticker`, `reason`, `rows`, `first_date`, `last_date`):
   1. `missing_prices` — no row has both `close` and `adj_close`;
   2. `insufficient_history` — fewer than `min_history_days` valid rows;
   3. `late_listing` — first valid date is after `min_start_date` (when set);
   4. `invalid_prices` — any non-null `close` or `adj_close` is non-positive.
6. Remaining rows are sorted again; per-ticker returns use
   `pct_change(fill_method=None)` on `price_field` and flag
   `|return| > max_abs_return`.
7. The `adj_close / close` ratio is differenced per ticker with
   `pct_change(fill_method=None)` and flags `|change| > max_ratio_jump`.

Anomaly rows are **kept and flagged** by default (`ANOMALY_POLICY =
"keep_flagged"`). `apply_anomaly_policy` supports `keep_flagged` (copy
unchanged) and `exclude` (drop flagged rows); any other value raises
`ValueError`. Flags are retained in reports so downstream panels can decide
explicitly; the snapshot has 264 `return_outlier` and 7
`ratio_discontinuity` rows.

`No forward filling` is a hard rule across the codebase: every `pct_change`
call passes `fill_method=None`, and tests verify that a NaN breaks the return
series instead of repeating the previous value.

### 3.2 Earnings raw parser and alignment

`extract_earnings_data` reads the raw CSV line by line, verifies that a
non-comment header exists, and writes 16 columns (`FIELDNAMES`): `cik`,
`ticker`, `company`, `announcement_date`, `session`, `time_et`, `filing_date`,
`accepted_raw`, `time_convention`, `date_source`, `date_uncertain`, `form`,
`items`, `rule`, `accession_number`, `sec_url`. Rows shorter than 16 cells or
without a digit/`000`-prefixed CIK are skipped; quotes are stripped from
`company`.

`dedup_earnings` collapses multiple filings into one row per
`(cik, announcement_date)`: original `8-K` rows are preferred over amendments
(`8-K/A`), ties break by earliest `accepted_raw` and then `filing_date`, and
`n_filings` preserves how many source filings were collapsed. For the tracked
snapshot, 65,730 cleaned-CSV filings collapse to 64,754 rows.

`effective_trading_date` maps each announcement to the first session it can
affect: `before_open` and `during_session` map to the same session,
`after_close` maps to the next session, weekend/holiday dates roll forward,
and unknown sessions are treated conservatively as same-day roll-forward.
Rows past the last trading day get `effective_date = NaT` with
`effective_date_missing = True`.

### 3.3 Labels

`forward_drawdown(index, horizon)` computes
`min(P[t+1..t+horizon]) / P[t] - 1`; the last `horizon` observations are
`NaN` because their forward window is incomplete and must never be treated as
non-events. The function rejects non-positive levels, duplicate dates and
unsorted indices. `make_drawdown_labels` returns `1.0` when
`drawdown <= -threshold`, `0.0` otherwise and `NaN` for incomplete windows,
with `threshold` strictly in `(0, 1)`.

### 3.4 Walk-forward splits

`WalkForwardSplit` produces positional `Fold` records (`fold`, train/test
dates and indices) for sorted unique observation dates. `purge_days =
horizon_days + embargo_days` (20 label-horizon days plus 20 embargo days for
the frozen protocol, i.e. 40 trading-day gap) is removed between training and
test indices. `expanding=True` keeps the first date as train start;
`expanding=False` uses a rolling `train_years` window. Folds are ordered,
non-overlapping and require at least `min_train_days` training observations.

### 3.5 Validation reports

`validate_prices` and `validate_earnings` return an immutable
`ValidationReport` whose `issues` is a `tuple[ValidationIssue, ...]`;
`report.add(...)` returns a new report and never mutates the original.
Issue levels are `error`, `warning`, `info`; `report.ok` is true when no issue
has level `error`. Price checks cover missing columns/fields, empty frames,
date dtype, NaN in critical columns, duplicate `(ticker, date)`, non-positive
prices, weekend rows, negative volume, OHLC ordering, unsorted rows, short
history, return outliers, adjustment-ratio discontinuities and a dataset
summary. Earnings checks cover required columns, empty frame, date dtype,
critical NaN, duplicate ticker/CIK dates (info), unknown session, uncertain
dates, filing-before-announcement and a summary.

### 3.6 Index level, event rates and Phase 0 reports

`build_phase0_dataset` runs: load prices/earnings → validate raw inputs →
clean prices → deduplicate earnings → align earnings to cleaned trading days →
build index level → labels → event-rate grid → optional writes.

`build_index_level` prefers the external `^GSPC` file (`market_data`): it uses
`price_field` (default `adj_close`), falls back explicitly to `close` only if
the configured field is absent, drops NaN holiday placeholders and keeps the
last duplicate date. If the external file is unavailable, it falls back to an
equal-weight proxy named `EW_PROXY` built from mean daily returns; the proxy is
documented as survivorship-biased and is a Phase 0 convenience only.

`event_rate_grid` derives sorted horizons and thresholds from the union of the
primary label settings and their sensitivity lists. `event_rate_table` reports
`horizon_days`, `threshold`, `event_rate`, `n_events`, `n_valid` for every
combination.

`Phase0Result` is frozen and contains prices, earnings, exclusions,
`index_level`, labels, event rates, both validation reports and
`cleaning_stats`.

Reports written under `config.paths.reports`:

- `data_quality.json` — full `provenance` block (the only report with one),
  data policy and flags, both validation reports, row counts, exclusions by
  reason, index summary, label summary;
- `exclusions.csv` — one row per excluded ticker (`ticker, reason, rows,
  first_date, last_date`);
- `event_rates.csv` — config-driven sensitivity grid;
- `phase0_summary.md` — human-readable summary with a partial provenance
  section (no `manifest_path`).

The CSV reports have no provenance block. `reports/phase1_benchmark.json` is
written separately by `scripts/benchmark_topology.py` and has no provenance
block.

The `data_quality.json` provenance records `manifest_path` relative to the
project root (POSIX format), `manifest_sha256`, base `git_commit`, `command`
and `generated_at` (UTC). `git_commit` is the `HEAD` at generation time, i.e.
the base commit before the commit that adds or updates a report; reports are
not promised to be byte-for-byte reproducible across regenerations.

### 3.7 Immutability and filesystem safety

`ensure_not_within(target, forbidden_root, label=...)` resolves paths and
raises `ValueError` when the target equals or lives below the immutable root,
including through symlinks. The pipeline calls it for every Phase 0 output
(`prices_clean`, `earnings_clean_parquet`, `labels_parquet`, `reports`) with
`config.paths.data_raw` as forbidden root before creating directories or
opening files. The Phase 0 pipeline never modifies `data/raw/`; a test
verifies raw files remain byte-identical after the pipeline runs. Acquisition
commands such as `tda-fetch-ohlcv` refresh their configured raw/external
outputs from source instead of editing inputs by hand.

`build_manifest` records for each file in `config/paths.yaml` under `files`
(except the manifest itself): relative `path`, `exists`, `rows`, `columns`,
`size_bytes` and `sha256` (for CSV files, comment-prefixed lines and the
header are handled explicitly). `check_manifest` verifies file existence,
hash and shape but ignores `generated_at`, returning `ManifestCheck(ok,
problems)`. `--check` exits non-zero when drift is detected.

### 3.8 Delay embeddings, diagnostics and causal windows

- **Takens embedding (`embedding/takens.py`).** Inputs must be finite real 1D
  arrays for `takens_embedding` or finite real 2D `(n, m)` matrices with
  `m >= 1` for `multivariate_takens_embedding`; `dim` and `delay` are positive
  integers. A series needs at least `(dim - 1) * delay + 2` observations so at
  least two embedded points exist. Row `k` ends at `end_indices[k]`; the
  univariate row is `(x[e - (dim - 1) * delay], ..., x[e])`. The multivariate
  layout is lag-major with variables fastest:
  `[x[i, :], x[i + delay, :], ..., x[i + (dim - 1) * delay, :]]`.
  Optional `timestamps` must be a 1D sequence of the same length with no
  null/`NaN`/`NaT` entries; `end_timestamps[k]` is the exact element at
  `end_indices[k]` (or `None` when `timestamps` is omitted) and preserves the
  input's native dtype when possible (for example `datetime64` for a
  `DatetimeIndex`, unicode for strings and integer dtype for integer labels)
  instead of forcing `object`. Inputs are never mutated and all returned arrays
  (`points`, `end_indices`, `end_timestamps`) are read-only; consumers that need
  to mutate a result must make an explicit copy such as
  `np.array(embedding.points, copy=True)`. Validation helpers
  stay local to each embedding submodule by design: embeddings validate eagerly,
  windows validate timestamp nulls lazily per emitted window, and diagnostics
  keeps its own numeric contract; keeping them local avoids coupling across the
  public submodules.
- **AMI delay selection (`embedding/diagnostics.py`).** `ami_curve(values,
  max_delay, *, n_bins=16)` returns lagged average mutual information in nats
  for lags `1..max_delay`, using shared global min/max histogram edges for both
  marginals and the joint histogram (the last bin is inclusive); constant
  series return an all-zero curve without warnings. `choose_delay(ami)` picks
  the first interior local minimum with strict decline from the left and
  non-strict rise to the right (`curve[i] < curve[i-1]` and
  `curve[i] <= curve[i+1]`), returning `(delay, False)`; if none exists it
  returns the earliest global minimum with `(delay, True)`.
- **FNN dimension selection (`embedding/diagnostics.py`).**
  `false_nearest_neighbor_curve(values, delay, dim_range=(3, 5), *,
  theiler_window=10, rtol=10.0, atol=1e-12)` evaluates each inclusive candidate
  dimension and returns `((d, fraction), ...)`. For candidate `d`, it finds
  Euclidean nearest neighbors among `M = N - d * delay` embedded rows excluding
  rows with `|i - j| <= theiler_window` (always excluding self), then flags a
  row as false when the next-coordinate discrepancy exceeds `rtol` times the
  base distance (or exceeds `atol` when the base distance is at most `atol`).
  Neighbor search uses `scipy.spatial.cKDTree` with `k = min(M,
  2 * theiler_window + 2)` candidates per row; ties break deterministically by
  the smallest neighbor index (boundary ties use an exact-distance ball query),
  and the highest requested dimension is length-validated before any search
  work starts. Insufficient rows for the configured Theiler window raise
  `ValueError`. In degenerate clouds containing many identical points, the
  boundary `query_ball_point` fallback can run on many rows and degrade toward
  O(M²); this is accepted for P1.4 because real market embedding clouds do not
  present mass degeneracy (revisit as a TODO only if real data does).
  `choose_dimension(curve, threshold=0.05)` returns the smallest dimension whose
  fraction is at most the threshold with `(dimension, False)`, otherwise the
  smallest fraction (smaller dimension on ties) with `(dimension, True)`.
- **Parameter selection and isolation.** `select_embedding_parameters(values,
  dim_range=(3, 5), max_delay=20, *, n_bins=16, theiler_window=10,
  fnn_rtol=10.0, fnn_threshold=0.05)` composes AMI delay selection and FNN
  dimension selection on the supplied series only and returns the frozen
  `(dimension, delay, EmbeddingDiagnostics)` record containing both curves,
  selected values, fallback flags and settings. `fit_embedding_parameters`
  accepts an injectable selector, calls it exactly once with the supplied
  training slice and never appends test/future data. Cao's E1/E2 diagnostic is
  intentionally omitted as an optional Phase 1 diagnostic and is never reported
  as computed.
- **Causal windows (`embedding/windows.py`).**
  `iter_causal_windows(values, window, stride=1, *, timestamps=None,
  min_periods=None)` validates `window >= 1`, `stride >= 1`,
  `1 <= min_periods <= window` (defaulting to the full `window`), 1D values
  structure and optional timestamp rank/length eagerly via an O(N)
  metadata-only `np.asarray` conversion (no future values are inspected);
  per-element timestamp null checks (`None`/`NaN`/`NaT`) run lazily for each
  emitted window so future metadata cannot affect earlier iteration. It is
  lazy: it does not check global finiteness or preload future observations and
  trims slices lazily at iteration time. End indices start at
  `min_periods - 1` and advance by `stride` while below the series length. Each
  frozen `CausalWindow` carries `end_index`, the aligned `timestamp`
  (defaulting to `end_index` when no timestamps are supplied) and a read-only
  private copy of the trailing slice
  `values[max(0, end_index - window + 1): end_index + 1]`; consumers that need
  to mutate a window must copy it explicitly with
  `np.array(window.values, copy=True)`.
- **Public package API (`embedding/__init__.py`).** The package re-exports all
  twelve public Takens, window and diagnostics symbols and lists them in
  `__all__`, while supporting direct imports from each submodule.

## 4. Configuration schema

`load_config(root=None)` reads `config/parameters.yaml` and
`config/paths.yaml` and returns a frozen `ProjectConfig`. Missing optional
parameter keys fall back to defaults; missing required path keys raise
`ValueError`. Validation rules:

- `data.min_history_days >= 1`; `max_abs_return > 0`; `max_ratio_jump > 0`;
  `price_field` non-empty.
- `labels.horizon_days >= 1`; `drawdown_threshold` in `(0, 1)`;
  sensitivity horizons `>= 1`; sensitivity thresholds in `(0, 1)`.
- `validation.train_years >= 1`; `test_months >= 1`; `embargo_days >= 0`;
  `min_train_days >= 1`.
- `embedding.window >= 2`; `stride >= 1`; stride sensitivity `>= 1`;
  `dim_range` has two integers with `1 <= low <= high`; `max_delay >= 1`.
- `topology.homology_dimensions` non-empty, non-negative, sorted, unique and
  contiguous from `0`.
- `market.symbols` non-empty; `market.index_symbol` non-empty.
- `paths.yaml` must contain sections `data` (keys `raw`, `processed`,
  `external`, `metadata`) and `files` (keys `earnings_raw`, `earnings_clean`,
  `prices_parquet`, `failed_tickers`, `market_data`, `prices_clean`,
  `earnings_clean_parquet`, `labels_parquet`, `manifest`); `reports` defaults
  to `reports`.
- `protocol_version` must be non-empty; current value is `"1.0.1"`.

Frozen protocol values in `config/parameters.yaml`: primary `stride: 1` with
sensitivity `[5, 10]`, `price_field: "adj_close"`, label `horizon_days: 20`,
`drawdown_threshold: 0.07`, sensitivity grid horizons `[10]` and thresholds
`[0.05, 0.10]`, validation `train_years: 5`, `test_months: 6`,
`embargo_days: 20`, `expanding: true`, `min_train_days: 252`, embedding
`window: 100`, `dim_range: [3, 5]`, `max_delay: 20`, homology dimensions
`[0, 1]`.

## 5. Persistence diagrams and backend

### 5.1 `PersistenceDiagram` contract (`topology/diagrams.py`)

Arrays `dim`, `birth` and `death` must be 1D of equal length. Dim values must
be integer and non-negative; birth must be finite and non-negative; death
must be finite or `+inf`; `birth <= death`; NaN and `-inf` deaths are
rejected. `essential_h0_count` must be a non-negative integer not exceeding
the number of H0 bars; `threshold` is `None` or finite non-negative. Rows are
sorted deterministically by `(dim, birth, death)`.

Methods and metadata:

- `empty(**kwargs)` — zero-sized diagram with optional metadata.
- `from_triples(triples)` — finite diagrams only; accepts integer-valued
  homology dimensions, rejects non-finite values.
- `n_features`, `is_empty`, `lifetimes()` (`death - birth`).
- `for_dimension(d)` — sub-diagram; only the H0 slice preserves
  `essential_h0_count`; `truncated` and `threshold` are propagated.
- `finite()` — keeps finite deaths and clears `essential_h0_count`.
- `positive_bars(min_lifetime=0.0)` — keeps finite bars with lifetime strictly
  greater than `min_lifetime` (default `0.0`), dropping zero-persistence bars;
  clears `essential_h0_count`. This is the frozen descriptor convention:
  empty or zero-persistence-only diagrams yield an empty view and zero
  descriptors.

### 5.2 Backend conventions (`topology/backend.py`)

`compute_persistence(points, maxdim=1, thresh=None, metric="euclidean")`
validates finite 2D points (`n >= 2`, `d >= 1`), `maxdim >= 0`, and resolves
the metric alias `manhattan -> cityblock`. The default filtration threshold is
the point-cloud diameter computed with `scipy.spatial.distance.pdist` (no
`n x n x d` tensor; `pairwise_diameter` exposes the same helper). It returns
`dict[int, PersistenceDiagram]` for every dimension `0..maxdim`:

- **H0:** essential bars (`death = +inf` from `ripser`) are capped at the
  largest finite H0 death (or at `threshold` when no finite H0 death exists)
  and counted in `essential_h0_count`; `truncated` stays `False`.
- **H1/H2 and above:** any non-finite death caused by a finite `thresh` is
  capped at `threshold` and the diagram sets `truncated=True`. Every returned
  diagram therefore has finite deaths and finite lifetimes.
- `pairwise_diameter` returns the maximum pairwise distance and is `0.0` for
  identical points; identical clouds produce no positive H1 bars.
- A square input matrix triggers a benign `ripser` warning that the wrapper
  filters; invalid points, metrics, thresholds or `maxdim` raise `ValueError`.

The H2 benchmark (`scripts/benchmark_topology.py` →
`reports/phase1_benchmark.json`) passed small-cloud sphere/torus H2 oracles
and recorded `h2_decision = "secondary_only"`; H2 is not part of the primary
feature block.

### 5.3 Vectorizations and distances (`topology/vectorize.py`, `topology/distances.py`, `topology/persistence_images.py`)

All vectorizations and distances operate on finite bars with strictly positive
lifetime (`PersistenceDiagram.positive_bars()`); zero-persistence bars are
ignored and empty diagrams yield zero descriptors/norms/curves.

- **Landscape:** each bar `(b, d)` contributes the tent
  `max(0, min(t - b, d - t))`; layer `lambda_k(t)` is the k-th largest tent
  value at `t` (descending, zero-padded). `persistence_landscape` evaluates
  layers on a grid. `landscape_norm`/`landscape_norms` compute exact
  piecewise-linear L1/L2/Linf norms, with optional `top_k` layer restriction;
  a single tent gives `L1 = l^2/4`, `L2 = sqrt(l^3/12)`, `Linf = l/2`.
  For arbitrary finite `p >= 1`, the `Lp` integral is analytical and exact:
  each linear segment between breakpoints is integrated with the closed form
  of `|linear(t)|^p` (no fixed-order numerical quadrature), and the all-layer
  norm sums the per-tent integrals in linear time because the pointwise sum
  of ordered layers equals the sum of tents.
- **Entropy:** `H = -sum(p_i log p_i)` with `p_i = l_i / sum(l_j)`; zero for
  empty or single-bar diagrams and invariant under coordinate scaling.
- **Betti:** `beta(t) = #{i: birth_i <= t < death_i}` on a strictly increasing
  finite grid; `betti_summary` returns trapezoidal integral, mean, and maximum.
- **Descriptors:** count, total/max/mean/median persistence, min/max/mean
  birth and death, and bounding-box geometry `width = max(birth) - min(birth)`,
  `height = max(lifetime)`, `inv = height * width`.
- **Distances:** all require single-dimension diagrams of the same dimension.
  Wasserstein-1/2 use Euclidean point distances and diagonal distance
  `lifetime / sqrt(2)`; bottleneck uses `persim` (L-infinity matching with
  diagonal distance `lifetime / 2`); landscape and Betti distances integrate
  exact piecewise-linear/step differences (landscape `Lp` for finite `p >= 1`
  uses the same analytical `|linear|^p` closed form, including sign-changing
  layer differences); `entropy_distance` is the absolute entropy difference;
  `homological_derivative` wraps Wasserstein and returns NaN for the first
  window (`previous=None`) after validating finite `p`. Pairwise distances scale with
  diagram coordinates as documented in tests (L1 `c`, L2 `c`, landscape Lp
  `c^(1+1/p)`, Betti Lp `c^(1/p)`, Linf invariant in interval width).
- **Persistence images (secondary tier):** explicit fixed-grid Gaussian
  evaluation on coordinates `(birth, death - birth)` with `linear`
  (weight = lifetime) or `constant` weighting, configurable resolution,
  sigma, and fixed `x_range`/`y_range`; the grid is never rescaled or clipped
  to the diagram, so bars outside the configured ranges contribute only via
  their Gaussian tails evaluated on the grid; empty diagrams produce finite
  zeros.

## 6. Synthetic generators

`topology` and `Phase 1` validation use deterministic generators:

- `manifolds.py`: `circle` (`n >= 3`), `regular_polygon`, `unit_square` (four
  cyclic corners), `two_circles` (separation > 2 * radius), `annulus` (area-
  uniform sampling), `figure_eight`, `gaussian_clusters` (seeded),
  `torus` (`n_major`, `n_minor >= 3`, `major_radius > minor_radius > 0`),
  `sphere` (Fibonacci lattice), `uniform_square`, `degenerate_cloud` (copies
  of one point, zero diameter) and `noisy_circle`.
- `dynamics.py`: `periodic_series` (sampled sine), `white_noise`, `ar1_series`
  (stationary `|phi| < 1`, burn-in), `lorenz_attractor` and
  `rossler_attractor` (fixed-step RK4 with burn-in, deterministic seeds or
  initial states). All validate their parameters and raise `ValueError` on
  invalid input.
- `market.py`: every generator returns a frozen `MarketSimulation` with a
  business-day DatetimeIndex, positive prices, log-return series, Phase 0
  `make_drawdown_labels` labels (`H=20`, `delta=0.07` by default), an
  optional `regime` series and an optional boolean `crash_mask` series (last
  `horizon` labels are `NaN`). Defaults target non-degenerate 5–15% event
  rates: `iid_market` supports Gaussian/standardized Student-t N0 nulls and
  validates `df` only for `student_t`; `garch_t_market` N1 volatility
  clustering shares `garch_t_returns` defaults (`omega=2e-6`, `alpha=0.08`,
  `beta=0.90`, `df/nu=5`); `volatility_planted_market` is a two-state Markov
  volatility/stress process (P2) whose stressed regime combines higher
  volatility with a negative drift (configurable via `crash_drift`; setting
  `crash_drift=0.0` yields a pure-volatility stress mode) and plants no cyclic
  topology; `topology_planted_market` plants pre-crash cyclic
  windows (P1) whose variance displaces equal noise variance, with period 4
  keeping lag-1 autocorrelation comparable, a cycle phase that restarts at
  zero in each lead window (independent of `lead_days`/`spacing` multiples),
  and `crash_mask` marking scheduled crash sessions. All validate parameters
  with `ValueError` and are seed-reproducible.
- `surrogates.py`: `phase_randomized_surrogate` requires at least 3
  observations, preserves Fourier amplitudes (DC/Nyquist fixed), mean and
  autocorrelation for odd/even lengths, and returns constants unchanged;
  `iaaft_surrogate` returns an `IAAFTResult(values, iterations, converged,
  spectrum_error, final_change)` with the exact sorted marginal, where
  `final_change` is the maximum absolute change between successive
  rank-mapped iterates and `spectrum_error` is the relative L2 amplitude
  spectrum error `|| |rfft(values)| - |rfft(input)| ||_2 / || |rfft(input)| ||_2`
  over all real-FFT bins (0 for zero-norm spectra). Convergence requires both
  `final_change <= tol` and `spectrum_error <= spectrum_tol`; constant input
  returns after 0 iterations, and a rank-map fixed point reached before the
  spectral tolerance reports `converged=False`.
  `moving_block_bootstrap` samples overlapping non-circular blocks, preserving
  short-range dependence for lags below the block length; `garch_t_returns`
  simulates stationary GARCH(1,1) with standardized Student-t innovations
  (`nu > 2`), starts at the unconditional variance, discards `burn_in`
  observations and shares defaults with `garch_t_market`. All are seeded and
  validate inputs.

## 7. IO fetching behavior

- `io/market.py::fetch_market_data`: downloads requested symbols via
  `yfinance` with `group_by="ticker"`, `auto_adjust=False` by default,
  retries transient failures up to `max_retries` with exponential backoff
  from `retry_backoff`, normalizes columns to lowercase underscore names,
  flattens a long frame (`symbol, date, open, high, low, close, adj_close,
  volume`), drops all-NaN placeholder rows and raises `RuntimeError` naming
  any missing symbol or `ValueError` on invalid arguments. `end` is passed to
  yfinance and is therefore exclusive.
- `data/ohlcv_fetch.py::fetch_quant500_ohlcv`: reads tickers from the cleaned
  earnings CSV (`unique_tickers` strips, sorts and deduplicates), maps `.`
  to `-` for Yahoo symbols and back, downloads batches with the same
  retry/backoff pattern, sleeps `pause_seconds` only **between** batches,
  records failed/missing tickers to `failed_tickers_csv`, and writes the panel
  with ordered columns `PRICE_ORDER` (`ticker` categorical, timezone-naive
  `date`, sorted by `(ticker, date)`). If no rows are fetched and an existing
  `output_parquet` exists, it is left untouched and a warning is logged that
  it may be stale.

## 8. CLI entry points

Registered in `pyproject.toml` under `[project.scripts]` and implemented in
`cli.py`:

| Command | Arguments | Behavior |
|---|---|---|
| `tda-build-dataset` | `--no-write` | Runs `build_phase0_dataset`; with `--no-write` computes in memory and reports no paths written. |
| `tda-fetch-market` | `--start`, `--end` (exclusive), `--symbols ...` | Fetches configured symbols and saves long Parquet to `paths.market_data`. |
| `tda-extract-earnings` | none | Parses raw CSV to cleaned CSV; prints row/company counts. |
| `tda-fetch-ohlcv` | `--start`, `--end` (exclusive) | Downloads the Quant500 OHLCV panel and failed-ticker CSV. |
| `tda-make-manifest` | `--check` | Writes `data/manifest.json` or verifies it (exit 1 on drift). |

Thin wrapper scripts in `scripts/` call these entry points without mutating
`sys.path`; `scripts/benchmark_topology.py` runs the H2/window/runtime
benchmark and `scripts/benchmark_topology.py --output PATH` writes the JSON
artifact, while `scripts/run_phase1_lab.py` runs the calibration lab
(`--quick`, `--output PATH`) and exits nonzero unless all scenarios and
controls pass.

## 9. Topological feature contract (P1.5)

`features/topological.py` exposes `TopologicalFeatureConfig`,
`TopologicalFeatureExtractor` and `extract_topological_features(values,
config=..., timestamps=...)`. P1.5 is strictly an H0/H1 contract:
`homology_dimensions` must be exactly `(0, 1)`; any other configured
dimension tuple raises `ValueError`. `maxdim > 1` remains allowed as an
auxiliary `compute_persistence` calculation, but the P1.5 contract emits only
H0/H1 features and columns; higher-dimensional diagrams are auxiliary and
never generate H2 features or columns. For every trailing window of length
`config.window` ending at evaluation timestamp `t` it runs: causal return
window -> Takens embedding (`dim`, `delay`) -> Vietoris-Rips persistence
(`maxdim >= 1`) -> H0/H1 vectorizations -> consecutive-window H1 derivatives
against the previous emitted window ending at `t - config.stride` -> causal
trailing robust z-scores. Invalid windows (NaN input, fewer than
`(dim - 1) * delay + 2` points) emit a NaN feature row with explicit diagnostic
masks and reset the derivative chain.

Emission timestamps are the full-window daily positions
`window - 1, window - 1 + config.stride, ...`. `config.stride` controls only
which rows are emitted; it does not shrink the normalization lookback.
For every z-scored column the extractor builds the underlying daily-grid
source series at every full-window end position: `h1_landscape_l2_norm` is the
raw H1 landscape L2 norm of each daily window, and the daily derivative source
at position `t` is the 2-Wasserstein distance between H1 diagrams of the
windows ending at `t - config.stride` and `t` (NaN until both endpoints are
valid). The trailing robust z-score is then computed over the last
`config.normalization_window` daily trading-day observations ending at `t`
(with `config.normalization_min_periods` finite observations required) and
sampled at emitted rows. At emitted positions the daily derivative equals the
public raw derivative between consecutive emitted windows; for `stride = 1`
the daily grid is the emitted grid, preserving bit-identical behavior. Future
windows never affect earlier rows. For `stride > 1` this requires an
additional daily persistence/vectorization pass over every full-window end
position (`_daily_normalization_sources`) beyond emitted-row extraction. That
cost is intentional to preserve the exact 252 trading-day causal
normalization; no cache or optimization is applied in this phase, and the
P1.7 benchmark extrapolates strides 5 and 10 in
`reports/phase1_benchmark.json`.

Primary columns are exactly `h1_landscape_l2_norm`,
`h1_landscape_l2_norm_z`, `h1_wasserstein2_prev` and
`h1_wasserstein2_prev_z`. Public derivative names follow
`docs/PHASE1_PLAN.md`; `feature_schema()` records the `ANALYSIS_PLAN`
aliases `h1_homological_derivative` / `h1_homological_derivative_z` in
`name_aliases` and each derivative column's `analysis_plan_alias` without
renaming the public columns. Secondary columns cover H0/H1 landscape norms,
entropy, Betti summaries, descriptor counts/persistence/inv, raw versus
within-window-normalized fractions, derivative distance variants and the
`window_valid` / `has_previous` / `derivative_valid` /
`window_normalization_applied` / `h1_truncated` masks; exploratory columns
contain fixed-grid H1 persistence-image summaries. The canonical versioned
contract is exported to `reports/phase1_feature_schema.json` by
`export_feature_schema` and pinned by schema tests (changing the primary set
requires a schema version bump).

`features/normalization.py` implements `trailing_robust_z(values,
lookback=252, min_periods=lookback)`: trailing median/IQR z-scores, mean/std
(`ddof=0`) fallback when IQR is zero, NaN when both dispersions are zero,
strict causality (no centering or future data), read-only output and explicit
`ValueError` validation.

## 10. Baseline and CSD feature contract (P1.6)

`features/baseline.py` implements the frozen causal baseline suite exported by
`tda_engine.features`: `BASELINE_FEATURE_COLUMNS`,
`BaselineFeatureConfig`, `BaselineFeatureBuilder`, `BaselineFeatureResult` and
`build_baseline_features`. The public columns, in exact order, are `rv20`,
`rv60`, `vix_log`, `corr_mean_60`, `corr_eig1_60`, `csd_ar1_60` and
`csd_var_60`.

- **Config:** frozen `BaselineFeatureConfig(vix_ffill_limit=5,
  corr_min_obs=30)`. Validation raises `ValueError` and rejects booleans:
  `vix_ffill_limit` must be an integer `>= 0` and `2 <= corr_min_obs <= 60`.
- **Builder and result:** `BaselineFeatureBuilder(config=...).build(
  index_returns, panel_returns, vix_close, *, timestamps=None)` returns
  `BaselineFeatureResult(features: pd.DataFrame, row_mask: pd.Series)`.
  `build_baseline_features(...)` is the convenience wrapper. Inputs are not
  mutated; every call returns a fresh deterministic output frame and aligned
  bool mask copied from the inputs.
- **Calendar and alignment:** `timestamps` defines the output grid and defaults
  to the `index_returns` index. The output calendar must be a strictly
  increasing unique `DatetimeIndex`. Input value indexes must be increasing
  unique `DatetimeIndex` calendars. Duplicate dates in any input, invalid
  timestamps/`NaT`, non-datetime indexes and infinite values anywhere in the
  inputs raise `ValueError`. Returns and the panel are reindexed to the
  calendar with no filling; only VIX may be forward-filled. Output rows are
  indexed by `t` and limited to observations dated `<= t`.
- **`rv20` / `rv60`:** `sqrt(252)` times the sample standard deviation
  (`ddof=1`) of daily index log returns over the complete trailing window of
  20 or 60 sessions ending at `t` inclusive. Any NaN or incomplete window gives
  NaN (`min_periods` equals the full window).
- **`csd_var_60`:** sample variance (`ddof=1`) of the complete trailing
  60-session return window, without annualization. When both are defined,
  `rv60**2 == 252 * csd_var_60` up to binary64 rounding.
- **`csd_ar1_60`:** standard lag-1 autocorrelation on the complete trailing
  60-value window using one mean `xbar = mean(window)`, numerator
  `sum_{i=0}^{n-2} (x_i - xbar)(x_{i+1} - xbar)` and denominator
  `sum_{i=0}^{n-1} (x_i - xbar)**2` for `n = 60`. Incomplete windows or a zero
  denominator (constant window) yield NaN.
- **`vix_log`:** align `vix_close` to the calendar by reindexing. Every finite
  VIX observation must be strictly positive, otherwise `ValueError`. Missing
  values carry the last past observation for at most
  `config.vix_ffill_limit` consecutive sessions (limit `0` disables filling);
  after the limit, or before the first observation, the value is NaN. No
  backfill is ever applied. `ln` is applied after filling, so NaN stays NaN.
- **Correlation features:** for each `t` with a complete trailing 60-session
  calendar window (inclusive of `t`), a ticker is eligible when it has at least
  `config.corr_min_obs` finite returns in the window and positive variance;
  constant or insufficient tickers are excluded. For each eligible pair
  `i < j`, Pearson correlation is computed pairwise-complete on dates where
  both are finite; the pair is defined when overlap has at least
  `config.corr_min_obs` observations and both pair standard deviations are
  positive. `corr_mean_60` is the arithmetic mean over defined pairs `i < j`.
  `corr_eig1_60` is the largest eigenvalue from deterministic
  `np.linalg.eigvalsh` of the `K x K` eligible-ticker matrix with diagonal
  `1.0`, defined pair entries `r_ij` and undefined pair entries `0.0`. Both are
  NaN when fewer than two tickers are eligible or no pair is defined.
- **Row mask and frame contract:** no diagnostic columns are added. The frame
  contains exactly the seven columns in frozen order; `row_mask` is a bool
  Series aligned to `features.index`, true if and only if all seven features
  at that date are finite.
- **GARCH(1,1) gate decision (deferred secondary baseline):** GARCH(1,1) is
  explicitly deferred as a secondary baseline and is not implemented in P1.6.
  No `arch` or other new dependency is added and no GARCH column or feature is
  emitted; the frozen primary baseline remains the seven columns above.
  Revisiting GARCH requires approved dependency/portability review and
  change control before Phase 3 results.

The implementation is vectorized for the correlation path (including a
complete-window fast path) so a synthetic 583-ticker × 120-session panel
finishes within `budget_seconds_per_case` from
`reports/phase1_benchmark.json`. All seven features have truncation and
future-poisoning causality tests, synthetic AR(1)/common-factor/independent
oracles, missing-data/eligibility tests and input/config validation tests.

## 11. Evaluation utilities, calibration lab and benchmark (P1.7)

- **Metrics (`evaluation/metrics.py`).** All metric inputs are 1D equal-length
  arrays; labels are finite binary values, scores are finite, and probability
  inputs must lie in `[0, 1]`. Empty or single-class inputs return `NaN`
  scalars (a pair of `NaN`s for calibration intercept/slope), never a silent
  zero. `average_precision` matches the `sklearn` average-precision tie
  convention, `roc_auc`/`brier_score`/`log_loss_score` match `sklearn`,
  calibration fits unpenalized logistic regression on
  `logit(clip(p, eps, 1 - eps))` with `NaN` fallback on non-convergence or
  perfect separation, and `confusion_metrics` returns exact `tp/fp/tn/fn`
  counts with `precision`, `recall`, `fpr` and `accuracy` using `p >= threshold`
  as positive and rejecting invalid or `NaN` thresholds.
- **Moving-block bootstrap (`evaluation/bootstrap.py`).**
  `iter_moving_block_indices(block_length=60, n_replicates=5000,
  seed=20261219)` draws contiguous non-circular blocks of length `block_length`;
  `bootstrap_metric_ci` and `bootstrap_metric_difference` use the same
  resampled indices for paired series, compute `delta = metric(a) - metric(b)`,
  take `alpha/2` and `1 - alpha/2` percentiles and exclude/count non-finite
  replicate metrics (returning `NaN` point/CI when no valid replicate exists).
  Seed determinism and parameter/length validation are tested.
- **Controls (`evaluation/controls.py`).** `build_model("logistic")` returns a
  fresh deterministic `StandardScaler` + `LogisticRegression` pipeline
  (`alpha=1.0`; no deprecated `C`); `"tree"` returns a fresh deterministic
  decision tree and unknown kinds raise `ValueError`. `evaluate_walk_forward`
  fits scaler and model on training rows only, scores the shared valid test
  mask, reports `NaN` metrics and counts single-class folds, and returns
  prediction frames with `fold`, `y_true`, `score` indexed by dates.
  `evaluate_feature_sets` compares baseline and augmented feature sets on the
  same test folds/mask, reports `delta_pr_auc`, `delta_roc_auc` and fold sign
  counts. `shuffled_kfold_evaluate` is isolated as the leaky-split negative
  control (demonstrably high ROC-AUC/AP on a constructed block-leaky dataset
  while purged walk-forward stays low). The frozen helper signatures are
  `lead_times(signal, event_mask, *, threshold: float, max_lead: int = 252)`
  (threshold is required keyword-only; the synthetic lab P1 lead check passes
  `threshold=0.5` and `max_lead=60` explicitly) and
  `permute_labels_in_blocks(labels, *, block_length: int = 20, seed: int = 0)`.
  `lead_times` returns earliest qualifying alarm leads per event block and
  `NaN` for misses; `permute_labels_in_blocks` deterministically permutes whole
  blocks without mutating inputs.
- **Calibration lab (`evaluation/lab.py`).** `build_scenario_simulation`
  deterministically maps `SCENARIO_NAMES = ("N0", "N1", "P1", "P2")` to
  `iid_market` (N0), `garch_t_market` (N1), `topology_planted_market` (P1)
  and `volatility_planted_market` (P2), preserving the generator
  regime/crash-mask semantics and shorter `--quick` series.
  `build_lab_features` returns exact column order
  `(*BASELINE_FEATURE_COLUMNS, *PRIMARY_TDA_COLUMNS, "label")` from a
  deterministic fixed panel and causal trailing volatility VIX proxy, with
  warm-up NaNs and prefix-stable causal feature rows. `run_lab(quick=False,
  master_seed=20261224)` runs N0/N1 over at least 100 seeds and P1/P2 over at
  least 50 seeds (with reduced quick counts), moving-block bootstrap
  (block 60, 5000 replicates, seed 20261219), and negative controls
  (`shuffled_kfold`, `label_permutation`, and `phase_randomized`/`iaaft`/
  `moving_block_bootstrap` surrogate checks).
  - **Splitter exception:** the frozen market protocol default of
    `WalkForwardSplit`/`evaluate_walk_forward` remains
    `train_years=5, test_months=6, embargo_days=20, horizon_days=20,
    min_train_days=252, expanding=True` (`purge_days=40`). The N=720 synthetic
    lab cannot support a five-year training window, so it uses the named
    short-series `LAB_SPLITTER_CONFIG` (`train_years=1, test_months=3,
    embargo_days=5, horizon_days=20, min_train_days=100, expanding=True`,
    `purge_days=25 > horizon_days=20`) through `_lab_splitter()`. The report
    records the exact effective values in `config["splitter"]` together with a
    note identifying the exception and confirming the frozen market default is
    unchanged.
  - **Artifact diagnostics:** each scenario records `per_seed` aligned with
    `seeds`, including the existing PR/ROC, bootstrap CI, event-rate, lead,
    row/fold and failure fields plus baseline and augmented pooled OOS
    diagnostics (`brier_score`, `log_loss`, `calibration_intercept`,
    `calibration_slope`, `lift_top_decile` at 0.10, `lift_top_5pct` at 0.05,
    `recall_at_fpr_10pct` at 0.10 and `confusion` counts/rates at threshold
    0.5). `metrics` aggregates those diagnostics with explicit
    `mean_baseline_*`/`mean_augmented_*` and
    `mean_*_confusion_*` names. The label-permutation control records
    `per_seed` PR-AUC/ROC-AUC/failure and each surrogate method records
    `per_seed` delta PR-AUC, baseline PR-AUC, topology-regime correlation and
    failure. Non-finite diagnostics are serialized as `null`; thresholds and
    `all_passed` logic are unchanged. `scripts/run_phase1_lab.py` writes strict
    JSON to `reports/phase1_lab.json` with `protocol_version`, `master_seed`,
    `config`, `thresholds`, per-scenario
    `n_seeds`/`seeds`/`metrics`/`pass`/`failures`/`per_seed`, `controls`,
    `all_passed` and `runtime_seconds`.
- **Benchmark extension (`scripts/benchmark_topology.py`).**
  `reports/phase1_benchmark.json` preserves the legacy H2 decision/oracle,
  cutoff, four case timings and Python/ripser/persim environment fields, and
  adds `window_benchmarks` (`d3`/`d5`, 100 synthetic W=100 windows, `tau=1`,
  H0/H1 median/p95/memory), `extrapolation` (6000 daily windows at strides
  1/5/10), `primary_extraction_budget_seconds = 900.0`, `within_budget`,
  `feature_battery_seconds`, `persistence_image_seconds`,
  `garch_status = "deferred"` (no `garch_fit_seconds`), `machine`
  (`platform`, `processor`, `cpu_count`) and `package_versions` (`python`,
  `numpy`, `pandas`, `scipy`, `scikit-learn`, `ripser`, `persim`). All
  windows use synthetic data only.
  - **Timing methodology:** each window records direct H0 time
    (`compute_persistence(..., maxdim=0)`, `derived=false`,
    `timing_basis="direct_maxdim_0"`), direct H0+H1 time (`maxdim=1`,
    `derived=false`, `timing_basis="direct_maxdim_1"`) and the incremental H1
    time derived by subtracting the paired H0 call from the paired H0+H1 call
    (`derived=true`,
    `timing_basis="derived_incremental_h1_from_maxdim1_minus_maxdim0"`). Legacy
    `homology["1"]["median_seconds"]`/`p95_seconds` retain the derived
    incremental H1 values, while `homology["1"]["direct_maxdim_1"]` and the
    per-dimension `timings` block expose the direct H0+H1 summary explicitly.
  - **Memory methodology:** each of the four representative calls
    (`d3`/`d5` × `maxdim=0`/`maxdim=1`) runs in a fresh Python subprocess via
    the script's internal `--memory-probe` mode
    (`measurement_method = "isolated_subprocess_vmhwm"`,
    `warmup_performed = true`). The child imports the libraries and generates
    the synthetic points, reads `initial_vmhwm_before_mb` and
    `initial_rss_before_mb`, runs one warmup `compute_persistence` call with
    the same points and `maxdim` (discarding its result), stabilizes the Python
    heap, then reads the post-warmup baseline `warmup_vmhwm_after_mb` and
    `warmup_rss_after_mb` (mirrored by `vmhwm_before_mb` and
    `baseline_rss_mb`/`rss_before_mb`; `warmup_elapsed_seconds` is recorded).
    `tracemalloc` starts only after the warmup, and the measured call then runs
    from that baseline, producing `vmhwm_after_mb`, `after_rss_mb`/
    `rss_after_mb`, `rss_delta_mb = rss_after_mb - rss_before_mb`, and
    `python_tracemalloc_peak_mb` for the measured call only.
    - `warmup_delta_mb = max(0, warmup_vmhwm_after_mb -
      initial_vmhwm_before_mb)` is the one-time backend/allocator
      initialization cost of the first call; it is excluded from the
      recurring per-call memory scalar but remains available for audit.
    - `native_peak_delta_mb = max(0, vmhwm_after_mb - vmhwm_before_mb)` is the
      incremental native resident peak of one additional call in an already
      warmed child process.
    - `cold_total_delta_mb = max(0, vmhwm_after_mb - initial_vmhwm_before_mb)`
      is warmup plus the measured call (total cold-process cost).
    - `native_peak_rss_mb = max(vmhwm_after_mb, rss_after_mb, rss_before_mb,
      1e-6)` is the absolute peak footprint of the child process after the
      measured call.
    - Legacy `memory_mb` and the per-call `legacy_memory_mb` scalar are
      explicitly `max(python_tracemalloc_peak_mb, native_peak_delta_mb,
      1e-6)`: the recurring warmed native cost combined with the Python peak,
      not the warmup initialization cost. The authoritative per-call values
      are recorded in the `memory` block for both `maxdim=0` and `maxdim=1`.
    - `ru_maxrss_before_mb`/`ru_maxrss_after_mb` are kept only for schema
      compatibility and auditability, with `ru_maxrss_isolated = false` and a
      `ru_maxrss_note`. On Linux `ru_maxrss` can inherit the parent process
      high-water mark through fork/exec, so it is informational and never
      enters any memory formula, isolation assertion or conclusion. The probe
      does not reset `VmHWM` via `/proc/self/clear_refs`; isolation comes from
      the fresh subprocess plus post-warmup baseline.
    - The resident-RSS delta measures additional resident memory, not total
      bytes allocated inside native code; allocator page reuse can
      legitimately yield a zero delta.
    The 100 timing samples per dimension remain in the parent process; the
    warmup and four memory probes run in child processes and do not enter them.
    Wall-clock times are recorded per benchmark section in
    `section_wall_seconds` (`h2_cases`, `h2_oracles`, `window_benchmarks`,
    `feature_battery`, `persistence_image`, `total`).

## 12. P1.8 report, omissions and current scope

The P1.8 consolidated report `reports/phase1_synthetic.md` and short results
page `docs/PHASE1_RESULTS.md` are written, and all three role sign-offs are
recorded (2026-12-26), closing G8 locally. G1–G8 pass locally; hosted CI
remains pending the initial remote push. P1.7 evaluation utilities,
calibration harness, negative controls, `reports/phase1_lab.json` and the
extended `reports/phase1_benchmark.json` are implemented. P1.4 Takens
embeddings, AMI/FNN diagnostics and causal windows are implemented; Cao E1/E2
remains an optional omitted diagnostic. P1.5 implements the frozen
`reports/phase1_feature_schema.json` contract and causal extraction; P1.6
implements the frozen baseline/CSD contract with GARCH(1,1) deferred. H2 is
`secondary_only` and persistence images are exploratory only. Phase 2 market
feature generation is implemented and frozen (see §13); Phase 3 predictive
evaluation has not started.

## 13. Phase 2 market feature freeze (P2.0–P2.3)

- **Snapshot and episodes (P2.0):** `scripts/freeze_phase2_snapshot.py` writes
  `reports/phase2_snapshot.json` (manifest/config/schema/input/episode SHA-256
  and shapes, protocol `1.0.1`, environment, commit) and
  `reports/phase2_episodes.csv` (12 `>=10%` drawdown episodes from the frozen
  `^GSPC` series using a 252-session rolling peak, formalized in
  `ANALYSIS_PLAN` change log 1.0.2: eight confirmed provisional events plus
  four additional episodes through the snapshot end). Both were committed before any market
  TDA computation; `verify_phase2_snapshot` rejects manifest, input, config,
  schema or episode hash drift.
- **Market feature table (P2.1):** `features/market.py` builds, at daily
  stride 1 and window 100, the frozen seven-column baseline `B` and the four
  frozen primary TDA columns `T_primary`
  (`h1_landscape_l2_norm(_z)`, `h1_wasserstein2_prev(_z)`) with the frozen
  aliases and trailing 252-session robust z normalization
  (`normalization_min_periods=60`). For each walk-forward fold, AMI/FNN selects
  `(d, tau)` on that fold's finite training returns only and the pair is
  locked for the fold's test rows; pre-first-test rows use fold-0 parameters
  for table completeness, flagged `is_locked_test_row = false`, and excluded
  from per-fold audit counts (which filter on `is_locked_test_row` inside each
  fold's test window). Trailing normalization is computed per extracted
  `(d, tau)` regime so different parameter regimes never mix in one window.
  The exported table carries `embedding_fold`, `embedding_dim`,
  `embedding_delay`, `is_locked_test_row` and compatible row masks `mask_B`,
  `mask_T_primary`, `mask_B_T_primary`.
- **Exploratory earnings (P2.2):** `features/earnings.py` emits trailing 1/5/20
  session announcement counts, 20-session density over the 583 eligible
  tickers, today/post/pre-effective indicators and three pre-specified
  density-by-baseline interactions. Announcements map by `effective_date` to
  the first session at or after it; a session uses only announcements known by
  its close (`announcement_date < t`, or `announcement_date == t` with
  `session_used != "after_close"`), so post-close records dated `t` never
  affect row `t`; metadata is `tier="exploratory"`,
  `primary_test_allowed=false` and the block never enters the primary test.
- **Artifacts (P2.3):** `scripts/build_phase2_features.py` verifies the frozen
  snapshot, writes `data/processed/phase2/{market_features,earnings_features}.parquet`
  outside Git, and writes tracked `reports/phase2_fold_parameters.csv`,
  `reports/phase2_audit.json`, `reports/phase2_feature_manifest.json`
  (checksums, shapes, schema/version, parameters, runtime, environment and
  explicit `predictive_evaluation_performed=false`, `phase3_started=false`)
  plus `reports/phase2_features.md`. Feature tables, fold parameters and audit
  are byte-deterministic across full rebuilds; runtime/timestamp/commit live
  only in the manifest. No market predictive model, metric, bootstrap,
  lead-time evaluation or backtest exists.

## 14. Phase 3 walk-forward evaluation, controls and reporting

`evaluation/phase3.py` implements the frozen `docs/ANALYSIS_PLAN.md` v1.0.2
protocol on the Phase 2 artifacts without regenerating features: exact
date/fold/mask validation, the shared-mask `B` versus `B + T_primary` logistic
walk-forward comparison (`evaluate_feature_sets`), pooled PR-AUC/ROC-AUC and
secondary metrics, paired moving-block bootstrap (`block_length=60`,
`n_replicates=5000`, `seed=20261219`), literal conjunctive §9 gate evaluation
and decision classification, shuffled k-fold, fixed-seed block label
permutation and 12-run surrogate TDA controls, fold-locked train-only alarm
thresholds and episode lead/lag diagnostics. `io/phase3.py` verifies frozen
inputs and writes the fixed `data/processed/phase3/` artifact set, strict-JSON
run manifest and Markdown report; `scripts/run_phase3_evaluation.py` runs the
verification-only check or the complete pre-registered evaluation and records
exploratory §10 sensitivities separately from the primary decision.
