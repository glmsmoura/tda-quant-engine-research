# TDA Quant Engine

Topological Data Analysis (TDA) research engine testing whether topological
features of a rolling Takens embedding of S&P 500 returns add incremental
out-of-sample early-warning signal for forward drawdowns beyond a strong
baseline suite of volatility, VIX, correlation and critical-slowing-down
indicators. The thesis is deliberately falsifiable and may be rejected; see
[`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md) for the frozen pre-registered
protocol.

## Current status

Status snapshot 2026-12-25 (code baseline commit `a8f5f4d`, plus follow-up
P1.1/P1.3/P1.4/P1.5/P1.6/P1.7 completion and Python 3.15 stack refresh;
protocol version `1.0.1`). Full evidence and numbers are in
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).

- **Phase 0 — complete:** data acquisition, cleaning, earnings alignment,
  forward-drawdown labels (`H = 20`, `delta = 7%`), purged/embargoed
  walk-forward splits, realized-volatility baseline, reports and manifest.
- **Phase 1 — in progress:** P1.0 (governance/dependencies/config), P1.1
  (synthetic manifolds, dynamics, market-like generators and surrogates), P1.2
  (persistence backend and diagram contract), P1.3 (vectorizations and diagram
  distances), P1.4 (Takens embeddings, AMI/FNN diagnostics and causal
  windows), P1.5 (causal topological feature contract and schema
  `reports/phase1_feature_schema.json`), P1.6 (causal baseline/CSD
  contract with GARCH(1,1) explicitly deferred as a secondary baseline) and
  P1.7 (evaluation metrics, moving-block bootstrap, purged walk-forward
  controls, N0/N1/P1/P2 calibration lab and benchmark extension, with
  `reports/phase1_lab.json` and `reports/phase1_benchmark.json`) are complete;
  P1.8 is pending. Gates G1 and G3 pass locally; G2 and G4–G8 remain open.
- **No market TDA result exists yet.** Market TDA features may only be
  computed and interpreted after all Phase 1 exit gates (G2–G8) pass.
- `reports/phase1_benchmark.json` records the H2 decision: `secondary_only`.
- The first GitHub Actions CI run is pending the initial remote push; the
  local quality gate (`bash scripts/check.sh`) is green.

## Quickstart

Python **3.15+** is required by the pinned stack. Local isolation with
[`uv`](https://docs.astral.sh/uv/) is recommended (and `scripts/check.sh`
automatically uses `.venv` when present):

```bash
uv venv --python 3.15.3 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate
```

Without `uv`, install the pinned requirements first, then the package with
development extras:

```bash
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
python -m pip check
```

Run the full local quality gate (environment consistency, ruff lint/format,
mypy, unit tests without local data, full test suite):

```bash
bash scripts/check.sh
```

Run tests manually:

```bash
python -m pytest -q
python -m pytest -q -m "not integration"
```

Unit tests need no network and no local data snapshot. Among the
`integration`-marked tests, the config-path check skips when the local snapshot
is absent, while the provenance check runs against tracked files only. See
[`docs/TESTING.md`](docs/TESTING.md) for the full test map and CI description.

## Repository layout

```text
config/                 YAML parameters (parameters.yaml) and paths (paths.yaml)
data/                   local data snapshot (excluded from Git; manifest tracked)
docs/                   protocol, phase plans, architecture, data, testing, status
reports/                tracked Phase 0/1 output artifacts
scripts/                thin CLI wrappers, topology benchmark and check.sh
src/tda_engine/         installable Python package (see architecture doc)
tests/                  pytest suite (unit, oracle, property, integration)
.github/workflows/      GitHub Actions CI workflow
```

Package modules:

- `tda_engine/config.py` — typed configuration and schema validation.
- `tda_engine/pipeline.py` — Phase 0 dataset assembly, labels and reports.
- `tda_engine/io/` — price, earnings, market-data I/O, manifest and safety.
- `tda_engine/data/` — validation, cleaning, earnings alignment, labels and
  walk-forward splits.
- `tda_engine/features/` — return/volatility helpers, causal baseline/CSD
  feature contract (RV 20/60, VIX log, correlation/eigenvalue, CSD; GARCH
  deferred), causal normalization and topological feature schema.
- `tda_engine/embedding/` — Takens delay embeddings, AMI/FNN diagnostics and
  lazy causal sliding windows.
- `tda_engine/topology/` — `PersistenceDiagram` contract, `ripser` backend,
  vectorizations and diagram distances.
- `tda_engine/evaluation/` — binary metrics/calibration/confusion, moving-block
  bootstrap, purged walk-forward and leakage controls, and the N0/N1/P1/P2
  calibration lab.
- `tda_engine/synthetic/` — deterministic manifolds, dynamical systems,
  market-like generators and surrogates.
- `tda_engine/cli.py` — console entry points.

## Command-line interface

Installed console entry points (also wrapped by thin scripts in `scripts/`):

| Entry point | Wrapper script | Purpose |
|---|---|---|
| `tda-build-dataset` | `scripts/build_dataset.py` | Build cleaned prices/earnings, labels and Phase 0 reports; `--no-write` runs in memory only. |
| `tda-fetch-market` | `scripts/fetch_market_data.py` | Fetch external series (`^GSPC`, `^VIX`); `--start`, `--end` (exclusive), `--symbols`. |
| `tda-extract-earnings` | — | Parse the comment-prefixed raw announcements CSV into the cleaned CSV. |
| `tda-fetch-ohlcv` | — | Fetch the Quant500 OHLCV panel from Yahoo Finance; `--start`, `--end` (exclusive), retry/backoff and failed-ticker CSV. |
| `tda-make-manifest` | `scripts/make_data_manifest.py` | Generate `data/manifest.json`; `--check` verifies checksums, sizes and shapes without rewriting. |

Additional scripts:

- `scripts/benchmark_topology.py` — runtime/memory benchmark and H2 decision,
  writes `reports/phase1_benchmark.json`.
- `scripts/run_phase1_lab.py` — N0/N1/P1/P2 calibration lab and negative
  controls (`--quick`, `--output`), writes strict-JSON
  `reports/phase1_lab.json`.
- `scripts/check.sh` — local quality gate (`pip check`, ruff, mypy, pytest
  unit and full suites).

## Configuration

All scientific parameters live in [`config/parameters.yaml`](config/parameters.yaml)
and all paths in [`config/paths.yaml`](config/paths.yaml); both are loaded and
validated by `tda_engine.config.load_config()`. Frozen protocol values include
`protocol_version: "1.0.1"`, primary `embedding.stride: 1` with
`stride_sensitivity: [5, 10]`, `data.price_field: "adj_close"`, and label
settings `horizon_days: 20`, `drawdown_threshold: 0.07`. Invalid types or
out-of-range values raise `ValueError` at load time.

## Data snapshot at a glance

Tracked reports describe the local Phase 0 snapshot (`^GSPC` external index,
Quant500 panel):

- Clean prices: **3,119,743** rows; clean earnings: **64,754** rows; excluded
  tickers: **31** (all `insufficient_history`).
- Index: `^GSPC`, **6,030** observations from `2003-01-02` to `2026-12-18`.
- Primary label (`H = 20`, `delta = 7%`): event rate **8.75%** —
  **526** events among **6,010** valid rows.
- Anomaly policy `keep_flagged`: 264 `return_outlier` rows and 7
  `ratio_discontinuity` rows retained and flagged; 0 missing-price rows
  dropped; 0 duplicate rows removed and 0 duplicate conflicts.
- Validation: 0 errors for prices and earnings; warnings and infos are
  recorded in `reports/data_quality.json`.
- Data integrity: `python scripts/make_data_manifest.py --check` reports OK.
  Raw versus processed counts are reconciled in [`docs/DATA.md`](docs/DATA.md).

## Key invariants

- **Test-first always:** write or update the invariant test first, observe the
  expected failure, implement, then run the full suite and lint. Never leave
  the suite red and never weaken an existing test.
- **Data immutability:** `data/raw/` is never edited manually or by analysis
  code; the Phase 0 pipeline calls `ensure_not_within` before creating any
  output. Acquisition commands refresh their configured outputs
  (`tda-fetch-ohlcv` writes the raw OHLCV panel, `tda-fetch-market` writes
  external series and `tda-extract-earnings` writes the cleaned earnings CSV)
  rather than editing inputs by hand.
- **Causality:** a feature at date `t` may use only observations `<= t`;
  normalization is trailing and model selection stays inside training folds.
- **No silent data changes:** exclusions, anomaly flags, dropped NaN rows and
  duplicate conflicts are counted and written to reports.
- **Frozen protocol:** `docs/ANALYSIS_PLAN.md` changes require a dated
  changelog entry; protocol version 1.0.1 only aligned configuration with the
  frozen text.
- **Scientific honesty:** negative or mixed results are reported as such; no
  exploratory sensitivity hit becomes a primary claim.

## Documentation

| Document | Contents |
|---|---|
| [`CONTEXT.md`](CONTEXT.md) | Project orientation, current status and stack. |
| [`AGENTS.md`](AGENTS.md) | Role definitions (TDA Architect, Quant Developer, Financial Validator) and interaction protocol. |
| [`TODO.md`](TODO.md) | Phase roadmap, work packages and exit gates. |
| [`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md) | Frozen pre-registered protocol: hypothesis, labels, baselines, evaluation and falsifiability. |
| [`docs/PHASE1_PLAN.md`](docs/PHASE1_PLAN.md) | Phase 1 engineering and validation plan, oracle matrix and exit gates. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Module map, data flow, configuration schema, diagram conventions and CLI reference. |
| [`docs/TESTING.md`](docs/TESTING.md) | Test commands, markers, CI workflow and per-file test map. |
| [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) | Status snapshot, quality evidence, Phase 0 numbers, H2 decision and R01–R36 audit register. |
| [`docs/DATA.md`](docs/DATA.md) | Data layout, raw/processed reconciliation, provenance and refresh commands. |
| [`docs/INSPIRATIONS.md`](docs/INSPIRATIONS.md) | Related-work survey and design lessons. |

## Provenance and regeneration

Only `reports/data_quality.json` includes the full `provenance` block with
relative `manifest_path`, `manifest_sha256`, base `git_commit`, `command` and
`generated_at`, and it is generated by `tda-build-dataset`.
`reports/phase0_summary.md` includes a partial provenance section without
`manifest_path`; `reports/phase1_benchmark.json` is produced by
`scripts/benchmark_topology.py` and has no provenance block;
`reports/phase1_lab.json` is produced by `scripts/run_phase1_lab.py` and also
has no provenance block; the CSV reports have none. The commit and timestamp are informational snapshots of generation
time; reports are not byte-for-byte reproducible across regenerations.
Regenerate Phase 0 reports with `tda-build-dataset`, regenerate the benchmark
with `scripts/benchmark_topology.py`, and verify the data snapshot separately
with `python scripts/make_data_manifest.py --check`.
