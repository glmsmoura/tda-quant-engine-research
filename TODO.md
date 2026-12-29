# Project Roadmap — TDA Quant Engine

Last aligned: 2026-12-29
Status: Phase 1 complete locally — P1.0–P1.8 complete; G1–G8 pass locally;
all three role sign-offs recorded 2026-12-26; hosted CI pending the initial
remote push. Phase 2 feature freeze complete locally and independently
audited — P2.0–P2.3 complete (market and exploratory earnings feature tables
frozen; final `revisor` verdict APROVADO at `72be1b6`). Phase 3 evaluation ran
on 2026-12-28 and rejected H1 (`Delta_PR_AUC=-0.011618485928132971`, 95% CI
`[-0.028621449025596712, -0.00023579240825819702]`); canonical provenance
reproduction was approved by the independent audit of Recorte 1 at `ef1f594`;
Phase 3 G5 is `NOT_ESTABLISHED` (`g5=false`). The project was closed as a
negative result on 2026-12-29 without a prospective confirmatory G5 run. The
Phase 3 evaluation result is not approval of the phase.

Project references:

- [README.md](README.md) — overview, quickstart, CLI reference and doc index.
- [CONTEXT.md](CONTEXT.md) — project orientation, current status and stack.
- [AGENTS.md](AGENTS.md) — role definitions and interaction protocol.
- [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md) — frozen pre-registered
  protocol: hypothesis, labels, baselines, primary TDA block, walk-forward
  evaluation, metrics, episodes and falsifiability criteria.
- [docs/PHASE1_PLAN.md](docs/PHASE1_PLAN.md) — active Phase 1 engineering and
  validation plan, including work packages, oracle matrix and exit gates.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — module map, contracts,
  configuration and CLI reference.
- [docs/TESTING.md](docs/TESTING.md) — test commands, CI workflow and test
  suite map.
- [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) — status snapshot, quality
  evidence, Phase 0 numbers, H2 decision and R01–R36 audit register.
- [docs/INSPIRATIONS.md](docs/INSPIRATIONS.md) — survey of related projects,
  datasets, forums and papers, with lessons borrowed and rejected.
- [docs/DATA.md](docs/DATA.md) — data layout, provenance and reproduction
  commands.
- [reports/phase0_summary.md](reports/phase0_summary.md) — Phase 0 results
  summary.
- [reports/phase1_synthetic.md](reports/phase1_synthetic.md) — consolidated
  Phase 1 synthetic validation report.
- [docs/PHASE1_RESULTS.md](docs/PHASE1_RESULTS.md) — short Phase 1 results
  page and artifact links.
- [reports/phase2_features.md](reports/phase2_features.md) — Phase 2 market
  feature freeze report, fold-locked embedding table, mask/warm-up audit and
  exploratory earnings scope.
- [reports/phase3_report.md](reports/phase3_report.md) — historical Phase 3
  evaluation report and explicit H1 decision.
- [reports/phase3_run_manifest.json](reports/phase3_run_manifest.json) —
  historical Phase 3 execution manifest, frozen-input hashes, environment and
  output hashes.
- [reports/phase3_canonical_run/phase3_run_manifest.json](reports/phase3_canonical_run/phase3_run_manifest.json)
  and [phase3_report.md](reports/phase3_canonical_run/phase3_report.md) —
  canonical clean-worktree reproduction evidence approved at `ef1f594`.
- [LICENSE](LICENSE) — MIT License for the code; third-party data are not
  redistributed.

Working rules:

- Repository code, comments, tests, docs and commit messages are in English.
- **Test-first always:** write/update the invariant tests before implementation,
  run them to see the expected failure, then implement and run the full suite
  plus lint. Never leave the suite red or weaken an existing test.
- `data/raw/` is immutable; large data stays outside Git.
- Causality is a tested invariant: features at `t` use only data `<= t`.
- No market predictive evaluation was run before the Phase 2 feature freeze
  was recorded and audited; the single Phase 3 evaluation was executed
  afterward on 2026-12-28.
- Negative results are valid results and must be reported honestly.

---

## Phase 0 — Data foundation (complete)

- [x] Acquire Quant500 OHLCV data and SEC earnings announcements.
- [x] Validate and clean prices; audit exclusions and anomalies.
- [x] Deduplicate and align earnings announcements to effective trading dates.
- [x] Build forward-drawdown labels (`H = 20`, `delta = 7%`, event rate 8.75%).
- [x] Implement expanding walk-forward splits with purge and embargo.
- [x] Implement realized-volatility baselines.
- [x] Build Phase 0 reports and tracked data manifest.
- [x] Add leakage meta-tests and pipeline tests (see pytest for current count).
- [x] Move large data out of Git and rewrite history to keep it out.
- [x] Add canonical planning docs (`ANALYSIS_PLAN`, `PHASE1_PLAN`,
  `INSPIRATIONS`).
- [x] Remove legacy `PHASE_1_SUMMARY.md` and `PHASE2.md` from the working tree
  and from Git history.

Artifacts: `reports/phase0_summary.md`, `reports/data_quality.json`,
`reports/event_rates.csv`, `reports/exclusions.csv`, `data/manifest.json`.

---

## Phase 1 — Topological engine and synthetic validation (active)

Implement and prove the engine on synthetic ground truth before touching market
TDA results. Full details, tests and acceptance criteria are in
`docs/PHASE1_PLAN.md`.

### P1.0 — Governance, dependencies, config

- [x] Add and pin `ripser` and `persim` (installed `ripser 0.7.1`,
  `persim 0.4.3`).
- [x] Extend typed config with Phase 1 settings and schema validation.
- [x] Update stack documentation.
- [x] Add local check command for ruff + pytest + mypy (`scripts/check.sh`, CI workflow with pinned requirements).
- [x] Keep Phase 0 tests and lint clean.

### P1.1 — Synthetic lab

- [x] Manifold generators: circle, annulus, clusters, figure-eight, torus,
  sphere, noisy/degenerate clouds.
- [x] Dynamical systems: periodic signals, white noise, AR(1), Lorenz, Rossler.
- [x] Market-like null generators: i.i.d., GARCH-t, volatility-planted
  stress (higher volatility plus negative drift, no cyclic topology) and
  topology-planted signals with forward-drawdown labels, regime series and
  explicit P1 crash masks.
- [x] Surrogates: phase randomization, IAAFT with explicit convergence
  criteria, moving-block bootstrap, GARCH-t.

### P1.2 — Persistence backend

- [x] `PersistenceDiagram` contract, validation and deterministic ordering.
- [x] `ripser` wrapper with explicit H0 essential-bar and truncation rules.
- [x] Core oracle tests: square, pair, triangle, circle, polygon, two circles,
  clusters and degenerate cloud.
- [x] Conditional torus/sphere H2 oracles after benchmark decision (`reports/phase1_benchmark.json`).
- [x] Scale/translation/rotation invariance and invalid-input tests.

### P1.3 — Vectorizations and distances

- [x] Landscape L1/L2/Linf norms, entropy, Betti curves, persistence
  summaries and geometry descriptors.
- [x] Wasserstein, landscape, Betti and entropy distances; homological
  derivative helper.
- [x] Closed-form single-tent and square-diagram oracle tests.
- [x] Persistence images as secondary tier only.

### P1.4 — Takens embedding and diagnostics

- [x] Causal delay embedding with exact end-timestamp alignment.
- [x] AMI delay selection and FNN dimension selection.
- [x] Periodic, white-noise, Lorenz and Rossler diagnostic oracles.
- [x] Truncation/future-poisoning tests and selection-isolation tests.

Optional Cao E1/E2 diagnostics were deliberately omitted and are documented as
not implemented; all required Takens/AMI/FNN/window oracles pass locally.

### P1.5 — Topological feature contract

- [x] Primary block: `h1_landscape_l2_norm(_z)` and
  `h1_wasserstein2_prev(_z)`.
- [x] Secondary battery: H0/H1 descriptors, entropy, Betti, raw vs normalized
  diagrams and derivative distances.
- [x] Trailing causal normalization (252 daily trading-day observations,
  median/IQR with documented fallback, independent of emission stride).
- [x] Add frozen feature contract; export `reports/phase1_feature_schema.json` with tiers and NaN rules.

### P1.6 — Baseline and CSD contract

- [x] Realized volatility 20/60, VIX log level, mean pairwise correlation,
  leading correlation eigenvalue, CSD variance and lag-1 AR(1) in
  `features/baseline.py` with the frozen seven-column order.
- [x] Missing-data, ticker/pair eligibility, deterministic eigendecomposition
  and causal trailing panel/Vix rules.
- [x] GARCH(1,1) gate decision: explicitly deferred as a secondary baseline
  (no new dependency, no GARCH column or feature; frozen primary baseline
  remains the seven columns; revisit requires dependency/portability review
  and change control).
- [x] Synthetic oracle, missingness, validation, truncation/future-poisoning
  causality and realistic-panel runtime tests for every baseline.

### P1.7 — Calibration, controls and benchmark

- [x] PR-AUC/ROC-AUC, calibration, lift and lead/lag metrics in
  `evaluation/metrics.py`.
- [x] Moving-block bootstrap for pooled metric differences in
  `evaluation/bootstrap.py`.
- [x] Shuffled-k-fold leakage control versus purged walk-forward in
  `evaluation/controls.py`.
- [x] N0/N1 null calibration and P1/P2 planted-signal power scenarios with
  committed `reports/phase1_lab.json` and `scripts/run_phase1_lab.py`.
- [x] Full Phase 1 runtime/memory benchmark for features and vectorizations;
  the H2 backend decision is already recorded as `secondary_only` in
  `reports/phase1_benchmark.json` (see P1.2).
- [x] Benchmark records `garch_status: "deferred"` and no GARCH fit timing.

### P1.8 — Reports and review

- [x] Write `reports/phase1_synthetic.md`.
- [x] Commit schema, lab and benchmark JSON artifacts.
- [x] Run full pytest/ruff checks.
- [x] TDA Architect, Quant Developer and Financial Validator sign-off
  (all approved 2026-12-26; G8 closed locally; hosted CI pending initial
  remote push).

### Phase 1 exit gates

- [x] G1 repository/dependency hygiene (verified locally: Python >=3.15,
  pinned requirements, mypy/ruff/pytest green; first GitHub Actions CI run
  pending initial remote push).
- [x] G2 topological oracle matrix.
- [x] G3 embedding diagnostics (Takens/AMI/FNN oracles, alignment and
  selection-isolation tests green locally; Cao E1/E2 omitted).
- [x] G4 frozen causal feature contract.
- [x] G5 baseline/CSD contract.
- [x] G6 null calibration and negative controls.
- [x] G7 runtime and resource budget.
- [x] G8 three-role review and report (all three sign-offs recorded 2026-12-26; G8 closed locally).

---

## Phase 2 — Market feature generation and freeze (complete locally)

Starts only after all Phase 1 gates pass. P2.0–P2.3 completed locally on the
frozen snapshot; no market predictive evaluation was part of the Phase 2
feature-freeze work. The separate Phase 3 evaluation is recorded below.

- [x] Freeze the data snapshot and record hashes/row counts before any market
  TDA computation (`reports/phase2_snapshot.json`,
  `reports/phase2_episodes.csv`; commit `03cd86d`).
- [x] Run the frozen feature contract on `^GSPC` at the primary daily stride
  with per-fold AMI/FNN `(d, tau)` selected on training rows only and locked
  for test (`reports/phase2_fold_parameters.csv`).
- [x] Generate the full baseline suite on the Quant500 panel.
- [x] Generate topological features with the frozen primary configuration;
  no test-period tuning.
- [x] Build causal earnings-conditioned exploratory features and controls
  (`earnings_features.parquet`, `tier="exploratory"`,
  `primary_test_allowed=false`).
- [x] Audit row masks `B` vs `B + T_primary` and earnings masks, warm-up losses
  and missingness across folds (`reports/phase2_audit.json`).
- [x] Write `reports/phase2_features.md`, freeze the feature/data version and
  output manifest (`reports/phase2_feature_manifest.json`; processed tables
  under `data/processed/phase2/` outside Git).

The `arquiteto` TDA review and independent `revisor` audit ran after the
initial provider free-usage limit and their findings were resolved: strict
known-by-close earnings rule, `is_locked_test_row`, manifest metadata
correction, defensive date validation, integration-test coverage and change
control `ANALYSIS_PLAN` 1.0.2 formalizing the 252-session rolling peak. Final
`revisor` verdict at `72be1b6`: **APROVADO** (Financial Validator); gate
`bash scripts/check.sh` green.

---

## Phase 3 — Walk-forward evaluation and reporting

**Evaluation executed 2026-12-28; H1 `REJECTED`; closed as a negative result on
2026-12-29.** The exact primary result is
`Delta_PR_AUC=-0.011618485928132971` with 95% CI
`[-0.028621449025596712, -0.00023579240825819702]`. The independent audit of
Recorte 1 (canonical provenance) is **APROVADO** at `ef1f594`; Phase 3 G5
remains `NOT_ESTABLISHED` (`g5=false`), and the phase is not approved.

- [x] Evaluate baseline versus baseline + primary TDA block with purged
  expanding walk-forward and the frozen logistic model.
- [x] Report pooled out-of-sample metrics and moving-block bootstrap confidence
  intervals (`reports/phase3_report.md`).
- [x] Run shuffled-split, label-permutation and surrogate negative controls.
- [x] Produce episode-level detected/missed and lead/lag tables.
- [x] Run the pre-specified sensitivity analyses separately.
- [x] Write the final evaluation report with the H1 decision per the frozen
  `docs/ANALYSIS_PLAN.md`.
- [x] Record execution environment, seeds, frozen-input hashes and output
  hashes in `reports/phase3_run_manifest.json`.
- [x] Resolve canonical run provenance through an independent audit of Recorte
  1 (`ef1f594`); the original G5 remains `NOT_ESTABLISHED` (legacy `g5=true`
  is not a valid PASS).
- [x] Evaluate whether to pursue a prospective confirmatory G5 run: declined
  on 2026-12-29; archive the negative result without changing H1 or G5.

---

## Later / backlog

- [ ] Cross-sectional correlation-network TDA as an exploratory extension.
- [ ] H2 and persistence images if Phase 1 benchmarks justify them.
- [ ] Deferred GARCH(1,1) secondary baseline (P1.6 gate decision: deferred;
  requires approved dependency/portability review and change control) and
  additional volatility/correlation baselines.
- [ ] Strategy/backtest and dashboard work, only after the scientific result
  is settled.
- [x] Public release packaging (MIT license, negative-result summary, canonical
  evidence paths, no redistributed data).
- [ ] Citation metadata (for example `CITATION.cff`) and hosted CI confirmation
  after the first remote push.
