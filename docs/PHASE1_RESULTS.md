# Phase 1 Results — Synthetic Validation and Gate Closure

Date: 2026-12-26  
Status: Phase 1 complete locally — G1–G8 pass locally; hosted CI pending the
initial remote push. All three role sign-offs are recorded.

This short results page links the consolidated Phase 1 synthetic report:
[`reports/phase1_synthetic.md`](../reports/phase1_synthetic.md). It summarizes
only synthetic validation: at Phase 1 closure no market TDA result had been
computed or interpreted, and Phase 2 features were frozen later in
[`reports/phase2_features.md`](../reports/phase2_features.md) without any
market predictive evaluation.

Tracked artifacts:

- [`reports/phase1_feature_schema.json`](../reports/phase1_feature_schema.json)
  — frozen feature contract schema `1.1.0` (protocol `1.0.1`, 4 primary,
  36 secondary, 3 exploratory columns).
- [`reports/phase1_lab.json`](../reports/phase1_lab.json) — N0/N1/P1/P2
  calibration lab, negative controls and aligned per-seed records.
- [`reports/phase1_benchmark.json`](../reports/phase1_benchmark.json) —
  runtime/memory benchmark, 6,000-window extrapolation and H2 decision
  (`secondary_only`).
- [`docs/PHASE1_PLAN.md`](PHASE1_PLAN.md) — completed Phase 1 plan and gates.

Exit gates G1–G8 pass locally, with G1's hosted GitHub Actions confirmation
pending the first remote push. The Financial Validator sign-off (2026-12-26)
closes G8 locally on the documented synthetic evidence; GARCH(1,1) remains
deferred, Cao E1/E2 remain omitted, H2 stays `secondary_only`, and persistence
images remain secondary/exploratory. The local verification command is
`bash scripts/check.sh`.
