"""Feature: Phase 1 final report, documentation transitions and gate sign-offs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase1_synthetic.md"
RESULTS_DOC = ROOT / "docs" / "PHASE1_RESULTS.md"


def _squash(text: str) -> str:
    return " ".join(text.split())


def _load_strict_json(relative: str) -> dict[str, Any]:
    def reject_constant(value: str) -> Any:
        raise AssertionError(f"non-standard JSON constant {value!r} in {relative}")

    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8"),
        parse_constant=reject_constant,
    )


def _f1(value: float) -> str:
    return f"{value:.1f}"


def _f2(value: float) -> str:
    return f"{value:.2f}"


def _f3(value: float) -> str:
    return f"{value:.3f}"


def _f4(value: float) -> str:
    return f"{value:.4f}"


def _f6(value: float) -> str:
    return f"{value:.6f}"


def _report_text() -> str:
    assert REPORT.is_file(), f"missing Phase 1 report: {REPORT.relative_to(ROOT)}"
    return REPORT.read_text(encoding="utf-8")


def _signoff_row(report: str, role: str) -> str:
    rows = [
        line
        for line in report.splitlines()
        if line.lstrip().startswith("|") and role in line and line.lstrip().startswith(f"| {role}")
    ]
    assert len(rows) == 1, f"expected exactly one sign-off row for {role}, found {len(rows)}"
    return rows[0]


def test_phase1_synthetic_report_exists_and_covers_required_content() -> None:
    """Given the Phase 1 report path.
    When the report text is inspected.
    Then it exists, is substantive, covers methods, oracle matrix, calibration,
    controls, benchmark, H2 decision, limitations, reproduction and sign-offs,
    discloses deferred/omitted/secondary items, and notes pending hosted CI.
    """
    text = _report_text()
    squashed = _squash(text)
    lowered = squashed.lower()
    assert len(squashed) > 4000

    for token in (
        "methods",
        "oracle matrix",
        "n0",
        "n1",
        "p1",
        "p2",
        "seed",
        "bootstrap",
        "failure",
        "negative control",
        "shuffled",
        "label permutation",
        "surrogate",
        "phase_randomized",
        "iaaft",
        "moving_block_bootstrap",
        "benchmark",
        "h2",
        "secondary_only",
        "limitation",
        "reproduc",
        "sign-off",
        "tda architect",
        "quant developer",
        "financial validator",
        "no market tda",
        "synthetic",
    ):
        assert token in lowered, f"report missing required coverage token {token!r}"

    for token in (
        "garch",
        "deferred",
        "cao e1/e2",
        "omitted",
        "persistence image",
        "exploratory",
        "splitter",
        "train_years=1",
        "test_months=3",
        "embargo_days=5",
        "purge_days=25",
        "720",
        "252",
    ):
        assert token in lowered, f"report missing mandatory limitation token {token!r}"
    assert "5-year" in lowered or "five-year" in lowered

    assert "hosted" in lowered and "pending" in lowered
    assert "initial remote push" in lowered

    for artifact in (
        "reports/phase1_feature_schema.json",
        "reports/phase1_lab.json",
        "reports/phase1_benchmark.json",
        "docs/PHASE1_PLAN.md",
    ):
        assert artifact in squashed, f"report does not reference {artifact}"


def test_phase1_report_cross_checks_feature_schema_json() -> None:
    """Given the frozen feature schema JSON and the Phase 1 report.
    When schema metadata and tiers are compared with report statements.
    Then the schema version, protocol, 43-column tier split, primary names and
    aliases are stated accurately from the artifact.
    """
    schema = _load_strict_json("reports/phase1_feature_schema.json")
    columns = schema["columns"]
    assert schema["schema_version"] == "1.1.0"
    assert schema["protocol_version"] == "1.0.1"
    assert len(schema["feature_order"]) == len(columns) == 43

    tiers: dict[str, list[str]] = {}
    for column in columns:
        tiers.setdefault(column["tier"], []).append(column["name"])
    assert {tier: len(names) for tier, names in tiers.items()} == {
        "primary": 4,
        "secondary": 36,
        "exploratory": 3,
    }
    assert tiers["primary"] == [
        "h1_landscape_l2_norm",
        "h1_landscape_l2_norm_z",
        "h1_wasserstein2_prev",
        "h1_wasserstein2_prev_z",
    ]
    assert set(tiers["exploratory"]) == {
        "h1_persistence_image_sum",
        "h1_persistence_image_l2_norm",
        "h1_persistence_image_max",
    }
    assert schema["name_aliases"] == {
        "h1_homological_derivative": "h1_wasserstein2_prev",
        "h1_homological_derivative_z": "h1_wasserstein2_prev_z",
    }

    lowered = _squash(_report_text()).lower()
    for token in (
        "1.1.0",
        "1.0.1",
        "43",
        "4 primary",
        "36 secondary",
        "3 exploratory",
        "h1_landscape_l2_norm",
        "h1_landscape_l2_norm_z",
        "h1_wasserstein2_prev",
        "h1_wasserstein2_prev_z",
        "h1_homological_derivative",
        "h1_homological_derivative_z",
        "h1_persistence_image_sum",
        "h1_persistence_image_l2_norm",
        "h1_persistence_image_max",
        "exploratory",
    ):
        assert token in lowered, f"report missing schema token {token!r}"


def test_phase1_report_cross_checks_lab_scenarios_json() -> None:
    """Given the calibration lab JSON and the Phase 1 report.
    When scenario seeds, thresholds, uncertainties, failures and metrics are compared.
    Then report statements are computed from the JSON and disclose P1 decision semantics.
    """
    lab = _load_strict_json("reports/phase1_lab.json")
    assert lab["protocol_version"] == "1.0.1"
    assert lab["master_seed"] == 20261224
    assert lab["all_passed"] is True
    assert lab["config"]["scenario_n"] == 720
    assert lab["config"]["seeds"] == {"N0": 100, "N1": 100, "P1": 50, "P2": 50}
    assert lab["config"]["bootstrap_block_length"] == 60
    assert lab["config"]["bootstrap_n_replicates"] == 5000
    assert lab["config"]["bootstrap_seed"] == 20261219
    assert lab["config"]["bootstrap_alpha"] == 0.05
    assert lab["thresholds"] == {
        "nominal_alpha": 0.05,
        "max_false_positive_rate": 0.1,
        "min_power": 0.8,
        "min_delta_pr_auc": 0.01,
    }
    splitter = lab["config"]["splitter"]
    assert splitter["train_years"] == 1
    assert splitter["test_months"] == 3
    assert splitter["embargo_days"] == 5
    assert splitter["horizon_days"] == 20
    assert splitter["min_train_days"] == 100
    assert splitter["expanding"] is True
    assert splitter["purge_days"] == 25

    lowered = _squash(_report_text()).lower()
    report_lines = _report_text().splitlines()
    assert str(lab["master_seed"]) in lowered
    assert str(lab["config"]["bootstrap_seed"]) in lowered
    assert "block length 60" in lowered
    assert "5000" in lowered
    assert _f1(lab["runtime_seconds"]) in lowered
    assert _f2(lab["thresholds"]["nominal_alpha"]) in lowered
    assert _f2(lab["thresholds"]["max_false_positive_rate"]) in lowered
    assert _f2(lab["thresholds"]["min_power"]) in lowered
    assert _f2(lab["thresholds"]["min_delta_pr_auc"]) in lowered

    for scenario in ("N0", "N1", "P1", "P2"):
        payload = lab["scenarios"][scenario]
        assert payload["pass"] is True
        assert payload["failures"] == []
        assert payload["n_seeds"] == len(payload["seeds"]) == len(payload["per_seed"])
        assert all(entry.get("failure") is None for entry in payload["per_seed"])
        seeds = payload["seeds"]
        assert str(seeds[0]) in lowered
        assert str(seeds[-1]) in lowered
        assert f"{payload['n_seeds']} seeds" in lowered

        metrics = payload["metrics"]
        row = next(line for line in report_lines if line.startswith(f"| {scenario} |"))
        row_tokens = (
            str(seeds[0]),
            str(seeds[-1]),
            f"{payload['n_seeds']} seeds",
            _f4(metrics["mean_delta_pr_auc"]),
            _f4(metrics["mean_bootstrap_ci_low"]),
            _f4(metrics["mean_bootstrap_ci_high"]),
            _f4(metrics["mean_event_rate"]),
            _f2(metrics["false_positive_rate"]),
            _f2(metrics["power"]),
            _f2(metrics["chance_ci_inclusion_rate"]),
            _f2(metrics["mean_bootstrap_valid_replicates"]),
        )
        for token in row_tokens:
            assert token in row, f"{scenario} table row missing metric token {token!r}"
        assert str(int(metrics["mean_test_rows"])) in lowered

    p1 = lab["scenarios"]["P1"]["metrics"]
    assert _f2(p1["mean_lead_time"]) in lowered
    p2 = lab["scenarios"]["P2"]["metrics"]
    assert p2["attribution_sanity"] is True
    assert "attribution_sanity" in lowered and "true" in lowered
    assert _f4(p2["baseline_skill_over_event_rate"]) in lowered

    assert any(
        phrase in lowered
        for phrase in (
            "not a false-positive rate",
            "planted alternative",
            "decision-positive",
        )
    )
    assert any(phrase in lowered for phrase in ("failures: none", "no failures", "0 failures"))


def test_phase1_report_discloses_zero_event_seeds_and_mixed_denominators() -> None:
    """Given the calibration lab per-seed records and the Phase 1 report.
    When zero-event seeds, effective denominators and P2 attribution skill are checked.
    Then the report lists every excluded zero-event seed, valid-seed means and the
    mixed-denominator provenance of the recorded P2 baseline-skill diagnostic.
    """
    lab = _load_strict_json("reports/phase1_lab.json")
    report = _report_text()
    lowered = _squash(report).lower()

    expected_zero = {
        "N1": [20262236, 20262238, 20262250, 20262289, 20262293, 20262294],
        "P2": [20264238],
    }
    valid_counts = {"N1": 94, "P2": 49}
    for scenario, zero_seeds in expected_zero.items():
        payload = lab["scenarios"][scenario]
        per_seed = payload["per_seed"]
        observed_zero = [entry["seed"] for entry in per_seed if entry["event_rate"] == 0.0]
        assert observed_zero == zero_seeds
        assert len(zero_seeds) == payload["n_seeds"] - valid_counts[scenario]
        assert f"{len(zero_seeds)}/{payload['n_seeds']} seed" in lowered
        for entry in per_seed:
            if entry["seed"] in zero_seeds:
                assert entry["delta_pr_auc"] is None
                assert entry["failure"] is None
        for seed in zero_seeds:
            assert str(seed) in report

        valid_entries = [entry for entry in per_seed if entry["delta_pr_auc"] is not None]
        assert len(valid_entries) == valid_counts[scenario]
        assert f"{len(valid_entries)} valid seeds" in lowered

        all_valid_replicates = sum(e["n_valid_replicates"] for e in per_seed) / len(per_seed)
        valid_only_replicates = sum(e["n_valid_replicates"] for e in valid_entries) / len(
            valid_entries
        )
        valid_event_rate = sum(e["event_rate"] for e in valid_entries) / len(valid_entries)
        assert _f2(all_valid_replicates) in lowered
        assert _f2(valid_only_replicates) in lowered
        assert _f4(valid_event_rate) in lowered

    p2 = lab["scenarios"]["P2"]
    p2_metrics = p2["metrics"]
    p2_valid = [entry for entry in p2["per_seed"] if entry["delta_pr_auc"] is not None]
    common_skill = sum(e["baseline_pr_auc"] for e in p2_valid) / len(p2_valid) - sum(
        e["event_rate"] for e in p2_valid
    ) / len(p2_valid)
    assert _f4(p2_metrics["baseline_skill_over_event_rate"]) in lowered
    assert _f4(common_skill) in lowered
    assert "mixed-denominator diagnostic" in lowered
    assert "controlled p1.7 follow-up" in lowered


def test_phase1_report_cross_checks_negative_controls_json() -> None:
    """Given the lab negative controls and the Phase 1 report.
    When shuffled-split, label-permutation and surrogate outcomes are compared.
    Then controls pass with JSON-derived numbers and all three surrogate methods appear.
    """
    controls = _load_strict_json("reports/phase1_lab.json")["controls"]
    for name in ("shuffled_kfold", "label_permutation", "surrogates"):
        assert controls[name]["passed"] is True
        assert controls[name]["failures"] == []

    shuffled = controls["shuffled_kfold"]
    permutation = controls["label_permutation"]
    surrogates = controls["surrogates"]
    assert set(surrogates["methods"]) == {
        "iaaft",
        "moving_block_bootstrap",
        "phase_randomized",
    }
    for method in surrogates["methods"]:
        payload = surrogates["per_method"][method]
        assert payload["passed"] is True
        assert payload["per_seed"]
        assert all(entry["failure"] is None for entry in payload["per_seed"])

    lowered = _squash(_report_text()).lower()
    expected = [
        _f3(shuffled["leaky_roc_auc"]),
        _f3(shuffled["purged_roc_auc"]),
        _f3(shuffled["separation"]),
        _f4(permutation["mean_pr_auc"]),
        _f4(permutation["mean_roc_auc"]),
        f"{permutation['n_seeds']} seeds",
    ]
    for method in surrogates["methods"]:
        expected.append(method)
        expected.append(_f4(surrogates["per_method"][method]["mean_delta_pr_auc"]))
    for token in expected:
        assert token in lowered, f"report missing control token {token!r}"
    assert any(phrase in lowered for phrase in ("failures: none", "no failures", "0 failures"))


def test_phase1_report_cross_checks_benchmark_and_h2_json() -> None:
    """Given the benchmark JSON and the Phase 1 report.
    When H2 decision, timings, extrapolations, memory methodology and versions are compared.
    Then report statements match the artifact and keep H2 secondary-only and GARCH deferred.
    """
    benchmark = _load_strict_json("reports/phase1_benchmark.json")
    assert benchmark["h2_decision"] == "secondary_only"
    assert benchmark["h2_oracles_passed"] is True
    assert benchmark["budget_seconds_per_case"] == 5.0
    assert benchmark["within_budget"] is True
    assert benchmark["primary_extraction_budget_seconds"] == 900.0
    assert benchmark["garch_status"] == "deferred"

    lowered = _squash(_report_text()).lower()
    for token in (
        "secondary_only",
        "h2_oracles_passed",
        _f1(benchmark["budget_seconds_per_case"]),
        "6,000",
        str(int(benchmark["primary_extraction_budget_seconds"])),
        "isolated_subprocess_vmhwm",
        "warmup_performed",
        "warmup_delta_mb",
        "native_peak_delta_mb",
        "ru_maxrss",
        "informational",
        "max(python_tracemalloc_peak_mb, native_peak_delta_mb, 1e-6)",
        "garch_status",
        "deferred",
        "feature_battery_seconds",
        "persistence_image_seconds",
    ):
        assert token in lowered, f"report missing benchmark token {token!r}"

    for timing in benchmark["benchmarks_seconds"].values():
        assert _f6(timing) in lowered
    extrapolation = benchmark["extrapolation"]
    for stride in (1, 5, 10):
        assert _f3(extrapolation[f"stride_{stride}_seconds"]) in lowered

    for dimension in ("d3", "d5"):
        window = benchmark["window_benchmarks"][dimension]
        for timing in window["timings"].values():
            assert _f6(timing["median_seconds"]) in lowered
            assert _f6(timing["p95_seconds"]) in lowered
        for maxdim in (0, 1):
            memory = window["memory"][f"maxdim_{maxdim}"]
            assert memory["measurement_method"] == "isolated_subprocess_vmhwm"
            assert memory["warmup_performed"] is True
            for field in ("warmup_delta_mb", "native_peak_delta_mb", "legacy_memory_mb"):
                assert _f6(memory[field]) in lowered

    for version in benchmark["package_versions"].values():
        assert version in lowered


def test_phase1_report_records_three_roles_signoffs() -> None:
    """Given the Phase 1 report sign-off section.
    When the three role rows are parsed.
    Then all three roles are approved on 2026-12-26, no verifier is blocked,
    and the report records local gate closure with scope evidence.
    """
    report = _report_text()
    for role in ("TDA Architect", "Quant Developer", "Financial Validator"):
        row = _signoff_row(report, role)
        cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
        assert len(cells) == 4, f"sign-off row for {role} must have four cells"
        assert cells[0] == role
        assert cells[1] == "APPROVED"
        assert cells[2] == "2026-12-26"
        assert "PENDING" not in cells[1].upper()
        assert "BLOCKED" not in row.upper()
        assert cells[3]

    lowered = _squash(report).lower()
    assert "g1–g8 pass" in lowered
    assert "closes phase 1 and gate g8" in lowered
    assert "phase 2 has not started" in lowered
    for token in (
        "conventions",
        "oracles",
        "embedding",
        "takens",
        "null",
        "planted",
        "architecture",
        "determinism",
        "baseline",
        "csd",
        "lead",
        "lag",
    ):
        assert token in lowered, f"report missing sign-off scope token {token!r}"


def test_phase1_docs_record_phase1_status_and_gate_state() -> None:
    """Given Phase 1 status docs after P1.8 closure.
    When the status, roadmap, plan, results page and README are inspected.
    Then P1.8 is complete, all three role sign-offs are recorded, and G1-G8
    pass locally while hosted CI remains pending the initial remote push.
    """
    assert RESULTS_DOC.is_file(), "docs/PHASE1_RESULTS.md is missing"
    results = _squash(RESULTS_DOC.read_text(encoding="utf-8")).lower()
    for token in (
        "reports/phase1_synthetic.md",
        "reports/phase1_feature_schema.json",
        "reports/phase1_lab.json",
        "reports/phase1_benchmark.json",
        "secondary_only",
        "no market tda",
        "synthetic",
        "2026-12-26",
        "financial validator",
        "complete locally",
        "g1–g8 pass locally",
        "pending",
    ):
        assert token in results, f"PHASE1_RESULTS.md missing {token!r}"

    plan = _squash((ROOT / "docs" / "PHASE1_PLAN.md").read_text(encoding="utf-8"))
    plan_lower = plan.lower()
    assert "Status: **complete**" in plan
    assert "Status: **in progress**" not in plan
    assert "Status: **planned**" not in plan
    assert "p1.8 pending" not in plan_lower
    assert "g2 remains to be closed" not in plan_lower
    assert "g2 and g3 pass locally" in plan_lower
    assert "g1–g8 pass locally" in plan_lower
    assert "`truncated=True`" in plan
    assert "cap it at `threshold`" in plan
    assert "financial validator" in plan_lower and "pending" in plan_lower

    testing = _squash((ROOT / "docs" / "TESTING.md").read_text(encoding="utf-8"))
    assert "code baseline commit `9f5cd76`" in testing
    assert "code baseline commit `a8f5f4d`" in testing
    assert "documentation and hygiene tests" in testing

    todo = (ROOT / "TODO.md").read_text(encoding="utf-8")
    todo_lower = todo.lower()
    p18 = todo.split("### P1.8", 1)[1].split("### Phase 1 exit gates", 1)[0]
    assert p18.count("- [x]") >= 4
    assert p18.count("- [ ]") == 0
    gates = todo.split("### Phase 1 exit gates", 1)[1].split("---", 1)[0]
    for gate in ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"):
        assert f"- [x] {gate}" in gates, f"TODO gate {gate} is not checked"
    assert "pending initial remote push" in gates.lower()
    assert "p1.8 pending" not in todo_lower
    assert re.search(r"\(\d+ passing\)", todo) is None

    raw_status = (ROOT / "docs" / "PROJECT_STATUS.md").read_text(encoding="utf-8")
    status = _squash(raw_status)
    status_lower = status.lower()
    p18_line = next(line for line in raw_status.splitlines() if "P1.8 —" in line)
    assert "Complete" in p18_line
    g2_line = next(line for line in raw_status.splitlines() if line.startswith("| G2"))
    g8_line = next(line for line in raw_status.splitlines() if line.startswith("| G8"))
    assert "Passed locally" in g2_line
    assert "Passed locally" in g8_line
    assert "phase 1 is complete locally" in status_lower
    assert "g1–g8 pass locally" in status_lower
    assert "hosted" in status_lower and "pending" in status_lower

    for name, text in (
        ("CONTEXT.md", (ROOT / "CONTEXT.md").read_text(encoding="utf-8")),
        ("README.md", (ROOT / "README.md").read_text(encoding="utf-8")),
    ):
        flat = _squash(text)
        low = flat.lower()
        assert "p1.8 is pending" not in low, name
        assert "phase 1 — in progress" not in low, name
        assert "phase 1 (active)" not in low, name
        assert "phase 1 (complete locally)" in low or "phase 1 — complete locally" in low, name
        assert "g1–g8 pass locally" in low, name
        assert "financial validator" in low and "sign-offs" in low and "2026-12-26" in low, name
        assert "hosted" in low and "pending" in low and "initial remote push" in low, name
        assert "no market tda" in low, name
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/PHASE1_RESULTS.md" in readme


def test_phase1_report_and_docs_avoid_unsupported_market_and_ci_claims() -> None:
    """Given the Phase 1 report and status documents.
    When unsupported claims are searched.
    Then they state synthetic-only scope and pending hosted CI rather than false validation claims.
    """
    paths = (
        "reports/phase1_synthetic.md",
        "docs/PHASE1_RESULTS.md",
        "docs/PROJECT_STATUS.md",
        "CONTEXT.md",
        "TODO.md",
        "README.md",
        "docs/PHASE1_PLAN.md",
    )
    forbidden = (
        "hosted ci passed",
        "github actions passed",
        "ci is green on github",
        "market validation passed",
        "validated on market",
        "market tda result computed",
        "h2 is primary",
        "h2 is in the primary",
        "h2 belongs in the primary",
        "garch(1,1) is implemented",
        "garch was estimated",
        "cao e1/e2 computed",
    )
    for relative in paths:
        text = _squash((ROOT / relative).read_text(encoding="utf-8")).lower()
        for phrase in forbidden:
            assert phrase not in text, f"{relative} makes unsupported claim {phrase!r}"

    report = _squash(_report_text()).lower()
    assert (
        "synthetic validation only" in report
        or "does not validate the method in the market" in report
    )
    assert "no market tda" in report
    assert "first hosted" in report
    assert "pending" in report


def test_phase1_report_reproduction_commands_are_documented() -> None:
    """Given the Phase 1 report.
    When reproduction commands are inspected.
    Then check, lab, benchmark, schema export and pytest commands are documented
    without claiming run_phase1_lab.py generates the report.
    """
    report = _report_text()
    for command in (
        "bash scripts/check.sh",
        "python scripts/run_phase1_lab.py",
        "python scripts/benchmark_topology.py",
        "python -m pytest -q",
        "export_feature_schema('reports/phase1_feature_schema.json')",
    ):
        assert command in report, f"report missing reproduction command {command!r}"

    lowered = _squash(report).lower()
    assert "run_phase1_lab.py writes reports/phase1_synthetic.md" not in lowered
    assert "generates reports/phase1_synthetic.md" not in lowered
