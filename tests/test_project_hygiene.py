"""Feature: Repository hygiene, tooling and documentation contract tests."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import re
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent


def test_bdd_docstrings_hygiene() -> None:
    """Given all test modules under tests/**/test_*.py.
    When module and test_* function AST docstrings are parsed.
    Then every module docstring starts with 'Feature:' and every test_*
    docstring contains Given, When, and Then.
    """
    missing_feature: list[str] = []
    missing_gwt: list[str] = []

    for path in sorted(TESTS_DIR.rglob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module_doc = (ast.get_docstring(tree) or "").lstrip()
        if not module_doc.startswith("Feature:"):
            missing_feature.append(str(path.relative_to(TESTS_DIR.parent)))

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                "test_"
            ):
                func_doc = ast.get_docstring(node) or ""
                if not all(token in func_doc for token in ("Given", "When", "Then")):
                    missing_gwt.append(f"{path.relative_to(TESTS_DIR.parent)}::{node.name}")

    assert not missing_feature, f"Modules missing 'Feature:' docstring: {missing_feature}"
    assert not missing_gwt, f"Test functions missing Given/When/Then: {missing_gwt}"


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_ci_workflow_installs_pinned_lock_and_supported_pythons() -> None:
    """Given pyproject.toml and the CI workflow.
    When Python support and CI commands are inspected.
    Then requires-python includes 3.15 and excludes 3.14, the matrix is 3.15, and
    the pinned install and quality gate commands are present.
    """
    pyproject = _pyproject()
    requires_python = pyproject["project"]["requires-python"]
    assert "3.15" in requires_python
    assert "3.14" not in requires_python

    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    assert workflow.exists(), "CI workflow is missing"
    text = workflow.read_text(encoding="utf-8")

    matrix_match = re.search(r"python-version:\s*\[([^\]]+)\]", text)
    assert matrix_match is not None, "CI workflow has no Python matrix"
    versions = re.findall(r'["\']([0-9]+\.[0-9]+)["\']', matrix_match.group(1))
    assert versions == ["3.15"]

    for command in (
        "pip install -r requirements.txt",
        "pip install -e",
        "pip check",
        "ruff check .",
        "ruff format --check .",
        "mypy src",
        "pytest",
    ):
        assert command in text, command


def test_local_check_script_documents_pinned_install_and_runs_gates() -> None:
    """Given scripts/check.sh.
    When its contents are inspected.
    Then it contains the pinned requirements install, pip check, and the ruff, pytest and
    mypy gate commands.
    """
    script = ROOT / "scripts" / "check.sh"
    assert script.exists(), "scripts/check.sh is missing"
    text = script.read_text(encoding="utf-8")

    assert "pip install -r requirements.txt" in text
    assert "pip check" in text
    for command in (
        "ruff check .",
        "ruff format --check .",
        "pytest",
        "mypy src",
    ):
        assert command in text, command


def test_legacy_root_scripts_are_removed() -> None:
    """Given the repository root.
    When legacy script paths are checked.
    Then fetch_ohlcv_data.py and extract_earnings_data.py do not exist.
    """
    assert not (ROOT / "fetch_ohlcv_data.py").exists()
    assert not (ROOT / "extract_earnings_data.py").exists()


def test_scripts_do_not_mutate_sys_path() -> None:
    """Given every Python script in scripts/.
    When its contents are searched.
    Then none of them contain a sys.path mutation.
    """
    for path in sorted((ROOT / "scripts").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "sys.path" not in text, f"{path.name} mutates sys.path"


def test_console_entry_points_resolve_to_callables() -> None:
    """Given the console scripts declared in pyproject.toml.
    When each entry point is imported.
    Then the expected entry points are declared and every target resolves to a callable.
    """
    scripts = _pyproject()["project"]["scripts"]
    expected = {
        "tda-build-dataset",
        "tda-fetch-market",
        "tda-extract-earnings",
        "tda-fetch-ohlcv",
        "tda-make-manifest",
    }
    assert expected.issubset(set(scripts))

    for name, target in scripts.items():
        module_name, function_name = target.split(":", 1)
        module = importlib.import_module(module_name)
        assert callable(getattr(module, function_name)), name


def test_gitignore_is_clean_and_data_readme_exists() -> None:
    """Given .gitignore and the data directory.
    When they are inspected.
    Then no MyPiT ignores remain, .hypothesis/ is ignored, and data/README.md exists.
    """
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "MyPiT" not in gitignore
    assert "mypit/" not in gitignore
    assert ".hypothesis/" in gitignore
    assert (ROOT / "data" / "README.md").exists()


def test_data_docs_only_reference_existing_scripts_and_commands() -> None:
    """Given docs/DATA.md.
    When its script references and commands are checked.
    Then legacy script names are absent, every referenced script path exists, and the
    canonical pipeline commands are documented.
    """
    text = (ROOT / "docs" / "DATA.md").read_text(encoding="utf-8")

    assert "fetch_ohlcv_data.py" not in text
    assert "extract_earnings_data.py" not in text
    for script in re.findall(r"scripts/[A-Za-z0-9_./-]+\.(?:py|sh)", text):
        assert (ROOT / script).exists(), f"docs/DATA.md references missing {script}"
    for command in (
        "scripts/build_dataset.py",
        "scripts/fetch_market_data.py",
        "scripts/make_data_manifest.py",
    ):
        assert command in text


def test_data_docs_mention_phase1_artifacts_and_check_script() -> None:
    """Given docs/DATA.md.
    When it is searched for Phase 1 tooling.
    Then the benchmark report path, benchmark script and check script are all mentioned.
    """
    text = (ROOT / "docs" / "DATA.md").read_text(encoding="utf-8")
    for token in (
        "reports/phase1_benchmark.json",
        "scripts/benchmark_topology.py",
        "scripts/check.sh",
    ):
        assert token in text, token


def test_todo_does_not_hardcode_stale_test_count() -> None:
    """Given TODO.md.
    When it is searched.
    Then it contains no hardcoded '(N passing)' test count.
    """
    text = (ROOT / "TODO.md").read_text(encoding="utf-8")
    assert re.search(r"\(\d+ passing\)", text) is None


def test_todo_places_feature_contract_in_p15() -> None:
    """Given TODO.md.
    When the P1.0 and P1.5 sections are compared.
    Then the frozen feature contract and schema report are planned under P1.5 and not P1.0.
    """
    text = (ROOT / "TODO.md").read_text(encoding="utf-8")
    p10 = text.split("### P1.0", 1)[1].split("### P1.1", 1)[0]
    p15 = text.split("### P1.5", 1)[1].split("### P1.6", 1)[0]
    assert "frozen feature contract" not in p10.lower()
    assert "frozen feature contract" in p15.lower()
    assert "reports/phase1_feature_schema.json" in p15


def test_phase1_benchmark_records_h2_decision() -> None:
    """Given reports/phase1_benchmark.json.
    When it is parsed.
    Then it records an acceptable H2 decision, passing H2 oracles, and benchmark timings.
    """
    path = ROOT / "reports" / "phase1_benchmark.json"
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["h2_decision"] in {"secondary_only", "off"}
    assert payload["h2_oracles_passed"] is True
    assert payload["benchmarks_seconds"]


@pytest.mark.integration
def test_committed_reports_provenance_is_relative_and_matches_manifest() -> None:
    """Given the committed data quality report and data manifest.
    When their provenance is checked.
    Then the manifest path is relative and its recorded SHA-256 matches the manifest bytes.
    """
    report_path = ROOT / "reports" / "data_quality.json"
    manifest_path = ROOT / "data" / "manifest.json"
    if not report_path.exists() or not manifest_path.exists():
        pytest.skip("local reports/manifest snapshot not present")

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    provenance = payload["provenance"]
    recorded_path = provenance["manifest_path"]
    assert not Path(recorded_path).is_absolute()
    assert str(ROOT) not in recorded_path
    assert provenance["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()


REQUIRED_DOCS = (
    "README.md",
    "docs/ARCHITECTURE.md",
    "docs/TESTING.md",
    "docs/PROJECT_STATUS.md",
)


def test_required_project_docs_exist_and_are_linked() -> None:
    """Given the required project documents.
    When existence and links are checked.
    Then all four files exist and CONTEXT.md and TODO.md each reference every required
    document.
    """
    for relative in REQUIRED_DOCS:
        assert (ROOT / relative).is_file(), f"missing project document: {relative}"
    for name in ("CONTEXT.md", "TODO.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for relative in REQUIRED_DOCS:
            assert relative in text, f"{name} does not link {relative}"


def test_readme_documents_entry_points_and_doc_index() -> None:
    """Given README.md.
    When its contents are inspected.
    Then it names every declared console entry point and links every indexed documentation
    file.
    """
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in _pyproject()["project"]["scripts"]:
        assert name in text, f"README.md does not document entry point {name}"
    for relative in (
        "docs/ARCHITECTURE.md",
        "docs/TESTING.md",
        "docs/PROJECT_STATUS.md",
        "docs/ANALYSIS_PLAN.md",
        "docs/PHASE1_PLAN.md",
        "docs/DATA.md",
        "docs/INSPIRATIONS.md",
        "AGENTS.md",
        "CONTEXT.md",
        "TODO.md",
    ):
        assert relative in text, f"README.md does not link {relative}"


def test_phase1_plan_header_reflects_completed_status() -> None:
    """Given docs/PHASE1_PLAN.md.
    When its status header is checked.
    Then it reflects completed status and omits stale planned/in-progress and test-count text.
    """
    text = (ROOT / "docs" / "PHASE1_PLAN.md").read_text(encoding="utf-8")
    assert "Status: **planned**" not in text
    assert "72 passing tests" not in text
    assert "Status: **in progress**" not in text
    assert "Status: **complete**" in text


def test_project_status_matches_tracked_reports() -> None:
    """Given docs/PROJECT_STATUS.md and the tracked quality and benchmark reports.
    When their values are compared.
    Then the status document includes every formatted metric, decision, risk and gate token.
    """
    status = (ROOT / "docs" / "PROJECT_STATUS.md").read_text(encoding="utf-8")
    quality = json.loads((ROOT / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    benchmark = json.loads((ROOT / "reports" / "phase1_benchmark.json").read_text(encoding="utf-8"))
    expected = (
        f"{quality['rows']['prices_clean']:,}",
        f"{quality['rows']['earnings_clean']:,}",
        f"{quality['rows']['excluded_tickers']:,}",
        f"{quality['labels']['n_events']:,}",
        f"{quality['labels']['n_valid']:,}",
        f"{quality['labels']['event_rate']:.2%}",
        f"{quality['index']['observations']:,}",
        quality["index"]["name"],
        quality["index"]["start"],
        quality["index"]["end"],
        benchmark["h2_decision"],
        "R01",
        "R36",
        "G1",
        "G8",
    )
    for token in expected:
        assert token in status, f"PROJECT_STATUS.md missing tracked value {token}"


def test_data_docs_reconcile_raw_and_processed_snapshot() -> None:
    """Given docs/DATA.md, data/manifest.json and reports/data_quality.json.
    When row counts are compared.
    Then the documentation mentions every formatted manifest and quality row count.
    """
    text = (ROOT / "docs" / "DATA.md").read_text(encoding="utf-8")
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    quality = json.loads((ROOT / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    expected = (
        f"{files['earnings_raw']['rows']:,}",
        f"{files['earnings_clean_parquet']['rows']:,}",
        f"{files['prices_parquet']['rows']:,}",
        f"{files['prices_clean']['rows']:,}",
        f"{files['failed_tickers']['rows']:,}",
        f"{files['market_data']['rows']:,}",
        f"{quality['rows']['excluded_tickers']:,}",
    )
    for token in expected:
        assert token in text, f"docs/DATA.md missing snapshot value {token}"


def test_architecture_documents_every_module_and_testing_lists_every_suite() -> None:
    """Given the source package and test suite.
    When architecture and testing docs are checked.
    Then every non-init module appears in ARCHITECTURE.md, every test file appears in
    TESTING.md, and testing markers are documented.
    """
    architecture = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    modules = sorted(
        path.relative_to(ROOT / "src" / "tda_engine").as_posix()
        for path in (ROOT / "src" / "tda_engine").rglob("*.py")
        if path.name != "__init__.py"
    )
    for module in modules:
        assert module in architecture, f"docs/ARCHITECTURE.md does not cover {module}"

    testing = (ROOT / "docs" / "TESTING.md").read_text(encoding="utf-8")
    for path in sorted((ROOT / "tests").rglob("test_*.py")):
        assert path.name in testing, f"docs/TESTING.md does not cover tests/{path.name}"
    for token in ("integration", "slow", "benchmark", "scripts/check.sh"):
        assert token in testing


def _squash(text: str) -> str:
    return " ".join(text.split())


def test_project_status_validation_counts_match_quality_report() -> None:
    """Given docs/PROJECT_STATUS.md and reports/data_quality.json.
    When the earnings validation line is compared.
    Then its warning and info counts match the quality report.
    """
    status = (ROOT / "docs" / "PROJECT_STATUS.md").read_text(encoding="utf-8")
    quality = json.loads((ROOT / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    earnings_line = next(line for line in status.splitlines() if "Earnings validation" in line)
    issues = quality["earnings_validation"]["issues"]
    n_warnings = sum(issue["level"] == "warning" for issue in issues)
    n_infos = sum(issue["level"] == "info" for issue in issues)
    assert f"{n_warnings} warnings" in earnings_line
    assert f"{n_infos} infos" in earnings_line


def test_provenance_docs_scope_full_block_to_data_quality_report() -> None:
    """Given tracked reports and project docs.
    When provenance wording is inspected.
    Then data_quality.json has provenance, phase1_benchmark.json does not, and the docs
    scope provenance only to the data quality report.
    """
    quality = json.loads((ROOT / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    benchmark = json.loads((ROOT / "reports" / "phase1_benchmark.json").read_text(encoding="utf-8"))
    assert "provenance" in quality
    assert "provenance" not in benchmark

    readme = _squash((ROOT / "README.md").read_text(encoding="utf-8")).lower()
    data_readme = _squash((ROOT / "data" / "README.md").read_text(encoding="utf-8")).lower()
    data_doc = _squash((ROOT / "docs" / "DATA.md").read_text(encoding="utf-8")).lower()
    architecture = _squash((ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")).lower()
    for text in (readme, data_readme, data_doc, architecture):
        assert "data_quality.json" in text
        assert "phase1_benchmark.json" in text
        assert "provenance" in text
        assert "only" in text
    assert "reports under `reports/` include a `provenance` block" not in readme
    assert "generated reports in `reports/` include a `provenance` block" not in data_readme
    assert "reports under `reports/` are generated by `tda-build-dataset`" not in data_doc


def test_testing_guide_describes_integration_test_skip_behavior() -> None:
    """Given TESTING.md, PROJECT_STATUS.md and README.md.
    When integration-test messages are checked.
    Then they describe skipping on a clean checkout with tracked files and omit stale
    always-pass claims.
    """
    testing = _squash((ROOT / "docs" / "TESTING.md").read_text(encoding="utf-8")).lower()
    status = _squash((ROOT / "docs" / "PROJECT_STATUS.md").read_text(encoding="utf-8")).lower()
    readme = _squash((ROOT / "README.md").read_text(encoding="utf-8")).lower()
    assert "both pass on a clean checkout" not in testing
    assert "test_configured_paths_point_to_existing_inputs" in testing
    assert "test_committed_reports_provenance_is_relative_and_matches_manifest" in testing
    assert "skips when" in testing or "skips cleanly" in testing
    assert "tracked files" in testing
    assert (
        "the two integration tests were verified locally against the snapshot "
        "and skip when it is absent" not in status
    )
    assert "both pass on a clean checkout" not in status
    assert "config-path check skips" in readme
    assert "tracked files" in readme


def test_raw_guard_docs_scope_the_guard_to_the_phase0_pipeline() -> None:
    """Given README.md and safety.py.
    When the raw guard documentation is checked.
    Then it is scoped to the Phase 0 pipeline including tda-fetch-ohlcv and omits
    all-writers claims.
    """
    readme = _squash((ROOT / "README.md").read_text(encoding="utf-8")).lower()
    safety = _squash(
        (ROOT / "src" / "tda_engine" / "io" / "safety.py").read_text(encoding="utf-8")
    ).lower()
    assert "all writers call `ensure_not_within`" not in readme
    assert "all writers call this guard" not in safety
    assert "ensure_not_within" in readme
    assert "phase 0 pipeline" in readme
    assert "tda-fetch-ohlcv" in readme
    assert "phase 0 pipeline" in safety


def test_phase1_plan_matches_frozen_truncation_convention() -> None:
    """Given docs/PHASE1_PLAN.md.
    When the truncation convention is inspected.
    Then it documents truncated=True capped at threshold and omits stale alternative
    wording.
    """
    plan = _squash((ROOT / "docs" / "PHASE1_PLAN.md").read_text(encoding="utf-8"))
    assert "rather than inventing a cap" not in plan
    assert "if none, at the point-cloud diameter" not in plan
    assert "`truncated=True`" in plan
    assert "cap it at `threshold`" in plan


def test_h2_benchmark_status_is_consistent_across_docs() -> None:
    """Given TODO.md and CONTEXT.md.
    When H2 benchmark status is checked.
    Then P1.7 includes the full Phase 1 runtime/memory benchmark and report path while
    CONTEXT.md records the secondary_only decision without stale pending wording.
    """
    todo = (ROOT / "TODO.md").read_text(encoding="utf-8")
    context = _squash((ROOT / "CONTEXT.md").read_text(encoding="utf-8")).lower()
    assert "Runtime/memory benchmark and recorded H2 decision" not in todo
    p17 = todo.split("### P1.7", 1)[1].split("### P1.8", 1)[0]
    assert "full phase 1 runtime/memory" in p17.lower()
    assert "phase1_benchmark.json" in p17
    assert "pending benchmark" not in context
    assert "secondary_only" in context


def test_docs_distinguish_configured_data_and_planned_stack() -> None:
    """Given the data README, CONTEXT.md and DATA.md.
    When setup descriptions are checked.
    Then they distinguish configured data paths and planned Phase 2/3 panels from stale
    claims and no P1.7 evaluation utilities remain marked pending.
    """
    data_readme = _squash((ROOT / "data" / "README.md").read_text(encoding="utf-8")).lower()
    context = _squash((ROOT / "CONTEXT.md").read_text(encoding="utf-8")).lower()
    data_doc = _squash((ROOT / "docs" / "DATA.md").read_text(encoding="utf-8")).lower()
    assert "every tracked data file" not in data_readme
    assert "configured in `config/paths.yaml`" in data_readme
    assert "custom walk-forward and bootstrap utilities" not in context
    assert "pending p1.7" not in context
    assert "the analyses use the 583 remaining tickers" not in data_doc
    assert "planned phase 2/3 feature panels" in data_doc


def test_project_status_explains_raw_vs_clean_outlier_count_difference() -> None:
    """Given PROJECT_STATUS.md and the quality report.
    When outlier counts are compared.
    Then the raw return_outlier count exceeds the retained flags and the status explains the
    excluded-ticker difference and retained count.
    """
    status = _squash((ROOT / "docs" / "PROJECT_STATUS.md").read_text(encoding="utf-8")).lower()
    quality = json.loads((ROOT / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    raw = next(
        issue["count"]
        for issue in quality["prices_validation"]["issues"]
        if issue["code"] == "return_outliers"
    )
    kept = quality["data_policy"]["anomaly_flags"]["return_outlier"]
    assert raw > kept
    raw_note = f"{raw} `return_outlier` flags include {raw - kept} rows from tickers later excluded"
    assert raw_note in status
    assert f"cleaned panel retains {kept} flagged `return_outlier` rows" in status


def test_snapshot_docs_note_post_baseline_documentation_updates() -> None:
    """Given PROJECT_STATUS.md and TESTING.md.
    When they are inspected.
    Then both note post-baseline documentation and hygiene test updates and TESTING.md names
    the code baseline commit.
    """
    status = _squash((ROOT / "docs" / "PROJECT_STATUS.md").read_text(encoding="utf-8")).lower()
    testing = _squash((ROOT / "docs" / "TESTING.md").read_text(encoding="utf-8")).lower()
    assert "documentation and hygiene tests added after this code baseline" in status
    assert "documentation and hygiene tests" in testing
    assert "code baseline commit `a8f5f4d`" in testing


def test_phase3_evaluation_status_is_consistent_across_docs() -> None:
    """Given the Phase 3 run report and project status documents.
    When the evaluation outcome is summarized.
    Then the exact primary result is recorded, H1 is rejected, the canonical provenance
    audit approval is recorded, and the project is closed as a negative result rather
    than declaring Phase 3 approved or not started.
    """
    documents = {
        relative: _squash((ROOT / relative).read_text(encoding="utf-8"))
        for relative in ("TODO.md", "CONTEXT.md", "README.md", "docs/PROJECT_STATUS.md")
    }
    for relative, text in documents.items():
        assert "REJECTED" in text, f"{relative} omits the H1 decision"
        assert "-0.011618485928132971" in text, f"{relative} omits exact Delta_PR_AUC"
        assert "[-0.028621449025596712, -0.00023579240825819702]" in text, (
            f"{relative} omits the exact 95% confidence interval"
        )
        assert "NOT_ESTABLISHED" in text, f"{relative} omits the G5 audit status"
        assert "ef1f594" in text, f"{relative} omits the Recorte 1 audit approval commit"
        assert "closed as a negative result" in text, f"{relative} omits closure status"
        assert "BLOQUEADA" not in text, f"{relative} retains stale blocked audit status"
        assert "Phase 3 not started" not in text
        assert "Phase 3 approved" not in text


def test_phase3_g5_is_not_presented_as_pass_or_primary_gate_changed() -> None:
    """Given the frozen analysis plan, Phase 3 report and project status.
    When G5 status and gate language are checked.
    Then absent pre-registered operational limits keep G5 false/NOT_ESTABLISHED,
    no current PASS is presented, the primary §9 rule stays unchanged, and the
    declined confirmatory G5 run is not reported as performed.
    """
    status = _squash((ROOT / "docs" / "PROJECT_STATUS.md").read_text(encoding="utf-8"))
    report = _squash((ROOT / "reports" / "phase3_report.md").read_text(encoding="utf-8"))
    plan = _squash((ROOT / "docs" / "ANALYSIS_PLAN.md").read_text(encoding="utf-8"))
    assert "G5 `NOT_ESTABLISHED`" in status
    assert "not pre-registered in §8/§9" in status
    assert "canonical provenance" in status
    assert "not pursued" in status or "declined" in status
    assert "G5 |" in report and "NOT_ESTABLISHED" in report
    assert "g5=false" in report
    assert "operational criteria were not pre-registered" in report
    assert "| G5 | No leakage evidence; all controls and causality checks pass | PASS" not in report
    assert "Delta_PR_AUC >= 0.01" in plan
    assert "The 95% moving-block bootstrap CI lower bound for `Delta_PR_AUC` is `> 0`." in plan
    assert "at least two-thirds" in plan


def test_public_release_license_and_phase3_evidence_are_preserved() -> None:
    """Given the public release metadata and Phase 3 evidence files.
    When the license, README and artifact hashes are checked.
    Then the MIT license exists, the README states the negative result and data
    non-redistribution, the historical and canonical Phase 3 reports/manifests stay
    byte-identical to their audited hashes, and the canonical manifest records a clean
    worktree at the audited commit with relative paths.
    """
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License")
    assert "Permission is hereby granted, free of charge" in license_text

    readme = _squash((ROOT / "README.md").read_text(encoding="utf-8")).lower()
    assert "mit license" in readme
    assert "negative result" in readme
    assert "not redistributed" in readme

    expected_hashes = {
        "reports/phase3_report.md": (
            "8afc6c223452cb3f6e029f0a887a472bae9b69ca62dc324c1bb31607aa411c4b"
        ),
        "reports/phase3_run_manifest.json": (
            "4a8a63b83c02d5a47ba3fb691ca55186a35687faac2e51d49a25e5729eda4d6c"
        ),
        "reports/phase3_canonical_run/phase3_report.md": (
            "4a0c52d9de292840c6aba1500ad38c4e511733d17b85678bc46964cb1bc02716"
        ),
        "reports/phase3_canonical_run/phase3_run_manifest.json": (
            "d02bf0e87d55bf953b3d62ba1bee3179e18604b262f9f171475a383154b4e3b5"
        ),
    }
    for relative, expected in expected_hashes.items():
        payload = (ROOT / relative).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == expected, relative

    manifest = json.loads(
        (ROOT / "reports/phase3_canonical_run/phase3_run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["git_commit"] == "bc3894f5809700e55c6a7ff12cb8bac06761ea4a"
    assert manifest["git_dirty"] is False
    assert len(manifest["source_hashes"]) == 52
    assert manifest["command"] == (
        "python scripts/run_phase3_evaluation.py --output-dir runs/phase3_canonical_reproduction"
    )
    assert manifest["decision_status"] == {
        "h1": "REJECTED",
        "g5": False,
        "g5_status": "NOT_ESTABLISHED",
        "all_passed": False,
    }
    for entry in [*manifest["outputs"].values(), manifest["report"]]:
        assert not Path(entry["path"]).is_absolute()
