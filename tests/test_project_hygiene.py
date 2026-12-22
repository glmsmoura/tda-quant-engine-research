"""Repository hygiene, tooling and documentation contract tests."""

from __future__ import annotations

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


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_ci_workflow_installs_pinned_lock_and_supported_pythons() -> None:
    pyproject = _pyproject()
    requires_python = pyproject["project"]["requires-python"]
    assert "3.11" in requires_python
    assert "3.10" not in requires_python

    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    assert workflow.exists(), "CI workflow is missing"
    text = workflow.read_text(encoding="utf-8")

    matrix_match = re.search(r"python-version:\s*\[([^\]]+)\]", text)
    assert matrix_match is not None, "CI workflow has no Python matrix"
    versions = re.findall(r'["\']([0-9]+\.[0-9]+)["\']', matrix_match.group(1))
    assert versions == ["3.11", "3.12"]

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
    assert not (ROOT / "fetch_ohlcv_data.py").exists()
    assert not (ROOT / "extract_earnings_data.py").exists()


def test_scripts_do_not_mutate_sys_path() -> None:
    for path in sorted((ROOT / "scripts").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "sys.path" not in text, f"{path.name} mutates sys.path"


def test_console_entry_points_resolve_to_callables() -> None:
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
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "MyPiT" not in gitignore
    assert "mypit/" not in gitignore
    assert ".hypothesis/" in gitignore
    assert (ROOT / "data" / "README.md").exists()


def test_data_docs_only_reference_existing_scripts_and_commands() -> None:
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
    text = (ROOT / "docs" / "DATA.md").read_text(encoding="utf-8")
    for token in (
        "reports/phase1_benchmark.json",
        "scripts/benchmark_topology.py",
        "scripts/check.sh",
    ):
        assert token in text, token


def test_todo_does_not_hardcode_stale_test_count() -> None:
    text = (ROOT / "TODO.md").read_text(encoding="utf-8")
    assert re.search(r"\(\d+ passing\)", text) is None


def test_todo_places_feature_contract_in_p15() -> None:
    text = (ROOT / "TODO.md").read_text(encoding="utf-8")
    p10 = text.split("### P1.0", 1)[1].split("### P1.1", 1)[0]
    p15 = text.split("### P1.5", 1)[1].split("### P1.6", 1)[0]
    assert "frozen feature contract" not in p10.lower()
    assert "frozen feature contract" in p15.lower()
    assert "reports/phase1_feature_schema.json" in p15


def test_phase1_benchmark_records_h2_decision() -> None:
    path = ROOT / "reports" / "phase1_benchmark.json"
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["h2_decision"] in {"secondary_only", "off"}
    assert payload["h2_oracles_passed"] is True
    assert payload["benchmarks_seconds"]


@pytest.mark.integration
def test_committed_reports_provenance_is_relative_and_matches_manifest() -> None:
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
    for relative in REQUIRED_DOCS:
        assert (ROOT / relative).is_file(), f"missing project document: {relative}"
    for name in ("CONTEXT.md", "TODO.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for relative in REQUIRED_DOCS:
            assert relative in text, f"{name} does not link {relative}"


def test_readme_documents_entry_points_and_doc_index() -> None:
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


def test_phase1_plan_header_reflects_in_progress_status() -> None:
    text = (ROOT / "docs" / "PHASE1_PLAN.md").read_text(encoding="utf-8")
    assert "Status: **planned**" not in text
    assert "72 passing tests" not in text
    assert "Status: **in progress**" in text


def test_project_status_matches_tracked_reports() -> None:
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
    status = (ROOT / "docs" / "PROJECT_STATUS.md").read_text(encoding="utf-8")
    quality = json.loads((ROOT / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    earnings_line = next(line for line in status.splitlines() if "Earnings validation" in line)
    issues = quality["earnings_validation"]["issues"]
    n_warnings = sum(issue["level"] == "warning" for issue in issues)
    n_infos = sum(issue["level"] == "info" for issue in issues)
    assert f"{n_warnings} warnings" in earnings_line
    assert f"{n_infos} infos" in earnings_line


def test_provenance_docs_scope_full_block_to_data_quality_report() -> None:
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
    plan = _squash((ROOT / "docs" / "PHASE1_PLAN.md").read_text(encoding="utf-8"))
    assert "rather than inventing a cap" not in plan
    assert "if none, at the point-cloud diameter" not in plan
    assert "`truncated=True`" in plan
    assert "cap it at `threshold`" in plan


def test_h2_benchmark_status_is_consistent_across_docs() -> None:
    todo = (ROOT / "TODO.md").read_text(encoding="utf-8")
    context = _squash((ROOT / "CONTEXT.md").read_text(encoding="utf-8")).lower()
    assert "Runtime/memory benchmark and recorded H2 decision" not in todo
    p17 = todo.split("### P1.7", 1)[1].split("### P1.8", 1)[0]
    assert "full phase 1 runtime/memory" in p17.lower()
    assert "phase1_benchmark.json" in p17
    assert "pending benchmark" not in context
    assert "secondary_only" in context


def test_docs_distinguish_configured_data_and_planned_stack() -> None:
    data_readme = _squash((ROOT / "data" / "README.md").read_text(encoding="utf-8")).lower()
    context = _squash((ROOT / "CONTEXT.md").read_text(encoding="utf-8")).lower()
    data_doc = _squash((ROOT / "docs" / "DATA.md").read_text(encoding="utf-8")).lower()
    assert "every tracked data file" not in data_readme
    assert "configured in `config/paths.yaml`" in data_readme
    assert "custom walk-forward and bootstrap utilities" not in context
    assert "pending p1.7" in context
    assert "the analyses use the 583 remaining tickers" not in data_doc
    assert "planned phase 2/3 feature panels" in data_doc


def test_project_status_explains_raw_vs_clean_outlier_count_difference() -> None:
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
    status = _squash((ROOT / "docs" / "PROJECT_STATUS.md").read_text(encoding="utf-8")).lower()
    testing = _squash((ROOT / "docs" / "TESTING.md").read_text(encoding="utf-8")).lower()
    assert "documentation and hygiene tests added after this code baseline" in status
    assert "documentation and hygiene tests" in testing
    assert "code baseline commit `a8f5f4d`" in testing
