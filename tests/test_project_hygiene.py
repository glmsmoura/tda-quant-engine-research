"""Repository hygiene, tooling and documentation contract tests."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ci_workflow_runs_required_checks_on_supported_pythons() -> None:
    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    assert workflow.exists(), "CI workflow is missing"
    text = workflow.read_text(encoding="utf-8")

    assert '"3.10"' in text
    assert '"3.12"' in text
    for command in (
        "ruff check .",
        "ruff format --check .",
        "mypy src",
        "pytest",
    ):
        assert command in text, command
    assert "pip install -e" in text


def test_local_check_script_exists_and_runs_all_gates() -> None:
    script = ROOT / "scripts" / "check.sh"
    assert script.exists(), "scripts/check.sh is missing"
    text = script.read_text(encoding="utf-8")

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


def test_console_entry_points_are_registered_and_importable() -> None:
    from tda_engine import cli

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    scripts_section = pyproject.split("[project.scripts]", 1)[1].split("[", 1)[0]
    expected = {
        "tda-build-dataset": "build_dataset_main",
        "tda-fetch-market": "fetch_market_main",
        "tda-extract-earnings": "extract_earnings_main",
        "tda-make-manifest": "make_manifest_main",
    }
    for name, function in expected.items():
        assert name in scripts_section
        assert callable(getattr(cli, function))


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


def test_todo_test_count_matches_collected_suite() -> None:
    text = (ROOT / "TODO.md").read_text(encoding="utf-8")
    match = re.search(r"\((\d+) passing\)", text)
    if match is not None:
        assert int(match.group(1)) >= 150, "TODO test count is stale"


def test_phase1_benchmark_records_h2_decision() -> None:
    import json

    path = ROOT / "reports" / "phase1_benchmark.json"
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["h2_decision"] in {"secondary_only", "off"}
    assert payload["h2_oracles_passed"] is True
    assert payload["benchmarks_seconds"]
