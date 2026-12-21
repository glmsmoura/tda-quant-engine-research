"""Structured packaging and tooling-contract checks for Phase 1."""

from __future__ import annotations

import re
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def _requirements() -> list[str]:
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def _req(req: Requirement) -> str:
    return canonicalize_name(req.name)


def _named_specs(entries: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for entry in entries:
        req = Requirement(entry)
        parsed[_req(req)] = str(req.specifier)
    return parsed


def test_dependency_sources_agree_and_are_pinned() -> None:
    project = _pyproject()["project"]
    runtime = list(project["dependencies"])
    dev = list(project["optional-dependencies"]["dev"])
    pyproject_specs = _named_specs(runtime + dev)
    requirement_specs = _named_specs(_requirements())

    assert set(requirement_specs) == set(pyproject_specs), (
        "requirements.txt and pyproject.toml must declare the same packages"
    )
    for name in ("ripser", "persim", "mypy", "ruff", "pytest"):
        assert name in pyproject_specs
        assert name in requirement_specs

    for name in ("ripser", "persim"):
        assert re.fullmatch(r"==[0-9][^,]*", requirement_specs[name]), name
        assert pyproject_specs[name] == requirement_specs[name], name

    for name, spec in requirement_specs.items():
        assert "==" in spec, f"{name} must be pinned with == in requirements.txt"


def test_pytest_markers_are_registered() -> None:
    markers = _pyproject()["tool"]["pytest"]["ini_options"].get("markers", [])
    names = {marker.split(":", 1)[0].strip() for marker in markers}
    assert {"integration", "slow", "benchmark"}.issubset(names)


def test_mypy_strict_flags_are_enabled() -> None:
    mypy = _pyproject()["tool"]["mypy"]
    assert mypy["disallow_untyped_defs"] is True
    assert mypy["warn_unused_ignores"] is True
    assert mypy["check_untyped_defs"] is True


def test_topology_dependencies_are_importable() -> None:
    import persim  # noqa: F401
    import ripser  # noqa: F401

    assert metadata.version("ripser") == "0.7.1"
    assert metadata.version("persim") == "0.4.3"
