"""Structured packaging and tooling-contract checks for Phase 1."""

from __future__ import annotations

import re
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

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


def _minimum_python(specifier: str) -> Version:
    parsed = SpecifierSet(specifier)
    lower_bounds = [Version(item.version) for item in parsed if item.operator in {">=", "==", "~="}]
    if not lower_bounds:
        raise AssertionError(f"cannot determine lower Python bound from {specifier!r}")
    return max(lower_bounds)


def test_dependency_sources_agree_and_are_pinned() -> None:
    project = _pyproject()["project"]
    runtime = list(project["dependencies"])
    dev = list(project["optional-dependencies"]["dev"])
    pyproject_specs = _named_specs(runtime + dev)
    requirement_specs = _named_specs(_requirements())

    assert set(requirement_specs) == set(pyproject_specs), (
        "requirements.txt and pyproject.toml must declare the same packages"
    )
    for name in ("ripser", "persim", "mypy", "ruff", "pytest", "packaging"):
        assert name in pyproject_specs
        assert name in requirement_specs

    for name in ("ripser", "persim"):
        assert re.fullmatch(r"==[0-9][^,]*", requirement_specs[name]), name
        assert pyproject_specs[name] == requirement_specs[name], name

    for name, spec in requirement_specs.items():
        assert "==" in spec, f"{name} must be pinned with == in requirements.txt"


def test_project_python_floor_satisfies_all_pinned_dependencies() -> None:
    project = _pyproject()["project"]
    requires_python = project["requires-python"]
    project_floor = _minimum_python(requires_python)
    assert project_floor >= Version("3.11")

    pinned = _named_specs(_requirements())
    for entry in _requirements():
        requirement = Requirement(entry)
        name = _req(requirement)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        try:
            distribution_metadata = metadata.metadata(name)
        except metadata.PackageNotFoundError:
            continue
        dependency_requires = distribution_metadata.get("Requires-Python")
        if not dependency_requires:
            continue
        assert project_floor in SpecifierSet(dependency_requires), (
            f"{name} {pinned[name]} requires Python {dependency_requires}, "
            f"which is not satisfied by requires-python {requires_python}"
        )


def test_tooling_targets_match_project_python() -> None:
    pyproject = _pyproject()
    assert pyproject["tool"]["mypy"]["python_version"] == "3.11"
    assert pyproject["tool"]["ruff"]["target-version"] == "py311"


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
