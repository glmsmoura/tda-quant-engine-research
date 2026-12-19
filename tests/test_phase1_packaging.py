"""Packaging checks for Phase 1 topology dependencies."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path


def test_topology_dependencies_are_declared() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    requirements = (root / "requirements.txt").read_text(encoding="utf-8")

    for package in ("ripser", "persim"):
        assert package in pyproject
        assert package in requirements


def test_topology_dependencies_are_importable() -> None:
    import persim  # noqa: F401
    import ripser  # noqa: F401

    assert metadata.version("ripser")
    assert metadata.version("persim")
