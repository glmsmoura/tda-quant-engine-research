"""Validation helpers for immutable data and filesystem safety."""

from __future__ import annotations

from pathlib import Path


def ensure_not_within(path: Path | str, forbidden_root: Path | str, *, label: str) -> Path:
    """Reject any output path located inside an immutable directory.

    The Phase 0 pipeline calls this guard before creating directories or
    opening files so derived outputs never overwrite immutable raw inputs.
    Acquisition commands such as ``tda-fetch-ohlcv`` refresh their configured
    outputs from source rather than being routed through this guard.
    """
    resolved = Path(path).resolve()
    forbidden = Path(forbidden_root).resolve()
    if resolved == forbidden or forbidden in resolved.parents:
        raise ValueError(f"Refusing to write {label} inside immutable directory {forbidden}")
    return resolved
