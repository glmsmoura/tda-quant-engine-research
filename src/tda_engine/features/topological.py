"""Causal topological feature extraction and frozen feature schema.

The extractor maps each configured trailing return window to persistence
diagrams (H0/H1), raw vectorizations, consecutive-window homological
derivatives and trailing robust z-scores. Every row at evaluation timestamp
``t`` depends only on observations at positions ``<= t``.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from tda_engine.config import PROTOCOL_VERSION
from tda_engine.embedding.takens import takens_embedding
from tda_engine.embedding.windows import iter_causal_windows
from tda_engine.features.normalization import trailing_robust_z
from tda_engine.topology.backend import compute_persistence
from tda_engine.topology.diagrams import PersistenceDiagram
from tda_engine.topology.distances import (
    betti_distance,
    bottleneck_distance,
    entropy_distance,
    homological_derivative,
    landscape_distance,
    wasserstein_distance,
)
from tda_engine.topology.persistence_images import persistence_image
from tda_engine.topology.vectorize import (
    betti_summary,
    diagram_descriptors,
    landscape_norms,
    persistence_entropy,
)

FEATURE_SCHEMA_VERSION = "1.1.0"
PRIMARY_FEATURE_COLUMNS: tuple[str, ...] = (
    "h1_landscape_l2_norm",
    "h1_landscape_l2_norm_z",
    "h1_wasserstein2_prev",
    "h1_wasserstein2_prev_z",
)
DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "window_valid",
    "has_previous",
    "derivative_valid",
    "window_normalization_applied",
    "h1_truncated",
)
_FEATURE_TIERS: frozenset[str] = frozenset({"primary", "secondary", "exploratory"})
_DEFAULT_BETTI_GRID: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
_TARGET = "phase1_forward_drawdown_label"


def _validate_positive_int(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validate_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _validate_pair(values: object, name: str) -> tuple[float, float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != 2:
        raise ValueError(f"{name} must be a (low, high) pair")
    low = _validate_real(values[0], name)
    high = _validate_real(values[1], name)
    if high <= low:
        raise ValueError(f"{name} must satisfy low < high")
    return low, high


@dataclass(frozen=True)
class TopologicalFeatureConfig:
    """Frozen configuration for causal topological feature extraction.

    ``homology_dimensions`` must be exactly ``(0, 1)``: P1.5 is strictly an
    H0/H1 feature contract. ``maxdim > 1`` is allowed as an auxiliary
    ``compute_persistence`` calculation, but higher-dimensional diagrams do
    not produce features or columns (there are no H2 columns).
    """

    window: int = 100
    stride: int = 1
    dim: int = 3
    delay: int = 1
    maxdim: int = 1
    homology_dimensions: tuple[int, ...] = (0, 1)
    normalization_window: int = 252
    normalization_min_periods: int = 60
    betti_grid: tuple[float, ...] = _DEFAULT_BETTI_GRID
    feature_tiers: tuple[str, ...] = ("primary", "secondary")
    image_resolution: int = 8
    image_sigma: float = 0.1
    image_x_range: tuple[float, float] = (0.0, 1.0)
    image_y_range: tuple[float, float] = (0.0, 1.0)

    def __post_init__(self) -> None:
        window = _validate_positive_int(self.window, "window", minimum=2)
        stride = _validate_positive_int(self.stride, "stride")
        dim = _validate_positive_int(self.dim, "dim")
        delay = _validate_positive_int(self.delay, "delay")
        maxdim = _validate_positive_int(self.maxdim, "maxdim", minimum=1)
        normalization_window = _validate_positive_int(
            self.normalization_window, "normalization_window"
        )
        normalization_min_periods = _validate_positive_int(
            self.normalization_min_periods, "normalization_min_periods"
        )
        if normalization_min_periods > normalization_window:
            raise ValueError(
                "normalization_min_periods must satisfy 1 <= normalization_min_periods <= "
                "normalization_window"
            )

        raw_dims = self.homology_dimensions
        if isinstance(raw_dims, (str, bytes)):
            raise ValueError("homology_dimensions must be a non-empty sequence of integers")
        dims: tuple[int, ...]
        try:
            dims = tuple(raw_dims)
        except TypeError as exc:
            raise ValueError(
                "homology_dimensions must be a non-empty sequence of integers"
            ) from exc
        if not dims:
            raise ValueError("homology_dimensions must not be empty")
        if any(isinstance(item, bool) or not isinstance(item, (int, np.integer)) for item in dims):
            raise ValueError("homology_dimensions must contain integers")
        integer_dims = tuple(int(item) for item in dims)
        if any(item < 0 for item in integer_dims):
            raise ValueError("homology_dimensions must be non-negative")
        if tuple(sorted(set(integer_dims))) != integer_dims:
            raise ValueError("homology_dimensions must be sorted and unique")
        if integer_dims != (0, 1):
            raise ValueError(
                "homology_dimensions must be exactly (0, 1); P1.5 emits only H0 and H1 features"
            )
        if integer_dims and max(integer_dims) > maxdim:
            raise ValueError("maxdim must be >= max(homology_dimensions)")

        raw_grid = self.betti_grid
        if isinstance(raw_grid, (str, bytes)):
            raise ValueError("betti_grid must be a strictly increasing sequence of finite numbers")
        try:
            grid_items = tuple(raw_grid)
        except TypeError as exc:
            raise ValueError(
                "betti_grid must be a strictly increasing sequence of finite numbers"
            ) from exc
        if len(grid_items) < 2:
            raise ValueError("betti_grid must contain at least two points")
        grid = tuple(_validate_real(item, "betti_grid") for item in grid_items)
        if any(right <= left for left, right in zip(grid, grid[1:], strict=False)):
            raise ValueError("betti_grid must be strictly increasing")

        raw_tiers = self.feature_tiers
        if isinstance(raw_tiers, (str, bytes)):
            raise ValueError("feature_tiers must be a non-empty sequence of tier names")
        try:
            tier_items = tuple(raw_tiers)
        except TypeError as exc:
            raise ValueError("feature_tiers must be a non-empty sequence of tier names") from exc
        if not tier_items:
            raise ValueError("feature_tiers must not be empty")
        if any(not isinstance(item, str) or item not in _FEATURE_TIERS for item in tier_items):
            raise ValueError("feature_tiers must contain only primary, secondary or exploratory")
        if len(set(tier_items)) != len(tier_items):
            raise ValueError("feature_tiers must not contain duplicates")

        image_resolution = _validate_positive_int(
            self.image_resolution, "image_resolution", minimum=2
        )
        image_sigma = _validate_real(self.image_sigma, "image_sigma")
        if image_sigma <= 0.0:
            raise ValueError("image_sigma must be positive and finite")
        image_x_range = _validate_pair(self.image_x_range, "image_x_range")
        image_y_range = _validate_pair(self.image_y_range, "image_y_range")

        object.__setattr__(self, "window", window)
        object.__setattr__(self, "stride", stride)
        object.__setattr__(self, "dim", dim)
        object.__setattr__(self, "delay", delay)
        object.__setattr__(self, "maxdim", maxdim)
        object.__setattr__(self, "homology_dimensions", integer_dims)
        object.__setattr__(self, "normalization_window", normalization_window)
        object.__setattr__(self, "normalization_min_periods", normalization_min_periods)
        object.__setattr__(self, "betti_grid", grid)
        object.__setattr__(self, "feature_tiers", tier_items)
        object.__setattr__(self, "image_resolution", image_resolution)
        object.__setattr__(self, "image_sigma", image_sigma)
        object.__setattr__(self, "image_x_range", image_x_range)
        object.__setattr__(self, "image_y_range", image_y_range)


def _validate_returns(values: object) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError("values must be a real numeric 1D array") from exc
    if raw.dtype.kind in ("b", "U", "S", "c", "V", "M", "m"):
        raise ValueError("values must be a real numeric 1D array")
    if raw.dtype.kind == "O":
        try:
            raw = raw.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("values must be a real numeric 1D array") from exc
    elif raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError("values must be a real numeric 1D array")
    array = np.asarray(raw, dtype=float)
    if array.ndim != 1:
        raise ValueError("values must be a 1D array")
    if np.any(np.isinf(array)):
        raise ValueError("values must not contain infinite entries")
    return array


class _ColumnSpec(NamedTuple):
    name: str
    tier: str
    formula_id: str
    definition: str
    window_rule: str
    warmup_rule: str
    staleness_rule: str
    nan_policy: str
    units: str
    target: str
    alias: str | None = None


def _spec(
    name: str,
    *,
    tier: str,
    formula_id: str,
    definition: str,
    units: str,
    mode: str,
    alias: str | None = None,
) -> _ColumnSpec:
    raw_window = (
        "trailing return window of length config.window ending at evaluation timestamp t; "
        "stride config.stride"
    )
    raw_warmup = (
        "NaN before the first full window at index config.window - 1; also NaN when the "
        "window contains NaN or is shorter than (dim - 1) * delay + 2"
    )
    raw_stale = "strictly causal trailing window only; no forward fill, no backfill, no centering"
    raw_nan = (
        "NaN when the window is invalid (warm-up, NaN observation or insufficient Takens "
        "length); finite otherwise"
    )
    if mode == "mask":
        window_rule = (
            "row emitted at configured evaluation timestamp t; reflects current/previous "
            "emitted rows"
        )
        warmup_rule = "defined for every emitted evaluation timestamp"
        stale = "no forward fill or backfill; masks never carry a previous row value"
        nan_policy = "never NaN; encoded as 1.0 (true) or 0.0 (false)"
    elif mode == "z":
        window_rule = (
            "trailing config.normalization_window daily trading-day observations ending at t, "
            "inclusive, independent of config.stride; the source series is evaluated at every "
            "daily full-window end position and sampled at emitted rows; median/IQR with "
            "mean/std fallback when IQR is zero"
        )
        warmup_rule = (
            "NaN until at least config.normalization_min_periods finite daily source values "
            "exist in the trailing trading-day normalization window"
        )
        stale = (
            "strictly trailing over daily feature observations; future values never affect "
            "earlier rows and no centered normalization is used"
        )
        nan_policy = (
            "NaN during warm-up, when the current source value is NaN, or when robust IQR and "
            "mean/std fallback dispersion are both zero; never fabricates a zero"
        )
    elif mode == "derivative":
        window_rule = (
            "current trailing window ending at t compared with the immediately previous emitted "
            "window ending at t - config.stride"
        )
        warmup_rule = (
            "NaN on the first emitted row and whenever current or previous emitted window is "
            "invalid; identical valid windows produce exact 0.0"
        )
        stale = (
            "uses only the current and immediately previous emitted windows; no forward fill or "
            "future look-ahead"
        )
        nan_policy = "NaN on first row or when either endpoint window is invalid; finite otherwise"
    elif mode == "normalized":
        window_rule = raw_window + "; values z-scored within the same window (ddof=0)"
        warmup_rule = (
            "NaN on invalid windows; 0.0 when window standard deviation is zero and "
            "window_normalization_applied is 0.0"
        )
        stale = raw_stale
        nan_policy = (
            "NaN on invalid windows; finite otherwise, including explicit 0.0 when std is zero"
        )
    elif mode == "fraction":
        window_rule = raw_window + "; fraction uses raw and window-normalized L2 norms"
        warmup_rule = "NaN on invalid windows or when raw + normalized L2 denominator is zero"
        stale = raw_stale
        nan_policy = (
            "NaN when window is invalid or raw and normalized L2 norms are both zero; "
            "finite otherwise"
        )
    elif mode == "image":
        window_rule = (
            raw_window + "; fixed-grid persistence image (resolution, sigma, ranges from config)"
        )
        warmup_rule = "NaN on invalid windows; finite zero statistics for empty H1 diagrams"
        stale = raw_stale
        nan_policy = "NaN when the window is invalid; finite non-negative otherwise"
    else:
        window_rule = raw_window
        warmup_rule = raw_warmup
        stale = raw_stale
        nan_policy = raw_nan
    return _ColumnSpec(
        name=name,
        tier=tier,
        formula_id=formula_id,
        definition=definition,
        window_rule=window_rule,
        warmup_rule=warmup_rule,
        staleness_rule=stale,
        nan_policy=nan_policy,
        units=units,
        target=_TARGET,
        alias=alias,
    )


def _column_specs() -> tuple[_ColumnSpec, ...]:
    """Build the immutable ordered feature schema specification."""
    return (
        # Primary block (exact frozen order).
        _spec(
            "h1_landscape_l2_norm",
            tier="primary",
            formula_id="tda.h1.landscape_l2_norm",
            definition="Exact L2 norm of H1 persistence landscape layers (raw window).",
            units="return_units^(3/2)",
            mode="raw",
        ),
        _spec(
            "h1_landscape_l2_norm_z",
            tier="primary",
            formula_id="tda.h1.landscape_l2_norm.trailing_robust_z",
            definition=(
                "Causal trailing robust z-score of the daily-grid h1_landscape_l2_norm source "
                "sampled at emitted rows."
            ),
            units="dimensionless",
            mode="z",
        ),
        _spec(
            "h1_wasserstein2_prev",
            tier="primary",
            formula_id="tda.h1.wasserstein2_prev",
            definition=(
                "2-Wasserstein distance between H1 diagrams of the previous and current "
                "emitted windows."
            ),
            units="return_units",
            mode="derivative",
            alias="h1_homological_derivative",
        ),
        _spec(
            "h1_wasserstein2_prev_z",
            tier="primary",
            formula_id="tda.h1.wasserstein2_prev.trailing_robust_z",
            definition=(
                "Causal trailing robust z-score of the daily-grid h1_wasserstein2_prev source "
                "sampled at emitted rows; daily source at t compares H1 diagrams at t - stride "
                "and t."
            ),
            units="dimensionless",
            mode="z",
            alias="h1_homological_derivative_z",
        ),
        # Diagnostic masks (secondary).
        _spec(
            "window_valid",
            tier="secondary",
            formula_id="diagnostic.window_valid",
            definition="1.0 when the current trailing window is finite and long enough to embed.",
            units="boolean_flag",
            mode="mask",
        ),
        _spec(
            "has_previous",
            tier="secondary",
            formula_id="diagnostic.has_previous",
            definition="1.0 for every emitted row after the first emitted row, else 0.0.",
            units="boolean_flag",
            mode="mask",
        ),
        _spec(
            "derivative_valid",
            tier="secondary",
            formula_id="diagnostic.derivative_valid",
            definition="1.0 when current and previous emitted windows are both valid, else 0.0.",
            units="boolean_flag",
            mode="mask",
        ),
        _spec(
            "window_normalization_applied",
            tier="secondary",
            formula_id="diagnostic.window_normalization_applied",
            definition=(
                "1.0 when within-window z-scoring was applied (non-constant window with "
                "nonzero std), else 0.0."
            ),
            units="boolean_flag",
            mode="mask",
        ),
        _spec(
            "h1_truncated",
            tier="secondary",
            formula_id="diagnostic.h1_truncated",
            definition="1.0 when the current H1 diagram reports filtration truncation, else 0.0.",
            units="boolean_flag",
            mode="mask",
        ),
        # Raw H0/H1 secondary battery.
        _spec(
            "h0_landscape_l1_norm",
            tier="secondary",
            formula_id="tda.h0.landscape_l1_norm",
            definition="Exact L1 norm of H0 persistence landscape layers.",
            units="return_units^2",
            mode="raw",
        ),
        _spec(
            "h0_landscape_l2_norm",
            tier="secondary",
            formula_id="tda.h0.landscape_l2_norm",
            definition="Exact L2 norm of H0 persistence landscape layers.",
            units="return_units^(3/2)",
            mode="raw",
        ),
        _spec(
            "h0_landscape_linf_norm",
            tier="secondary",
            formula_id="tda.h0.landscape_linf_norm",
            definition="Exact Linf norm of H0 persistence landscape layers.",
            units="return_units",
            mode="raw",
        ),
        _spec(
            "h1_landscape_l1_norm",
            tier="secondary",
            formula_id="tda.h1.landscape_l1_norm",
            definition="Exact L1 norm of H1 persistence landscape layers.",
            units="return_units^2",
            mode="raw",
        ),
        _spec(
            "h1_landscape_linf_norm",
            tier="secondary",
            formula_id="tda.h1.landscape_linf_norm",
            definition="Exact Linf norm of H1 persistence landscape layers.",
            units="return_units",
            mode="raw",
        ),
        _spec(
            "h0_persistence_entropy",
            tier="secondary",
            formula_id="tda.h0.persistence_entropy",
            definition="Shannon entropy in nats of normalized finite positive H0 lifetimes.",
            units="nats",
            mode="raw",
        ),
        _spec(
            "h1_persistence_entropy",
            tier="secondary",
            formula_id="tda.h1.persistence_entropy",
            definition="Shannon entropy in nats of normalized finite positive H1 lifetimes.",
            units="nats",
            mode="raw",
        ),
        _spec(
            "h0_betti_integral",
            tier="secondary",
            formula_id="tda.h0.betti_integral",
            definition="Trapezoidal integral of the H0 Betti curve on config.betti_grid.",
            units="return_units*bars",
            mode="raw",
        ),
        _spec(
            "h0_betti_mean",
            tier="secondary",
            formula_id="tda.h0.betti_mean",
            definition="Mean of the H0 Betti curve on config.betti_grid.",
            units="bars",
            mode="raw",
        ),
        _spec(
            "h0_betti_max",
            tier="secondary",
            formula_id="tda.h0.betti_max",
            definition="Maximum of the H0 Betti curve on config.betti_grid.",
            units="bars",
            mode="raw",
        ),
        _spec(
            "h1_betti_integral",
            tier="secondary",
            formula_id="tda.h1.betti_integral",
            definition="Trapezoidal integral of the H1 Betti curve on config.betti_grid.",
            units="return_units*bars",
            mode="raw",
        ),
        _spec(
            "h1_betti_mean",
            tier="secondary",
            formula_id="tda.h1.betti_mean",
            definition="Mean of the H1 Betti curve on config.betti_grid.",
            units="bars",
            mode="raw",
        ),
        _spec(
            "h1_betti_max",
            tier="secondary",
            formula_id="tda.h1.betti_max",
            definition="Maximum of the H1 Betti curve on config.betti_grid.",
            units="bars",
            mode="raw",
        ),
        _spec(
            "h0_bar_count",
            tier="secondary",
            formula_id="tda.h0.bar_count",
            definition="Number of finite positive-lifetime H0 bars.",
            units="bars",
            mode="raw",
        ),
        _spec(
            "h1_bar_count",
            tier="secondary",
            formula_id="tda.h1.bar_count",
            definition="Number of finite positive-lifetime H1 bars.",
            units="bars",
            mode="raw",
        ),
        _spec(
            "h0_total_persistence",
            tier="secondary",
            formula_id="tda.h0.total_persistence",
            definition="Sum of finite positive H0 lifetimes.",
            units="return_units",
            mode="raw",
        ),
        _spec(
            "h1_total_persistence",
            tier="secondary",
            formula_id="tda.h1.total_persistence",
            definition="Sum of finite positive H1 lifetimes.",
            units="return_units",
            mode="raw",
        ),
        _spec(
            "h0_max_persistence",
            tier="secondary",
            formula_id="tda.h0.max_persistence",
            definition="Maximum finite positive H0 lifetime.",
            units="return_units",
            mode="raw",
        ),
        _spec(
            "h1_max_persistence",
            tier="secondary",
            formula_id="tda.h1.max_persistence",
            definition="Maximum finite positive H1 lifetime.",
            units="return_units",
            mode="raw",
        ),
        _spec(
            "h0_inv",
            tier="secondary",
            formula_id="tda.h0.inv",
            definition="Product of H0 birth-range width and maximum persistence.",
            units="return_units^2",
            mode="raw",
        ),
        _spec(
            "h1_inv",
            tier="secondary",
            formula_id="tda.h1.inv",
            definition="Product of H1 birth-range width and maximum persistence.",
            units="return_units^2",
            mode="raw",
        ),
        _spec(
            "h0_landscape_l2_norm_window_normalized",
            tier="secondary",
            formula_id="tda.h0.landscape_l2_norm.window_normalized",
            definition="H0 landscape L2 norm after within-window z-scoring of returns.",
            units="dimensionless",
            mode="normalized",
        ),
        _spec(
            "h1_landscape_l2_norm_window_normalized",
            tier="secondary",
            formula_id="tda.h1.landscape_l2_norm.window_normalized",
            definition="H1 landscape L2 norm after within-window z-scoring of returns.",
            units="dimensionless",
            mode="normalized",
        ),
        _spec(
            "h0_landscape_l2_normalized_fraction",
            tier="secondary",
            formula_id="tda.h0.landscape_l2_normalized_fraction",
            definition="normalized L2 / (raw L2 + normalized L2) for H0 landscapes.",
            units="dimensionless",
            mode="fraction",
        ),
        _spec(
            "h1_landscape_l2_normalized_fraction",
            tier="secondary",
            formula_id="tda.h1.landscape_l2_normalized_fraction",
            definition="normalized L2 / (raw L2 + normalized L2) for H1 landscapes.",
            units="dimensionless",
            mode="fraction",
        ),
        _spec(
            "h1_wasserstein1_prev",
            tier="secondary",
            formula_id="tda.h1.wasserstein1_prev",
            definition="1-Wasserstein distance between previous and current H1 diagrams.",
            units="return_units",
            mode="derivative",
        ),
        _spec(
            "h1_bottleneck_prev",
            tier="secondary",
            formula_id="tda.h1.bottleneck_prev",
            definition="Bottleneck distance between previous and current H1 diagrams.",
            units="return_units",
            mode="derivative",
        ),
        _spec(
            "h1_landscape2_distance_prev",
            tier="secondary",
            formula_id="tda.h1.landscape2_distance_prev",
            definition="Exact L2 landscape distance between previous and current H1 diagrams.",
            units="return_units^(3/2)",
            mode="derivative",
        ),
        _spec(
            "h1_betti1_distance_prev",
            tier="secondary",
            formula_id="tda.h1.betti1_distance_prev",
            definition="Exact L1 Betti-curve distance between previous and current H1 diagrams.",
            units="return_units*bars",
            mode="derivative",
        ),
        _spec(
            "h1_entropy_distance_prev",
            tier="secondary",
            formula_id="tda.h1.entropy_distance_prev",
            definition="Absolute H1 persistence entropy difference between consecutive windows.",
            units="nats",
            mode="derivative",
        ),
        _spec(
            "h1_wasserstein2_prev_window_normalized",
            tier="secondary",
            formula_id="tda.h1.wasserstein2_prev.window_normalized",
            definition="2-Wasserstein H1 derivative on within-window z-scored returns.",
            units="dimensionless",
            mode="derivative",
        ),
        # Exploratory persistence-image tier.
        _spec(
            "h1_persistence_image_sum",
            tier="exploratory",
            formula_id="tda.h1.persistence_image.sum",
            definition="Sum of the fixed-grid linear-weighting H1 persistence image.",
            units="return_units",
            mode="image",
        ),
        _spec(
            "h1_persistence_image_l2_norm",
            tier="exploratory",
            formula_id="tda.h1.persistence_image.l2_norm",
            definition="Euclidean (L2) norm of the fixed-grid H1 persistence image.",
            units="return_units",
            mode="image",
        ),
        _spec(
            "h1_persistence_image_max",
            tier="exploratory",
            formula_id="tda.h1.persistence_image.max",
            definition="Maximum pixel of the fixed-grid H1 persistence image.",
            units="return_units",
            mode="image",
        ),
    )


_COLUMN_SPECS = _column_specs()
_ALL_COLUMN_NAMES = tuple(spec.name for spec in _COLUMN_SPECS)


def feature_schema() -> dict[str, object]:
    """Return a fresh serializable description of the frozen feature contract."""
    columns: list[dict[str, object]] = []
    for spec in _COLUMN_SPECS:
        entry: dict[str, object] = {
            "name": spec.name,
            "dtype": "float64",
            "tier": spec.tier,
            "formula_id": spec.formula_id,
            "definition": spec.definition,
            "window_rule": spec.window_rule,
            "warmup_rule": spec.warmup_rule,
            "staleness_rule": spec.staleness_rule,
            "nan_policy": spec.nan_policy,
            "units": spec.units,
            "target": spec.target,
        }
        if spec.alias is not None:
            entry["analysis_plan_alias"] = spec.alias
        columns.append(entry)
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "description": (
            "Frozen Phase 1 causal topological feature contract. Public derivative columns "
            "use the PHASE1_PLAN/TODO names; analysis_plan_alias records the equivalent "
            "ANALYSIS_PLAN general homological derivative names."
        ),
        "feature_order": list(_ALL_COLUMN_NAMES),
        "name_aliases": {
            "h1_homological_derivative": "h1_wasserstein2_prev",
            "h1_homological_derivative_z": "h1_wasserstein2_prev_z",
        },
        "columns": columns,
    }


def export_feature_schema(path: str | Path) -> Path:
    """Write the canonical schema JSON to ``path`` and return the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(feature_schema(), indent=2) + "\n", encoding="utf-8")
    return target


@dataclass(frozen=True)
class TopologicalFeatureResult:
    """Immutable extraction result with a read-only value matrix."""

    index: pd.Index
    columns: tuple[str, ...]
    values: np.ndarray

    def to_frame(self) -> pd.DataFrame:
        """Return a fresh mutable DataFrame copy of the result."""
        return pd.DataFrame(self.values.copy(), index=self.index, columns=list(self.columns))


class TopologicalFeatureExtractor:
    """Causal topological feature extractor driven by a frozen config."""

    def __init__(self, config: TopologicalFeatureConfig | None = None) -> None:
        if config is None:
            config = TopologicalFeatureConfig()
        if not isinstance(config, TopologicalFeatureConfig):
            raise TypeError("config must be a TopologicalFeatureConfig or None")
        self._config = config

    @property
    def config(self) -> TopologicalFeatureConfig:
        return self._config

    def _daily_normalization_sources(self, returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute daily-grid raw source series used by causal z-normalization.

        For ``stride > 1`` the extractor runs this additional daily persistence
        and vectorization pass so trailing z-scores still span
        ``normalization_window`` trading-day observations rather than emitted
        rows. The cost is intentional; no cache or optimization is applied in
        this phase, and the P1.7 benchmark will measure it for strides 5 and 10.
        """
        cfg = self._config
        minimum_embedding_length = (cfg.dim - 1) * cfg.delay + 2
        l2_values: list[float] = []
        derivative_values: list[float] = []
        recent_h1: deque[PersistenceDiagram | None] = deque(maxlen=cfg.stride)
        for window in iter_causal_windows(
            returns,
            cfg.window,
            1,
            timestamps=None,
            min_periods=cfg.window,
        ):
            window_values = np.array(window.values, copy=True)
            valid = (
                window_values.size == cfg.window
                and window_values.size >= minimum_embedding_length
                and bool(np.all(np.isfinite(window_values)))
            )
            current_h1: PersistenceDiagram | None = None
            if valid:
                embedding = takens_embedding(window_values, cfg.dim, cfg.delay)
                diagrams = compute_persistence(embedding.points, maxdim=cfg.maxdim)
                current_h1 = diagrams[1]
                l2_values.append(float(landscape_norms(current_h1).l2))
            else:
                l2_values.append(float("nan"))
            if len(recent_h1) == cfg.stride:
                previous_h1 = recent_h1[0]
                if previous_h1 is not None and current_h1 is not None and cfg.stride > 1:
                    derivative_values.append(wasserstein_distance(previous_h1, current_h1, p=2.0))
                else:
                    derivative_values.append(float("nan"))
            else:
                derivative_values.append(float("nan"))
            recent_h1.append(current_h1)
        return (
            np.asarray(l2_values, dtype=float),
            np.asarray(derivative_values, dtype=float),
        )

    def extract(
        self,
        values: object,
        *,
        timestamps: object = None,
    ) -> TopologicalFeatureResult:
        """Extract causal topological features for every emitted evaluation window."""
        returns = _validate_returns(values)
        cfg = self._config
        selected = tuple(spec.name for spec in _COLUMN_SPECS if spec.tier in set(cfg.feature_tiers))
        minimum_embedding_length = (cfg.dim - 1) * cfg.delay + 2

        rows: list[dict[str, float]] = []
        emitted_timestamps: list[object] = []
        previous_valid = False
        previous_h1: PersistenceDiagram | None = None
        previous_h1_normalized: PersistenceDiagram | None = None

        windows = iter_causal_windows(
            returns,
            cfg.window,
            cfg.stride,
            timestamps=timestamps,
            min_periods=cfg.window,
        )
        for row_number, window in enumerate(windows):
            emitted_timestamps.append(window.timestamp)
            row: dict[str, float] = {name: float("nan") for name in _ALL_COLUMN_NAMES}
            row["has_previous"] = 0.0 if row_number == 0 else 1.0
            row["window_valid"] = 0.0
            row["derivative_valid"] = 0.0
            row["window_normalization_applied"] = 0.0
            row["h1_truncated"] = 0.0

            window_values = np.array(window.values, copy=True)
            valid = (
                window_values.size == cfg.window
                and window_values.size >= minimum_embedding_length
                and bool(np.all(np.isfinite(window_values)))
            )
            current_h1: PersistenceDiagram | None = None
            current_h1_normalized: PersistenceDiagram | None = None
            if valid:
                embedding = takens_embedding(window_values, cfg.dim, cfg.delay)
                diagrams = compute_persistence(embedding.points, maxdim=cfg.maxdim)
                h0 = diagrams[0]
                h1 = diagrams[1]
                current_h1 = h1

                mean = float(np.mean(window_values))
                std = float(np.std(window_values, ddof=0))
                is_constant = bool(np.all(window_values == window_values[0]))
                if not is_constant and std > 0.0:
                    normalized_window = (window_values - mean) / std
                    normalized_embedding = takens_embedding(normalized_window, cfg.dim, cfg.delay)
                    normalized_diagrams = compute_persistence(
                        normalized_embedding.points, maxdim=cfg.maxdim
                    )
                    h0_normalized = normalized_diagrams[0]
                    h1_normalized = normalized_diagrams[1]
                    normalization_applied = 1.0
                else:
                    h0_normalized = h0
                    h1_normalized = h1
                    normalization_applied = 0.0
                current_h1_normalized = h1_normalized

                h0_norms = landscape_norms(h0)
                h1_norms = landscape_norms(h1)
                h0_betti = betti_summary(h0, cfg.betti_grid)
                h1_betti = betti_summary(h1, cfg.betti_grid)
                h0_desc = diagram_descriptors(h0)
                h1_desc = diagram_descriptors(h1)
                h0_norm_l2 = landscape_norms(h0_normalized).l2
                h1_norm_l2 = landscape_norms(h1_normalized).l2

                h0_fraction_denominator = h0_norms.l2 + h0_norm_l2
                h1_fraction_denominator = h1_norms.l2 + h1_norm_l2
                h0_fraction = (
                    h0_norm_l2 / h0_fraction_denominator
                    if h0_fraction_denominator > 0.0
                    else float("nan")
                )
                h1_fraction = (
                    h1_norm_l2 / h1_fraction_denominator
                    if h1_fraction_denominator > 0.0
                    else float("nan")
                )
                image = persistence_image(
                    h1,
                    resolution=cfg.image_resolution,
                    sigma=cfg.image_sigma,
                    weighting="linear",
                    x_range=cfg.image_x_range,
                    y_range=cfg.image_y_range,
                )

                row.update(
                    {
                        "window_valid": 1.0,
                        "window_normalization_applied": normalization_applied,
                        "h1_truncated": 1.0 if h1.truncated else 0.0,
                        "h0_landscape_l1_norm": h0_norms.l1,
                        "h0_landscape_l2_norm": h0_norms.l2,
                        "h0_landscape_linf_norm": h0_norms.linf,
                        "h1_landscape_l1_norm": h1_norms.l1,
                        "h1_landscape_l2_norm": h1_norms.l2,
                        "h1_landscape_linf_norm": h1_norms.linf,
                        "h0_persistence_entropy": persistence_entropy(h0),
                        "h1_persistence_entropy": persistence_entropy(h1),
                        "h0_betti_integral": h0_betti.integral,
                        "h0_betti_mean": h0_betti.mean,
                        "h0_betti_max": h0_betti.max,
                        "h1_betti_integral": h1_betti.integral,
                        "h1_betti_mean": h1_betti.mean,
                        "h1_betti_max": h1_betti.max,
                        "h0_bar_count": float(h0_desc.count),
                        "h1_bar_count": float(h1_desc.count),
                        "h0_total_persistence": h0_desc.total_persistence,
                        "h1_total_persistence": h1_desc.total_persistence,
                        "h0_max_persistence": h0_desc.max_persistence,
                        "h1_max_persistence": h1_desc.max_persistence,
                        "h0_inv": h0_desc.inv,
                        "h1_inv": h1_desc.inv,
                        "h0_landscape_l2_norm_window_normalized": h0_norm_l2,
                        "h1_landscape_l2_norm_window_normalized": h1_norm_l2,
                        "h0_landscape_l2_normalized_fraction": h0_fraction,
                        "h1_landscape_l2_normalized_fraction": h1_fraction,
                        "h1_persistence_image_sum": float(np.sum(image)),
                        "h1_persistence_image_l2_norm": float(np.sqrt(np.sum(image * image))),
                        "h1_persistence_image_max": float(np.max(image)),
                    }
                )

                if row_number > 0 and previous_valid and previous_h1 is not None:
                    assert current_h1 is not None
                    assert current_h1_normalized is not None
                    assert previous_h1_normalized is not None
                    row["derivative_valid"] = 1.0
                    row["h1_wasserstein2_prev"] = homological_derivative(
                        previous_h1, current_h1, p=2.0
                    )
                    row["h1_wasserstein1_prev"] = wasserstein_distance(
                        previous_h1, current_h1, p=1.0
                    )
                    row["h1_bottleneck_prev"] = bottleneck_distance(previous_h1, current_h1)
                    row["h1_landscape2_distance_prev"] = landscape_distance(
                        previous_h1, current_h1, p=2.0
                    )
                    row["h1_betti1_distance_prev"] = betti_distance(previous_h1, current_h1, p=1.0)
                    row["h1_entropy_distance_prev"] = entropy_distance(previous_h1, current_h1)
                    row["h1_wasserstein2_prev_window_normalized"] = wasserstein_distance(
                        previous_h1_normalized, current_h1_normalized, p=2.0
                    )

                previous_valid = True
                previous_h1 = current_h1
                previous_h1_normalized = current_h1_normalized
            else:
                previous_valid = False
                previous_h1 = None
                previous_h1_normalized = None
            rows.append(row)

        if rows:
            if cfg.stride == 1:
                raw_l2 = np.array([row["h1_landscape_l2_norm"] for row in rows], dtype=float)
                raw_derivative = np.array(
                    [row["h1_wasserstein2_prev"] for row in rows], dtype=float
                )
                z_l2 = trailing_robust_z(
                    raw_l2,
                    lookback=cfg.normalization_window,
                    min_periods=cfg.normalization_min_periods,
                )
                z_derivative = trailing_robust_z(
                    raw_derivative,
                    lookback=cfg.normalization_window,
                    min_periods=cfg.normalization_min_periods,
                )
            else:
                daily_l2, daily_derivative = self._daily_normalization_sources(returns)
                emitted_positions = np.arange(0, len(daily_l2), cfg.stride)
                z_l2_daily = trailing_robust_z(
                    daily_l2,
                    lookback=cfg.normalization_window,
                    min_periods=cfg.normalization_min_periods,
                )
                z_derivative_daily = trailing_robust_z(
                    daily_derivative,
                    lookback=cfg.normalization_window,
                    min_periods=cfg.normalization_min_periods,
                )
                z_l2 = z_l2_daily[emitted_positions]
                z_derivative = z_derivative_daily[emitted_positions]
            for position, row in enumerate(rows):
                row["h1_landscape_l2_norm_z"] = float(z_l2[position])
                row["h1_wasserstein2_prev_z"] = float(z_derivative[position])

        if rows:
            matrix = np.array([[row[name] for name in selected] for row in rows], dtype=float)
        else:
            matrix = np.empty((0, len(selected)), dtype=float)
        matrix.setflags(write=False)
        if emitted_timestamps:
            index = pd.Index(emitted_timestamps)
        else:
            index = pd.Index([], dtype=int)
        return TopologicalFeatureResult(index=index, columns=selected, values=matrix)


def extract_topological_features(
    values: object,
    *,
    config: TopologicalFeatureConfig | None = None,
    timestamps: object = None,
) -> TopologicalFeatureResult:
    """Convenience wrapper around :class:`TopologicalFeatureExtractor`."""
    return TopologicalFeatureExtractor(config).extract(values, timestamps=timestamps)
