"""Configuration loading and validation for the TDA Quant Engine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "1.0.1"
REQUIRED_PATH_KEYS: tuple[str, ...] = (
    "earnings_raw",
    "earnings_clean",
    "prices_parquet",
    "failed_tickers",
    "market_data",
    "prices_clean",
    "earnings_clean_parquet",
    "labels_parquet",
    "manifest",
)
REQUIRED_DATA_PATHS: tuple[str, ...] = ("raw", "processed", "external", "metadata")


@dataclass(frozen=True)
class DataConfig:
    min_history_days: int = 500
    min_start_date: str | None = None
    max_abs_return: float = 0.5
    max_ratio_jump: float = 0.5
    price_field: str = "adj_close"


@dataclass(frozen=True)
class LabelConfig:
    horizon_days: int = 20
    drawdown_threshold: float = 0.07
    horizon_sensitivity: tuple[int, ...] = (10,)
    threshold_sensitivity: tuple[float, ...] = (0.05, 0.10)


@dataclass(frozen=True)
class ValidationConfig:
    train_years: int = 5
    test_months: int = 6
    embargo_days: int = 20
    expanding: bool = True
    min_train_days: int = 252


@dataclass(frozen=True)
class EmbeddingConfig:
    window: int = 100
    stride: int = 1
    stride_sensitivity: tuple[int, ...] = (5, 10)
    dim_range: tuple[int, int] = (3, 5)
    max_delay: int = 20


@dataclass(frozen=True)
class TopologyConfig:
    homology_dimensions: tuple[int, ...] = (0, 1)


@dataclass(frozen=True)
class MarketConfig:
    symbols: tuple[str, ...] = ("^GSPC", "^VIX")
    index_symbol: str = "^GSPC"
    start: str = "2003-01-01"
    end: str = "2026-12-31"


@dataclass(frozen=True)
class PathsConfig:
    root: Path
    data_raw: Path
    data_processed: Path
    data_external: Path
    data_metadata: Path
    reports: Path
    earnings_raw: Path
    earnings_clean: Path
    prices_parquet: Path
    failed_tickers: Path
    market_data: Path
    prices_clean: Path
    earnings_clean_parquet: Path
    labels_parquet: Path
    manifest: Path


@dataclass(frozen=True)
class ProjectConfig:
    paths: PathsConfig
    data: DataConfig
    labels: LabelConfig
    validation: ValidationConfig
    embedding: EmbeddingConfig
    topology: TopologyConfig
    market: MarketConfig
    protocol_version: str = PROTOCOL_VERSION


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


def _mapping(params: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = params.get(key, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"config field '{key}' must be a mapping")
    return dict(value)


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int,)):
        raise ValueError(f"config field '{field}' must be an integer, got {value!r}")
    return int(value)


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config field '{field}' must be a number, got {value!r}")
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"config field '{field}' must be finite")
    return result


def _integer_tuple(value: Any, field: str) -> tuple[int, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"config field '{field}' must be a list of integers")
    if len(value) == 0:
        raise ValueError(f"config field '{field}' must not be empty")
    return tuple(_integer(item, field) for item in value)


def _float_tuple(value: Any, field: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"config field '{field}' must be a list of numbers")
    if len(value) == 0:
        raise ValueError(f"config field '{field}' must not be empty")
    return tuple(_number(item, field) for item in value)


def _validate_data(data: DataConfig) -> None:
    if data.min_history_days < 1:
        raise ValueError("config field 'data.min_history_days' must be >= 1")
    if data.max_abs_return <= 0:
        raise ValueError("config field 'data.max_abs_return' must be > 0")
    if data.max_ratio_jump <= 0:
        raise ValueError("config field 'data.max_ratio_jump' must be > 0")
    if not data.price_field:
        raise ValueError("config field 'data.price_field' must be non-empty")


def _validate_labels(labels: LabelConfig) -> None:
    if labels.horizon_days < 1:
        raise ValueError("config field 'labels.horizon_days' must be >= 1")
    if not 0.0 < labels.drawdown_threshold < 1.0:
        raise ValueError("config field 'labels.drawdown_threshold' must lie in (0, 1)")
    if any(horizon < 1 for horizon in labels.horizon_sensitivity):
        raise ValueError("config field 'labels.horizon_sensitivity' must contain >= 1")
    if any(not 0.0 < t < 1.0 for t in labels.threshold_sensitivity):
        raise ValueError("config field 'labels.threshold_sensitivity' must lie in (0, 1)")


def _validate_validation(validation: ValidationConfig) -> None:
    if validation.train_years < 1:
        raise ValueError("config field 'validation.train_years' must be >= 1")
    if validation.test_months < 1:
        raise ValueError("config field 'validation.test_months' must be >= 1")
    if validation.embargo_days < 0:
        raise ValueError("config field 'validation.embargo_days' must be >= 0")
    if validation.min_train_days < 1:
        raise ValueError("config field 'validation.min_train_days' must be >= 1")


def _validate_embedding(embedding: EmbeddingConfig) -> None:
    if embedding.window < 2:
        raise ValueError("config field 'embedding.window' must be >= 2")
    if embedding.stride < 1:
        raise ValueError("config field 'embedding.stride' must be >= 1")
    if any(stride < 1 for stride in embedding.stride_sensitivity):
        raise ValueError("config field 'embedding.stride_sensitivity' must contain >= 1")
    low, high = embedding.dim_range
    if low < 1 or high < low:
        raise ValueError("config field 'embedding.dim_range' must satisfy 1 <= low <= high")
    if embedding.max_delay < 1:
        raise ValueError("config field 'embedding.max_delay' must be >= 1")


def _validate_topology(topology: TopologyConfig) -> None:
    dims = topology.homology_dimensions
    if len(dims) == 0:
        raise ValueError("config field 'topology.homology_dimensions' must not be empty")
    if any(dim < 0 for dim in dims):
        raise ValueError("config field 'topology.homology_dimensions' must be non-negative")
    if tuple(sorted(set(dims))) != dims:
        raise ValueError("config field 'topology.homology_dimensions' must be sorted and unique")
    expected = tuple(range(len(dims)))
    if dims != expected:
        raise ValueError("config field 'topology.homology_dimensions' must be contiguous from 0")


def _validate_paths(raw_paths: Mapping[str, Any], *, root: Path) -> PathsConfig:
    data_section = raw_paths.get("data")
    if not isinstance(data_section, Mapping):
        raise ValueError("paths.yaml missing required section 'data'")
    for key in REQUIRED_DATA_PATHS:
        if key not in data_section:
            raise ValueError(f"paths.yaml missing required key: data.{key}")

    files = raw_paths.get("files")
    if not isinstance(files, Mapping):
        raise ValueError("paths.yaml missing required section 'files'")
    for key in REQUIRED_PATH_KEYS:
        if key not in files:
            raise ValueError(f"paths.yaml missing required key: files.{key}")

    def path_for(key: str) -> Path:
        return root / str(files[key])

    reports_relative = raw_paths.get("reports", "reports")
    return PathsConfig(
        root=root,
        data_raw=root / str(data_section["raw"]),
        data_processed=root / str(data_section["processed"]),
        data_external=root / str(data_section["external"]),
        data_metadata=root / str(data_section["metadata"]),
        reports=root / str(reports_relative),
        earnings_raw=path_for("earnings_raw"),
        earnings_clean=path_for("earnings_clean"),
        prices_parquet=path_for("prices_parquet"),
        failed_tickers=path_for("failed_tickers"),
        market_data=path_for("market_data"),
        prices_clean=path_for("prices_clean"),
        earnings_clean_parquet=path_for("earnings_clean_parquet"),
        labels_parquet=path_for("labels_parquet"),
        manifest=path_for("manifest"),
    )


def load_config(root: Path | str | None = None) -> ProjectConfig:
    """Load and validate ``config/parameters.yaml`` and ``config/paths.yaml``.

    Parameters
    ----------
    root:
        Project root. Defaults to the repository that contains this package.
    """
    project_root = Path(root).resolve() if root is not None else PROJECT_ROOT
    params = _read_yaml(project_root / "config" / "parameters.yaml")
    raw_paths = _read_yaml(project_root / "config" / "paths.yaml")

    raw_data = _mapping(params, "data")
    raw_labels = _mapping(params, "labels")
    raw_validation = _mapping(params, "validation")
    raw_embedding = _mapping(params, "embedding")
    raw_topology = _mapping(params, "topology")
    raw_market = _mapping(params, "market")

    data = DataConfig(
        min_history_days=_integer(raw_data.get("min_history_days", 500), "data.min_history_days"),
        min_start_date=raw_data.get("min_start_date"),
        max_abs_return=_number(raw_data.get("max_abs_return", 0.5), "data.max_abs_return"),
        max_ratio_jump=_number(raw_data.get("max_ratio_jump", 0.5), "data.max_ratio_jump"),
        price_field=str(raw_data.get("price_field", "adj_close")),
    )
    labels = LabelConfig(
        horizon_days=_integer(raw_labels.get("horizon_days", 20), "labels.horizon_days"),
        drawdown_threshold=_number(
            raw_labels.get("drawdown_threshold", 0.07),
            "labels.drawdown_threshold",
        ),
        horizon_sensitivity=_integer_tuple(
            raw_labels.get("horizon_sensitivity", (10,)),
            "labels.horizon_sensitivity",
        ),
        threshold_sensitivity=_float_tuple(
            raw_labels.get("threshold_sensitivity", (0.05, 0.10)),
            "labels.threshold_sensitivity",
        ),
    )
    validation = ValidationConfig(
        train_years=_integer(raw_validation.get("train_years", 5), "validation.train_years"),
        test_months=_integer(raw_validation.get("test_months", 6), "validation.test_months"),
        embargo_days=_integer(raw_validation.get("embargo_days", 20), "validation.embargo_days"),
        expanding=bool(raw_validation.get("expanding", True)),
        min_train_days=_integer(
            raw_validation.get("min_train_days", 252), "validation.min_train_days"
        ),
    )
    raw_dim_range = raw_embedding.get("dim_range", (3, 5))
    dim_range_values = _integer_tuple(raw_dim_range, "embedding.dim_range")
    if len(dim_range_values) != 2:
        raise ValueError("config field 'embedding.dim_range' must have two values")
    embedding = EmbeddingConfig(
        window=_integer(raw_embedding.get("window", 100), "embedding.window"),
        stride=_integer(raw_embedding.get("stride", 1), "embedding.stride"),
        stride_sensitivity=_integer_tuple(
            raw_embedding.get("stride_sensitivity", (5, 10)),
            "embedding.stride_sensitivity",
        ),
        dim_range=(dim_range_values[0], dim_range_values[1]),
        max_delay=_integer(raw_embedding.get("max_delay", 20), "embedding.max_delay"),
    )
    topology = TopologyConfig(
        homology_dimensions=_integer_tuple(
            raw_topology.get("homology_dimensions", (0, 1)),
            "topology.homology_dimensions",
        )
    )
    market = MarketConfig(
        symbols=tuple(str(symbol) for symbol in raw_market.get("symbols", ("^GSPC", "^VIX"))),
        index_symbol=str(raw_market.get("index_symbol", "^GSPC")),
        start=str(raw_market.get("start", "2003-01-01")),
        end=str(raw_market.get("end", "2026-12-31")),
    )

    _validate_data(data)
    _validate_labels(labels)
    _validate_validation(validation)
    _validate_embedding(embedding)
    _validate_topology(topology)
    if not market.symbols:
        raise ValueError("config field 'market.symbols' must not be empty")
    if not market.index_symbol:
        raise ValueError("config field 'market.index_symbol' must be non-empty")

    paths = _validate_paths(raw_paths, root=project_root)
    protocol_version = str(params.get("protocol_version", PROTOCOL_VERSION))
    if not protocol_version:
        raise ValueError("config field 'protocol_version' must be non-empty")

    return ProjectConfig(
        paths=paths,
        data=data,
        labels=labels,
        validation=validation,
        embedding=embedding,
        topology=topology,
        market=market,
        protocol_version=protocol_version,
    )
