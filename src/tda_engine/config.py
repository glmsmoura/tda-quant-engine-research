"""Configuration loading for the TDA Quant Engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataConfig:
    min_history_days: int = 500
    min_start_date: str | None = None
    max_abs_return: float = 0.5
    price_field: str = "adj_close"


@dataclass(frozen=True)
class LabelConfig:
    horizon_days: int = 20
    drawdown_threshold: float = 0.07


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
    stride: int = 10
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


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


def load_config(root: Path | str | None = None) -> ProjectConfig:
    """Load ``config/parameters.yaml`` and ``config/paths.yaml``.

    Parameters
    ----------
    root:
        Project root. Defaults to the repository that contains this package.
    """
    project_root = Path(root).resolve() if root is not None else PROJECT_ROOT
    params = _read_yaml(project_root / "config" / "parameters.yaml")
    raw_paths = _read_yaml(project_root / "config" / "paths.yaml")

    data = params.get("data", {})
    labels = params.get("labels", {})
    validation = params.get("validation", {})
    embedding = params.get("embedding", {})
    topology = params.get("topology", {})
    market = params.get("market", {})

    dim_range = tuple(int(value) for value in embedding.get("dim_range", (3, 5)))
    homology = tuple(int(value) for value in topology.get("homology_dimensions", (0, 1)))

    files = raw_paths["files"]

    def path_for(key: str) -> Path:
        return project_root / files[key]

    paths = PathsConfig(
        root=project_root,
        data_raw=project_root / raw_paths["data"]["raw"],
        data_processed=project_root / raw_paths["data"]["processed"],
        data_external=project_root / raw_paths["data"]["external"],
        data_metadata=project_root / raw_paths["data"]["metadata"],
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

    return ProjectConfig(
        paths=paths,
        data=DataConfig(**data),
        labels=LabelConfig(**labels),
        validation=ValidationConfig(**validation),
        embedding=EmbeddingConfig(
            window=int(embedding.get("window", 100)),
            stride=int(embedding.get("stride", 10)),
            dim_range=dim_range,
            max_delay=int(embedding.get("max_delay", 20)),
        ),
        topology=TopologyConfig(homology_dimensions=homology),
        market=MarketConfig(
            symbols=tuple(market.get("symbols", ("^GSPC", "^VIX"))),
            index_symbol=market.get("index_symbol", "^GSPC"),
            start=market.get("start", "2003-01-01"),
            end=market.get("end", "2026-12-31"),
        ),
    )
