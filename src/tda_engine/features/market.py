"""Phase 2 causal market feature pipeline with fold-locked Takens parameters."""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tda_engine.data.splits import Fold
from tda_engine.embedding.diagnostics import fit_embedding_parameters
from tda_engine.embedding.takens import takens_embedding
from tda_engine.embedding.windows import iter_causal_windows
from tda_engine.features.baseline import BASELINE_FEATURE_COLUMNS, BaselineFeatureBuilder
from tda_engine.features.normalization import trailing_robust_z
from tda_engine.features.topological import PRIMARY_FEATURE_COLUMNS
from tda_engine.features.volatility import log_returns
from tda_engine.topology.backend import compute_persistence
from tda_engine.topology.distances import homological_derivative
from tda_engine.topology.vectorize import landscape_norms

PRIMARY_TDA_COLUMNS: tuple[str, ...] = PRIMARY_FEATURE_COLUMNS
DEFAULT_NORMALIZATION_WINDOW = 252
DEFAULT_NORMALIZATION_MIN_PERIODS = 60

MARKET_METADATA_COLUMNS: tuple[str, ...] = (
    "embedding_fold",
    "embedding_dim",
    "embedding_delay",
    "is_locked_test_row",
    "mask_B",
    "mask_T_primary",
    "mask_B_T_primary",
)
FOLD_PARAM_COLUMNS: tuple[str, ...] = (
    "fold",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
    "train_rows",
    "test_rows",
    "embedding_dim",
    "embedding_delay",
    "dimension_fallback",
    "delay_fallback",
)


@dataclass(frozen=True)
class MarketFeatureBuild:
    """Aligned market feature table, per-fold embedding parameters and run stats."""

    features: pd.DataFrame
    fold_params: pd.DataFrame
    stats: dict[str, Any] = field(default_factory=dict)


def _validate_returns_series(returns: object) -> pd.Series:
    if not isinstance(returns, pd.Series):
        raise ValueError("returns must be a pandas Series")
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns must have a DatetimeIndex")
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise ValueError("returns index must be unique and increasing")
    if pd.api.types.is_bool_dtype(returns.dtype):
        raise ValueError("returns must be numeric")
    values = returns.to_numpy(dtype=float, copy=True)
    if np.isinf(values).any():
        raise ValueError("returns must not contain infinite values")
    return pd.Series(values, index=returns.index.copy(), name="log_return")


def _validate_positive_int(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def extract_primary_tda(
    returns: pd.Series,
    *,
    dim: int,
    delay: int,
    window: int = 100,
    normalization_window: int = DEFAULT_NORMALIZATION_WINDOW,
    normalization_min_periods: int = DEFAULT_NORMALIZATION_MIN_PERIODS,
) -> pd.DataFrame:
    """Extract the four frozen primary TDA columns for one fixed ``(dim, delay)``.

    The computation mirrors the frozen Phase 1 stride-1 primary contract exactly
    while avoiding secondary/exploratory vectorizations. Emitted rows start at
    the first full window ending at index ``window - 1``.
    """
    series = _validate_returns_series(returns)
    dim_value = _validate_positive_int(dim, "dim")
    delay_value = _validate_positive_int(delay, "delay")
    window_value = _validate_positive_int(window, "window", minimum=2)
    norm_window = _validate_positive_int(normalization_window, "normalization_window")
    min_periods = _validate_positive_int(normalization_min_periods, "normalization_min_periods")
    if min_periods > norm_window:
        raise ValueError("normalization_min_periods must be <= normalization_window")
    if len(series) < window_value:
        raise ValueError("returns length must be >= window")

    values = series.to_numpy(dtype=float, copy=True)
    minimum_embedding_length = (dim_value - 1) * delay_value + 2
    l2_values: list[float] = []
    derivative_values: list[float] = []
    emitted: list[object] = []
    previous_valid = False
    previous_h1 = None
    for row_number, window_obj in enumerate(
        iter_causal_windows(
            values,
            window_value,
            1,
            timestamps=series.index,
            min_periods=window_value,
        )
    ):
        emitted.append(window_obj.timestamp)
        window_values = np.array(window_obj.values, copy=True)
        valid = (
            window_values.size == window_value
            and window_values.size >= minimum_embedding_length
            and bool(np.all(np.isfinite(window_values)))
        )
        current_h1 = None
        if valid:
            embedding = takens_embedding(window_values, dim_value, delay_value)
            diagrams = compute_persistence(embedding.points, maxdim=1)
            current_h1 = diagrams[1]
            l2_values.append(float(landscape_norms(current_h1).l2))
        else:
            l2_values.append(float("nan"))
        if row_number > 0 and previous_valid and previous_h1 is not None and current_h1 is not None:
            derivative_values.append(float(homological_derivative(previous_h1, current_h1, p=2.0)))
        else:
            derivative_values.append(float("nan"))
        if valid and current_h1 is not None:
            previous_valid = True
            previous_h1 = current_h1
        else:
            previous_valid = False
            previous_h1 = None

    raw_l2 = np.asarray(l2_values, dtype=float)
    raw_derivative = np.asarray(derivative_values, dtype=float)
    z_l2 = trailing_robust_z(raw_l2, lookback=norm_window, min_periods=min_periods)
    z_derivative = trailing_robust_z(raw_derivative, lookback=norm_window, min_periods=min_periods)
    if emitted:
        index = pd.Index(emitted)
    else:
        index = pd.Index([], dtype=int)
    frame = pd.DataFrame(
        np.column_stack([raw_l2, z_l2, raw_derivative, z_derivative]),
        index=index,
        columns=list(PRIMARY_TDA_COLUMNS),
    )
    return frame


def select_fold_embedding_parameters(
    *,
    returns: pd.Series,
    folds: Sequence[Fold],
    dim_range: tuple[int, int] = (3, 5),
    max_delay: int = 20,
) -> pd.DataFrame:
    """Select AMI/FNN ``(dim, delay)`` on each fold's training rows only."""
    series = _validate_returns_series(returns)
    if not folds:
        raise ValueError("folds must not be empty")
    records: list[dict[str, Any]] = []
    for fold in folds:
        train_values = series.iloc[fold.train_idx].dropna().to_numpy(dtype=float)
        if train_values.size == 0:
            raise ValueError(f"fold {fold.fold} has no finite training returns")
        dim_value, delay_value, diagnostics = fit_embedding_parameters(
            train_values, dim_range, max_delay
        )
        records.append(
            {
                "fold": int(fold.fold),
                "train_start": fold.train_start,
                "train_end": fold.train_end,
                "test_start": fold.test_start,
                "test_end": fold.test_end,
                "train_rows": int(fold.n_train),
                "test_rows": int(fold.n_test),
                "embedding_dim": int(dim_value),
                "embedding_delay": int(delay_value),
                "dimension_fallback": bool(diagnostics.dimension_fallback),
                "delay_fallback": bool(diagnostics.delay_fallback),
            }
        )
    return pd.DataFrame(records, columns=list(FOLD_PARAM_COLUMNS))


def _validate_prices_frame(panel_prices: object) -> pd.DataFrame:
    if not isinstance(panel_prices, pd.DataFrame):
        raise ValueError("panel_prices must be a pandas DataFrame")
    if not isinstance(panel_prices.index, pd.DatetimeIndex):
        raise ValueError("panel_prices must have a DatetimeIndex")
    if panel_prices.index.has_duplicates or not panel_prices.index.is_monotonic_increasing:
        raise ValueError("panel_prices index must be unique and increasing")
    values = panel_prices.to_numpy(dtype=float, copy=True)
    if np.any(np.isfinite(values) & (values <= 0.0)) or np.isinf(values).any():
        raise ValueError("panel_prices finite values must be strictly positive")
    return pd.DataFrame(values, index=panel_prices.index.copy(), columns=panel_prices.columns)


def _validate_price_series(prices: object, name: str) -> pd.Series:
    if not isinstance(prices, pd.Series):
        raise ValueError(f"{name} must be a pandas Series")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must have a DatetimeIndex")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be unique and increasing")
    if prices.empty:
        raise ValueError(f"{name} must not be empty")
    values = prices.to_numpy(dtype=float, copy=True)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive")
    return pd.Series(values, index=prices.index.copy(), name=name)


def build_market_features(
    *,
    gspc_prices: pd.Series,
    panel_prices: pd.DataFrame,
    vix_close: pd.Series,
    folds: Sequence[Fold],
    window: int = 100,
    dim_range: tuple[int, int] = (3, 5),
    max_delay: int = 20,
    normalization_window: int = DEFAULT_NORMALIZATION_WINDOW,
    normalization_min_periods: int = DEFAULT_NORMALIZATION_MIN_PERIODS,
) -> MarketFeatureBuild:
    """Build the aligned baseline + fold-locked primary TDA market feature table."""
    prices = _validate_price_series(gspc_prices, "gspc_prices")
    panel = _validate_prices_frame(panel_prices)
    vix = _validate_price_series(vix_close, "vix_close")
    if not folds:
        raise ValueError("folds must not be empty")
    dates = prices.index
    returns = log_returns(prices)
    panel_returns = np.log(panel / panel.shift(1))
    baseline = BaselineFeatureBuilder().build(returns, panel_returns, vix, timestamps=dates)

    started_selection = time.perf_counter()
    fold_params = select_fold_embedding_parameters(
        returns=returns, folds=folds, dim_range=dim_range, max_delay=max_delay
    )
    selection_seconds = time.perf_counter() - started_selection
    started_extract = time.perf_counter()
    pairs = sorted(
        {
            (int(row.embedding_dim), int(row.embedding_delay))
            for row in fold_params.itertuples(index=False)
        }
    )
    extractions: dict[tuple[int, int], pd.DataFrame] = {}
    for dim_value, delay_value in pairs:
        extractions[(dim_value, delay_value)] = extract_primary_tda(
            returns,
            dim=dim_value,
            delay=delay_value,
            window=window,
            normalization_window=normalization_window,
            normalization_min_periods=normalization_min_periods,
        )
    extraction_seconds = time.perf_counter() - started_extract

    tda = pd.DataFrame(np.nan, index=dates, columns=list(PRIMARY_TDA_COLUMNS))
    fold_ids = np.full(len(dates), -1, dtype=int)
    dims = np.zeros(len(dates), dtype=int)
    delays = np.zeros(len(dates), dtype=int)
    locked_test = np.zeros(len(dates), dtype=bool)
    ordered_folds = sorted(folds, key=lambda fold: int(fold.fold))
    params_by_fold = {
        int(row.fold): (int(row.embedding_dim), int(row.embedding_delay))
        for row in fold_params.itertuples(index=False)
    }
    first_test_start = int(ordered_folds[0].test_idx[0])
    if first_test_start > 0:
        dim0, delay0 = params_by_fold[int(ordered_folds[0].fold)]
        fold_ids[:first_test_start] = int(ordered_folds[0].fold)
        dims[:first_test_start] = dim0
        delays[:first_test_start] = delay0
        source = extractions[(dim0, delay0)]
        target_dates = dates[:first_test_start]
        aligned = source.reindex(target_dates)
        tda.loc[target_dates, list(PRIMARY_TDA_COLUMNS)] = aligned.to_numpy(dtype=float)
    for fold in ordered_folds:
        fold_id = int(fold.fold)
        dim_value, delay_value = params_by_fold[fold_id]
        positions = np.asarray(fold.test_idx, dtype=int)
        target_dates = dates[positions]
        fold_ids[positions] = fold_id
        dims[positions] = dim_value
        delays[positions] = delay_value
        locked_test[positions] = True
        aligned = extractions[(dim_value, delay_value)].reindex(target_dates)
        tda.loc[target_dates, list(PRIMARY_TDA_COLUMNS)] = aligned.to_numpy(dtype=float)
    if (fold_ids < 0).any():
        missing = int((fold_ids < 0).sum())
        raise ValueError(f"walk-forward folds leave {missing} dates without locked parameters")

    primary_values = tda.to_numpy(dtype=float)
    mask_b = baseline.row_mask.to_numpy(dtype=bool)
    mask_t = np.isfinite(primary_values).all(axis=1)
    mask_bt = mask_b & mask_t
    features = baseline.features.copy()
    for column in PRIMARY_TDA_COLUMNS:
        features[column] = tda[column].to_numpy(dtype=float)
    features["embedding_fold"] = fold_ids
    features["embedding_dim"] = dims
    features["embedding_delay"] = delays
    features["is_locked_test_row"] = locked_test
    features["mask_B"] = mask_b
    features["mask_T_primary"] = mask_t
    features["mask_B_T_primary"] = mask_bt
    stats = {
        "rows": int(len(features)),
        "fold_count": int(len(fold_params)),
        "window": int(window),
        "dim_range": [int(dim_range[0]), int(dim_range[1])],
        "max_delay": int(max_delay),
        "normalization_window": int(normalization_window),
        "normalization_min_periods": int(normalization_min_periods),
        "distinct_embedding_pairs": int(len(pairs)),
        "selection_seconds": float(selection_seconds),
        "extraction_seconds": float(extraction_seconds),
        "mask_B_rows": int(mask_b.sum()),
        "mask_T_primary_rows": int(mask_t.sum()),
        "mask_B_T_primary_rows": int(mask_bt.sum()),
        "locked_test_rows": int(locked_test.sum()),
    }
    return MarketFeatureBuild(features=features, fold_params=fold_params, stats=stats)


def build_market_feature_table_from_frames(
    *,
    gspc_prices: pd.Series,
    panel_prices: pd.DataFrame,
    vix_close: pd.Series,
    folds: Iterable[Fold],
    **kwargs: Any,
) -> MarketFeatureBuild:
    """Convenience wrapper accepting any fold iterable."""
    return build_market_features(
        gspc_prices=gspc_prices,
        panel_prices=panel_prices,
        vix_close=vix_close,
        folds=list(folds),
        **kwargs,
    )


def audit_market_feature_masks(
    features: pd.DataFrame,
    fold_params: pd.DataFrame,
    *,
    feature_columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Summarize mask compatibility, warm-up losses and per-fold missingness.

    Returns a JSON-serializable audit dictionary with overall and per-fold
    counts. Per-fold records cover only rows flagged by ``is_locked_test_row``
    inside each fold's test window with the matching ``embedding_fold``;
    pre-first-test rows carry the fold-0 parameters for table completeness but
    are not locked test observations and are excluded from per-fold counts.
    """
    if not isinstance(features, pd.DataFrame):
        raise ValueError("features must be a pandas DataFrame")
    if not isinstance(fold_params, pd.DataFrame):
        raise ValueError("fold_params must be a pandas DataFrame")
    required = {
        "embedding_fold",
        "is_locked_test_row",
        "mask_B",
        "mask_T_primary",
        "mask_B_T_primary",
    }
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"features missing required mask columns: {sorted(missing)}")
    if "fold" not in fold_params.columns:
        raise ValueError("fold_params must contain a fold column")
    columns = (
        list(feature_columns)
        if feature_columns is not None
        else [*BASELINE_FEATURE_COLUMNS, *PRIMARY_TDA_COLUMNS]
    )
    missing_columns = set(columns).difference(features.columns)
    if missing_columns:
        raise ValueError(f"features missing requested columns: {sorted(missing_columns)}")

    mask_b = features["mask_B"].to_numpy(dtype=bool)
    mask_t = features["mask_T_primary"].to_numpy(dtype=bool)
    mask_bt = features["mask_B_T_primary"].to_numpy(dtype=bool)
    compatibility = bool(np.array_equal(mask_bt, mask_b & mask_t))

    def _column_missing(frame: pd.DataFrame) -> dict[str, int]:
        return {column: int(frame[column].isna().sum()) for column in columns}

    def _mask_counts(frame: pd.DataFrame) -> dict[str, int]:
        return {
            "rows": int(len(frame)),
            "mask_B_rows": int(frame["mask_B"].to_numpy(dtype=bool).sum()),
            "mask_T_primary_rows": int(frame["mask_T_primary"].to_numpy(dtype=bool).sum()),
            "mask_B_T_primary_rows": int(frame["mask_B_T_primary"].to_numpy(dtype=bool).sum()),
        }

    overall: dict[str, Any] = dict(_mask_counts(features))
    overall["missing_by_column"] = _column_missing(features)
    overall["nonmissing_by_column"] = {
        column: int(len(features)) - overall["missing_by_column"][column] for column in columns
    }
    overall["first_finite_by_column"] = {}
    overall["leading_missing_by_column"] = {}
    for column in columns:
        finite_positions = np.flatnonzero(np.isfinite(features[column].to_numpy(dtype=float)))
        first_position = int(finite_positions[0]) if finite_positions.size else None
        overall["first_finite_by_column"][column] = first_position
        overall["leading_missing_by_column"][column] = (
            first_position if first_position is not None else int(len(features))
        )

    if not isinstance(features.index, pd.DatetimeIndex):
        raise ValueError("features index must be a DatetimeIndex")
    by_fold: list[dict[str, Any]] = []
    locked = features["is_locked_test_row"].to_numpy(dtype=bool)
    for record in fold_params.itertuples(index=False):
        fold_value = int(record.fold)
        test_start = pd.Timestamp(record.test_start)
        test_end = pd.Timestamp(record.test_end)
        in_test_range = (features.index >= test_start) & (features.index <= test_end)
        subset = features.loc[
            in_test_range & locked & (features["embedding_fold"].to_numpy(dtype=int) == fold_value)
        ]
        entry: dict[str, Any] = {
            "fold": fold_value,
            "test_start": str(record.test_start),
            "test_end": str(record.test_end),
        }
        entry.update(_mask_counts(subset))
        entry["missing_by_column"] = _column_missing(subset)
        entry["nonmissing_by_column"] = {
            column: int(len(subset)) - entry["missing_by_column"][column] for column in columns
        }
        by_fold.append(entry)

    return {
        "columns": columns,
        "mask_compatibility": {
            "mask_B_T_primary_equals_and": compatibility,
            "mask_T_primary_rows": int(mask_t.sum()),
            "mask_B_T_primary_rows": int(mask_bt.sum()),
        },
        "overall": overall,
        "by_fold": by_fold,
    }
