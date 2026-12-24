"""Causal baseline and critical-slowing-down feature contract (P1.6).

The builder maps daily index log returns, a panel of cross-sectional daily
log returns and a VIX close series onto a fixed seven-column feature frame.
Every output row at calendar timestamp ``t`` uses only observations dated
``<= t``. Inputs are aligned to the requested calendar without filling returns
or panel values; only VIX may be forward-filled from past observations within
the configured consecutive-session limit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BASELINE_FEATURE_COLUMNS: tuple[str, ...] = (
    "rv20",
    "rv60",
    "vix_log",
    "corr_mean_60",
    "corr_eig1_60",
    "csd_ar1_60",
    "csd_var_60",
)

_ANNUALIZATION = 252
_RV_SHORT_WINDOW = 20
_RV_LONG_WINDOW = 60
_CSD_WINDOW = 60
_CORR_WINDOW = 60
_EPS = float(np.finfo(np.float64).eps)


def _validate_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


@dataclass(frozen=True)
class BaselineFeatureConfig:
    """Frozen configuration for the baseline/CSD feature contract."""

    vix_ffill_limit: int = 5
    corr_min_obs: int = 30

    def __post_init__(self) -> None:
        vix_ffill_limit = _validate_int(self.vix_ffill_limit, "vix_ffill_limit", minimum=0)
        corr_min_obs = _validate_int(self.corr_min_obs, "corr_min_obs", minimum=2)
        if corr_min_obs > _CORR_WINDOW:
            raise ValueError("corr_min_obs must satisfy 2 <= corr_min_obs <= 60")
        object.__setattr__(self, "vix_ffill_limit", vix_ffill_limit)
        object.__setattr__(self, "corr_min_obs", corr_min_obs)


@dataclass(frozen=True)
class BaselineFeatureResult:
    """Baseline feature matrix and aligned all-feature-finite row mask."""

    features: pd.DataFrame
    row_mask: pd.Series


def _validate_calendar(
    value: object,
    name: str,
    *,
    require_datetime_index: bool = False,
) -> pd.DatetimeIndex:
    if isinstance(value, pd.DatetimeIndex):
        index = value.copy()
    else:
        if require_datetime_index:
            raise ValueError(f"{name} must be a DatetimeIndex")
        if isinstance(value, (str, bytes)):
            raise ValueError(f"{name} contains an invalid timestamp")
        try:
            raw = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} contains an invalid timestamp") from exc
        if raw.ndim != 1:
            raise ValueError(f"{name} must be a 1D sequence of timestamps")
        if raw.dtype.kind in ("b", "i", "u", "f", "c", "V", "m"):
            raise ValueError(f"{name} contains an invalid timestamp")
        try:
            index = pd.DatetimeIndex(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} contains an invalid timestamp") from exc

    if index.isna().any():
        raise ValueError(f"{name} contains a null or invalid timestamp")
    if index.has_duplicates:
        raise ValueError(f"{name} has duplicate dates")
    if not index.is_monotonic_increasing:
        raise ValueError(f"{name} must be increasing")
    return index


def _as_float_series(series: object, name: str) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise ValueError(f"{name} must be a pandas Series")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"{name} must contain numeric values")
    if not pd.api.types.is_numeric_dtype(series.dtype):
        raise ValueError(f"{name} must contain numeric values")
    try:
        values = series.astype("float64").copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if np.isinf(values.to_numpy(dtype=float)).any():
        raise ValueError(f"{name} must not contain infinite values")
    return values


def _as_float_panel(panel: object) -> pd.DataFrame:
    if not isinstance(panel, pd.DataFrame):
        raise ValueError("panel_returns must be a pandas DataFrame")
    if panel.columns.has_duplicates:
        raise ValueError("panel_returns has duplicate ticker columns")
    for column in panel.columns:
        dtype = panel[column].dtype
        if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_numeric_dtype(dtype):
            raise ValueError("panel_returns must contain numeric values")
    try:
        values = panel.astype("float64").copy()
    except (TypeError, ValueError) as exc:
        raise ValueError("panel_returns must contain numeric values") from exc
    if np.isinf(values.to_numpy(dtype=float)).any():
        raise ValueError("panel_returns must not contain infinite values")
    return values


def _rolling_sample_var(values: np.ndarray, window: int) -> np.ndarray:
    """Sample variance (ddof=1) over complete trailing windows, else NaN."""
    count = values.size
    output = np.full(count, np.nan, dtype=float)
    if count < window:
        return output
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    complete = np.isfinite(windows).all(axis=1)
    if not complete.any():
        return output
    valid = windows[complete]
    means = valid.mean(axis=1)
    centered = valid - means[:, None]
    variances = np.sum(centered * centered, axis=1) / float(window - 1)
    constant = valid.max(axis=1) == valid.min(axis=1)
    variances = np.where(constant, 0.0, variances)
    positions = np.flatnonzero(complete) + window - 1
    output[positions] = variances
    return output


def _rolling_csd_ar1(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing full-window lag-1 ACF with the frozen non-centred numerator formula."""
    count = values.size
    output = np.full(count, np.nan, dtype=float)
    if count < window:
        return output
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    complete = np.isfinite(windows).all(axis=1)
    if not complete.any():
        return output
    valid = windows[complete]
    means = valid.mean(axis=1)
    centered = valid - means[:, None]
    denominator = np.sum(centered * centered, axis=1)
    numerator = np.sum(centered[:, :-1] * centered[:, 1:], axis=1)
    constant = valid.max(axis=1) == valid.min(axis=1)
    defined = (~constant) & (denominator > 0.0)
    results = np.full(valid.shape[0], np.nan, dtype=float)
    results[defined] = numerator[defined] / denominator[defined]
    positions = np.flatnonzero(complete) + window - 1
    output[positions] = results
    return output


def _vix_log_with_forward_fill(values: np.ndarray, limit: int) -> np.ndarray:
    count = values.size
    filled = np.full(count, np.nan, dtype=float)
    last_value = np.nan
    missing_run = 0
    for position in range(count):
        value = values[position]
        if np.isfinite(value):
            last_value = value
            missing_run = 0
            filled[position] = value
            continue
        missing_run += 1
        if limit > 0 and np.isfinite(last_value) and missing_run <= limit:
            filled[position] = last_value
    result = np.full(count, np.nan, dtype=float)
    finite = np.isfinite(filled)
    result[finite] = np.log(filled[finite])
    return result


def _correlation_window_features(window: np.ndarray, min_obs: int) -> tuple[float, float]:
    """Mean pairwise correlation and leading eigenvalue for one 60-session window."""
    sessions, ticker_count = window.shape
    if ticker_count < 2:
        return float("nan"), float("nan")

    missing = np.isnan(window)
    if not missing.any():
        if sessions < min_obs:
            return float("nan"), float("nan")
        eligible = window.max(axis=0) > window.min(axis=0)
        if int(eligible.sum()) < 2:
            return float("nan"), float("nan")
        selected = window[:, eligible]
        means = selected.mean(axis=0)
        stds = selected.std(axis=0, ddof=1)
        standardized = (selected - means) / stds
        correlations = (standardized.T @ standardized) / float(sessions - 1)
        eligible_count = selected.shape[1]
        upper = np.triu_indices(eligible_count, 1)
        pair_values = correlations[upper]
        mean_correlation = float(np.mean(pair_values))
        matrix = np.eye(eligible_count, dtype=float)
        matrix[upper] = pair_values
        matrix[(upper[1], upper[0])] = pair_values
        leading_eigenvalue = float(np.linalg.eigvalsh(matrix)[-1])
        return mean_correlation, leading_eigenvalue

    finite = np.isfinite(window)
    counts = finite.sum(axis=0)
    sums = np.where(finite, window, 0.0).sum(axis=0)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    centered = np.where(finite, window - means, 0.0)
    sum_squares = np.sum(centered * centered, axis=0)
    col_max = np.max(np.where(finite, window, -np.inf), axis=0)
    col_min = np.min(np.where(finite, window, np.inf), axis=0)
    constant = (counts == 0) | (col_max == col_min)
    eligible = (counts >= min_obs) & (~constant) & (sum_squares > 0.0)
    if int(eligible.sum()) < 2:
        return float("nan"), float("nan")

    selected = window[:, eligible]
    selected_finite = finite[:, eligible]
    indicator = selected_finite.astype(np.float64)
    filled = np.where(selected_finite, selected, 0.0)
    squared = filled * filled

    overlap = indicator.T @ indicator
    sum_x = filled.T @ indicator
    sum_xx = squared.T @ indicator
    sum_xy = filled.T @ filled
    safe_overlap = np.where(overlap > 0.0, overlap, 1.0)
    variance_x = sum_xx - (sum_x * sum_x) / safe_overlap
    variance_y = variance_x.T
    covariance = sum_xy - (sum_x * sum_x.T) / safe_overlap
    tol_x = 64.0 * _EPS * np.maximum(sum_xx, 0.0)
    tol_y = tol_x.T
    defined = (
        (overlap >= float(min_obs))
        & (variance_x > tol_x)
        & (variance_y > tol_y)
        & (variance_x > 0.0)
        & (variance_y > 0.0)
    )
    denominator = np.sqrt(np.maximum(variance_x, 0.0) * np.maximum(variance_y, 0.0))
    valid_pair = defined & (denominator > 0.0)
    correlations = np.zeros_like(covariance)
    correlations[valid_pair] = covariance[valid_pair] / denominator[valid_pair]
    correlations = np.clip(correlations, -1.0, 1.0)

    eligible_count = selected.shape[1]
    upper = np.triu_indices(eligible_count, 1)
    pair_defined = valid_pair[upper]
    if not pair_defined.any():
        return float("nan"), float("nan")
    pair_values = correlations[upper][pair_defined]
    mean_correlation = float(np.mean(pair_values))
    matrix = np.eye(eligible_count, dtype=float)
    off_diagonal = np.where(pair_defined, correlations[upper], 0.0)
    matrix[upper] = off_diagonal
    matrix[(upper[1], upper[0])] = off_diagonal
    leading_eigenvalue = float(np.linalg.eigvalsh(matrix)[-1])
    return mean_correlation, leading_eigenvalue


class BaselineFeatureBuilder:
    """Causal baseline and CSD feature builder driven by a frozen config."""

    def __init__(self, config: BaselineFeatureConfig | None = None) -> None:
        if config is None:
            config = BaselineFeatureConfig()
        if not isinstance(config, BaselineFeatureConfig):
            raise TypeError("config must be a BaselineFeatureConfig or None")
        self._config = config

    @property
    def config(self) -> BaselineFeatureConfig:
        return self._config

    def build(
        self,
        index_returns: pd.Series,
        panel_returns: pd.DataFrame,
        vix_close: pd.Series,
        *,
        timestamps: object = None,
    ) -> BaselineFeatureResult:
        """Build the seven frozen baseline/CSD columns on the output calendar."""
        index_series = _as_float_series(index_returns, "index_returns")
        panel_frame = _as_float_panel(panel_returns)
        vix_series = _as_float_series(vix_close, "vix_close")

        index_calendar = _validate_calendar(
            index_series.index, "index_returns.index", require_datetime_index=True
        )
        _validate_calendar(panel_frame.index, "panel_returns.index", require_datetime_index=True)
        _validate_calendar(vix_series.index, "vix_close.index", require_datetime_index=True)

        vix_values_original = vix_series.to_numpy(dtype=float)
        finite_vix = np.isfinite(vix_values_original)
        if np.any(finite_vix & (vix_values_original <= 0.0)):
            raise ValueError("vix_close finite values must be strictly positive")

        if timestamps is None:
            calendar = index_calendar
        else:
            calendar = _validate_calendar(timestamps, "timestamps")

        index_aligned = index_series.reindex(calendar).to_numpy(dtype=float, copy=True)
        panel_aligned = panel_frame.reindex(index=calendar)
        panel_values = panel_aligned.to_numpy(dtype=float, copy=True)
        vix_aligned = vix_series.reindex(calendar).to_numpy(dtype=float, copy=True)

        row_count = len(calendar)
        matrix = np.empty((row_count, len(BASELINE_FEATURE_COLUMNS)), dtype=float)

        variance20 = _rolling_sample_var(index_aligned, _RV_SHORT_WINDOW)
        matrix[:, 0] = np.sqrt(float(_ANNUALIZATION) * variance20)
        variance60 = _rolling_sample_var(index_aligned, _RV_LONG_WINDOW)
        matrix[:, 1] = np.sqrt(float(_ANNUALIZATION) * variance60)
        matrix[:, 2] = _vix_log_with_forward_fill(vix_aligned, self._config.vix_ffill_limit)

        mean_correlation = np.full(row_count, np.nan, dtype=float)
        leading_eigenvalue = np.full(row_count, np.nan, dtype=float)
        if row_count >= _CORR_WINDOW and panel_values.shape[1] >= 2:
            for end in range(_CORR_WINDOW - 1, row_count):
                window = panel_values[end - _CORR_WINDOW + 1 : end + 1, :]
                mean_value, eig_value = _correlation_window_features(
                    window, self._config.corr_min_obs
                )
                mean_correlation[end] = mean_value
                leading_eigenvalue[end] = eig_value
        matrix[:, 3] = mean_correlation
        matrix[:, 4] = leading_eigenvalue
        matrix[:, 5] = _rolling_csd_ar1(index_aligned, _CSD_WINDOW)
        matrix[:, 6] = variance60

        feature_index = calendar.copy()
        features = pd.DataFrame(
            matrix,
            index=feature_index,
            columns=list(BASELINE_FEATURE_COLUMNS),
        )
        row_mask = pd.Series(
            np.isfinite(matrix).all(axis=1),
            index=calendar.copy(),
            name="row_mask",
            dtype=bool,
        )
        return BaselineFeatureResult(features=features, row_mask=row_mask)


def build_baseline_features(
    index_returns: pd.Series,
    panel_returns: pd.DataFrame,
    vix_close: pd.Series,
    *,
    config: BaselineFeatureConfig | None = None,
    timestamps: object = None,
) -> BaselineFeatureResult:
    """Convenience wrapper around :class:`BaselineFeatureBuilder`."""
    return BaselineFeatureBuilder(config).build(
        index_returns, panel_returns, vix_close, timestamps=timestamps
    )
