"""Deterministic moving-block bootstrap for pooled metric uncertainty."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

DEFAULT_BLOCK_LENGTH = 60
DEFAULT_N_REPLICATES = 5000
DEFAULT_BOOTSTRAP_SEED = 20261219


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate, percentile confidence interval and replicate counts."""

    point_estimate: float
    ci_low: float
    ci_high: float
    n_valid: int
    n_replicates: int


def _validate_int(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _validate_alpha(alpha: object) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError("alpha must lie strictly between 0 and 1")
    value = float(alpha)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    return value


def _validate_vector(values: object, name: str) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional numeric array") from exc
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if raw.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError(f"{name} must contain numeric values")
    array = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def iter_moving_block_indices(
    n: int,
    *,
    block_length: int = DEFAULT_BLOCK_LENGTH,
    n_replicates: int = DEFAULT_N_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Iterator[np.ndarray]:
    """Yield non-circular contiguous moving-block index vectors.

    Each replicate concatenates independently drawn contiguous blocks of
    ``block_length`` from ``0..n - block_length`` until length ``n``. Blocks
    never wrap around the end of the sample.
    """
    length = _validate_int(n, "n")
    block = _validate_int(block_length, "block_length")
    if block > length:
        raise ValueError("block_length must not exceed n")
    replicates = _validate_int(n_replicates, "n_replicates")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    rng = np.random.default_rng(int(seed))
    n_blocks = int(np.ceil(length / block))
    max_start = length - block

    def _generate() -> Iterator[np.ndarray]:
        for _ in range(replicates):
            starts = rng.integers(0, max_start + 1, size=n_blocks)
            blocks = [np.arange(int(start), int(start) + block) for start in starts]
            yield np.concatenate(blocks)[:length].astype(np.intp, copy=True)

    return _generate()


def _percentile_interval(values: np.ndarray, alpha: float) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(low), float(high)


def _validate_metric_inputs(
    y_true: object,
    *vectors: tuple[object, str],
) -> tuple[np.ndarray, list[np.ndarray]]:
    labels = _validate_vector(y_true, "y_true")
    arrays: list[np.ndarray] = []
    for values, name in vectors:
        array = _validate_vector(values, name)
        if array.size != labels.size:
            raise ValueError(f"y_true and {name} must have the same length")
        arrays.append(array)
    return labels, arrays


def bootstrap_metric_ci(
    y_true: object,
    scores: object,
    *,
    metric: Callable[[np.ndarray, np.ndarray], float],
    block_length: int = DEFAULT_BLOCK_LENGTH,
    n_replicates: int = DEFAULT_N_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Return a point estimate and percentile CI for one metric."""
    labels, (values,) = _validate_metric_inputs(y_true, (scores, "scores"))
    level = _validate_alpha(alpha)
    if labels.size == 0:
        raise ValueError("y_true and scores must not be empty")
    indices = iter_moving_block_indices(
        labels.size,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=seed,
    )
    point = float(metric(labels, values))
    replicates = np.array([float(metric(labels[idx], values[idx])) for idx in indices], dtype=float)
    valid = replicates[np.isfinite(replicates)]
    low, high = _percentile_interval(valid, level)
    return BootstrapResult(
        point_estimate=point,
        ci_low=low,
        ci_high=high,
        n_valid=int(valid.size),
        n_replicates=int(n_replicates),
    )


def bootstrap_metric_difference(
    y_true: object,
    scores_a: object,
    scores_b: object,
    *,
    metric: Callable[[np.ndarray, np.ndarray], float],
    block_length: int = DEFAULT_BLOCK_LENGTH,
    n_replicates: int = DEFAULT_N_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Return a paired moving-block CI for ``metric(a) - metric(b)``.

    Both score vectors are evaluated on the exact same resampled row indices
    as the labels, preserving label/score alignment and pairing.
    """
    labels, (values_a, values_b) = _validate_metric_inputs(
        y_true, (scores_a, "scores_a"), (scores_b, "scores_b")
    )
    level = _validate_alpha(alpha)
    if labels.size == 0:
        raise ValueError("y_true, scores_a and scores_b must not be empty")
    indices = iter_moving_block_indices(
        labels.size,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=seed,
    )
    point = float(metric(labels, values_a) - metric(labels, values_b))

    def _difference(idx: np.ndarray) -> float:
        return float(metric(labels[idx], values_a[idx]) - metric(labels[idx], values_b[idx]))

    replicates = np.array([_difference(idx) for idx in indices], dtype=float)
    valid = replicates[np.isfinite(replicates)]
    low, high = _percentile_interval(valid, level)
    return BootstrapResult(
        point_estimate=point,
        ci_low=low,
        ci_high=high,
        n_valid=int(valid.size),
        n_replicates=int(n_replicates),
    )
