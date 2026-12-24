"""Feature: Deterministic moving-block bootstrap for pooled metric uncertainty.

Covers non-circular contiguous block indices, seed reproducibility, percentile
confidence intervals, paired resampling of metric differences, exclusion and
counting of non-finite replicates, and parameter/alignment validation.
"""

from __future__ import annotations

# ruff: noqa: I001 - keep tda_engine import grouping stable across the red/implementation commits.

import math

import numpy as np
import pytest

from tda_engine.evaluation.bootstrap import (
    BootstrapResult,
    bootstrap_metric_ci,
    bootstrap_metric_difference,
    iter_moving_block_indices,
)
from tda_engine.evaluation.metrics import average_precision

# Bootstrap aggregation is deterministic given the index stream; compare to the
# independent NumPy computation at binary64 rounding only.
BOOTSTRAP_TOL = 1e-12
DEFAULT_SEED = 20261219


def _indices(n: int, block_length: int, n_replicates: int, seed: int) -> list[np.ndarray]:
    return list(
        iter_moving_block_indices(
            n,
            block_length=block_length,
            n_replicates=n_replicates,
            seed=seed,
        )
    )


def test_moving_block_indices_are_contiguous_bounded_and_seed_reproducible() -> None:
    """Given a short series and a fixed block length and seed.
    When iter_moving_block_indices yields replicate index vectors.
    Then every vector has length n, each concatenated block is contiguous without
    wrapping, indices stay in range, and repeating the seed yields identical rows.
    """
    n = 17
    block_length = 5
    n_replicates = 8
    first = _indices(n, block_length, n_replicates, DEFAULT_SEED)
    second = _indices(n, block_length, n_replicates, DEFAULT_SEED)

    assert len(first) == n_replicates
    assert len(second) == n_replicates
    for left, right in zip(first, second, strict=True):
        assert left.shape == (n,)
        assert np.issubdtype(left.dtype, np.integer)
        assert np.array_equal(left, right)
        assert int(left.min()) >= 0
        assert int(left.max()) < n
        for start in range(0, n, block_length):
            segment = left[start : start + block_length]
            assert segment.size >= 1
            if segment.size > 1:
                assert np.all(np.diff(segment) == 1)
            assert int(segment[0]) >= 0
            assert int(segment[-1]) < n

    different_seed = _indices(n, block_length, n_replicates, DEFAULT_SEED + 1)
    assert any(
        not np.array_equal(left, right) for left, right in zip(first, different_seed, strict=True)
    )


def test_bootstrap_metric_ci_matches_independent_percentile_oracle() -> None:
    """Given a deterministic imbalanced binary series and correlated scores.
    When bootstrap_metric_ci resamples with fixed block length, replicates, seed
    and alpha.
    Then the point estimate, percentile CI, n_valid and n_replicates match an
    independent calculation over the same index stream, and repeating the call is
    bit-for-bit reproducible.
    """
    rng = np.random.default_rng(20261224)
    length = 120
    y_true = (rng.random(length) < 0.3).astype(float)
    y_true[0] = 0.0
    y_true[1] = 1.0
    scores = 0.35 * y_true + rng.normal(scale=0.6, size=length)
    block_length = 12
    n_replicates = 40
    alpha = 0.1

    indices = _indices(length, block_length, n_replicates, DEFAULT_SEED)
    point_estimate = average_precision(y_true, scores)
    replicate_values = np.array(
        [average_precision(y_true[idx], scores[idx]) for idx in indices], dtype=float
    )
    valid = replicate_values[np.isfinite(replicate_values)]
    expected_low, expected_high = np.percentile(
        valid, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )

    result = bootstrap_metric_ci(
        y_true,
        scores,
        metric=average_precision,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=DEFAULT_SEED,
        alpha=alpha,
    )
    assert isinstance(result, BootstrapResult)
    assert result.point_estimate == pytest.approx(point_estimate, abs=BOOTSTRAP_TOL)
    assert result.ci_low == pytest.approx(float(expected_low), abs=BOOTSTRAP_TOL)
    assert result.ci_high == pytest.approx(float(expected_high), abs=BOOTSTRAP_TOL)
    assert result.n_valid == int(valid.size)
    assert result.n_replicates == n_replicates

    repeated = bootstrap_metric_ci(
        y_true,
        scores,
        metric=average_precision,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=DEFAULT_SEED,
        alpha=alpha,
    )
    assert repeated == result


def test_bootstrap_counts_and_excludes_non_finite_replicates() -> None:
    """Given an all-negative label series whose every resample is single-class.
    When bootstrap_metric_ci is evaluated.
    Then the point estimate and CI are NaN, n_valid is zero and n_replicates records
    the requested count instead of substituting zeros.
    """
    y_true = np.zeros(8, dtype=float)
    scores = np.linspace(0.0, 1.0, 8)
    result = bootstrap_metric_ci(
        y_true,
        scores,
        metric=average_precision,
        block_length=4,
        n_replicates=10,
        seed=DEFAULT_SEED,
        alpha=0.05,
    )
    assert math.isnan(result.point_estimate)
    assert math.isnan(result.ci_low)
    assert math.isnan(result.ci_high)
    assert result.n_valid == 0
    assert result.n_replicates == 10


def test_bootstrap_excludes_non_finite_replicates_while_retaining_valid_ci() -> None:
    """Given a sparse-event series where some block resamples contain only negatives
    and others contain both classes.
    When bootstrap_metric_ci is evaluated.
    Then the finite replicate subset is non-empty and non-exhaustive, its valid
    count is reported, and the CI uses only the finite subset rather than
    collapsing to NaN.
    """
    length = 60
    y_true = np.zeros(length, dtype=float)
    y_true[0] = 1.0
    y_true[1] = 1.0
    scores = np.linspace(1.0, 0.0, length)
    block_length = 5
    n_replicates = 30
    alpha = 0.05

    indices = _indices(length, block_length, n_replicates, DEFAULT_SEED)
    replicate_values = np.array(
        [average_precision(y_true[idx], scores[idx]) for idx in indices], dtype=float
    )
    valid = replicate_values[np.isfinite(replicate_values)]
    assert 0 < valid.size < n_replicates
    expected_low, expected_high = np.percentile(
        valid, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )

    result = bootstrap_metric_ci(
        y_true,
        scores,
        metric=average_precision,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=DEFAULT_SEED,
        alpha=alpha,
    )
    assert np.isfinite(result.point_estimate)
    assert result.n_valid == int(valid.size)
    assert result.n_replicates == n_replicates
    assert result.ci_low == pytest.approx(float(expected_low), abs=BOOTSTRAP_TOL)
    assert result.ci_high == pytest.approx(float(expected_high), abs=BOOTSTRAP_TOL)


def test_bootstrap_metric_difference_uses_paired_indices_and_is_alignment_safe() -> None:
    """Given a mixed-class series and two score vectors.
    When bootstrap_metric_difference is evaluated, swapped and row-permuted.
    Then point and percentile CI match the paired-index oracle, swapping scores
    negates the point estimate and mirrors the CI, row permutation preserves the
    point estimate, and repeated calls are identical.
    """
    rng = np.random.default_rng(20261225)
    length = 40
    y_true = np.tile(np.array([0.0, 1.0]), length // 2)
    scores_a = 0.5 * y_true + rng.normal(scale=0.5, size=length)
    scores_b = rng.normal(scale=0.5, size=length)
    block_length = 10
    n_replicates = 30
    alpha = 0.05

    indices = _indices(length, block_length, n_replicates, DEFAULT_SEED)
    point_estimate = average_precision(y_true, scores_a) - average_precision(y_true, scores_b)
    replicate_values = np.array(
        [
            average_precision(y_true[idx], scores_a[idx])
            - average_precision(y_true[idx], scores_b[idx])
            for idx in indices
        ],
        dtype=float,
    )
    valid = replicate_values[np.isfinite(replicate_values)]
    expected_low, expected_high = np.percentile(
        valid, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )

    result = bootstrap_metric_difference(
        y_true,
        scores_a,
        scores_b,
        metric=average_precision,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=DEFAULT_SEED,
        alpha=alpha,
    )
    assert result.point_estimate == pytest.approx(point_estimate, abs=BOOTSTRAP_TOL)
    assert result.ci_low == pytest.approx(float(expected_low), abs=BOOTSTRAP_TOL)
    assert result.ci_high == pytest.approx(float(expected_high), abs=BOOTSTRAP_TOL)
    assert result.n_valid == int(valid.size)
    assert result.n_replicates == n_replicates

    swapped = bootstrap_metric_difference(
        y_true,
        scores_b,
        scores_a,
        metric=average_precision,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=DEFAULT_SEED,
        alpha=alpha,
    )
    assert swapped.point_estimate == pytest.approx(-result.point_estimate, abs=BOOTSTRAP_TOL)
    assert swapped.ci_low == pytest.approx(-result.ci_high, abs=BOOTSTRAP_TOL)
    assert swapped.ci_high == pytest.approx(-result.ci_low, abs=BOOTSTRAP_TOL)

    permutation = rng.permutation(length)
    permuted = bootstrap_metric_difference(
        y_true[permutation],
        scores_a[permutation],
        scores_b[permutation],
        metric=average_precision,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=DEFAULT_SEED,
        alpha=alpha,
    )
    assert permuted.point_estimate == pytest.approx(result.point_estimate, abs=BOOTSTRAP_TOL)

    repeated = bootstrap_metric_difference(
        y_true,
        scores_a,
        scores_b,
        metric=average_precision,
        block_length=block_length,
        n_replicates=n_replicates,
        seed=DEFAULT_SEED,
        alpha=alpha,
    )
    assert repeated == result


def test_bootstrap_parameter_and_length_validation_raise_value_error() -> None:
    """Given invalid sample sizes, block lengths, replicate counts, alpha values and
    mismatched vector lengths.
    When block-index, CI and difference bootstrap helpers are called.
    Then each invalid request raises ValueError instead of silently clamping.
    """
    y_true = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    scores = np.linspace(0.1, 0.9, 8)

    with pytest.raises(ValueError):
        list(iter_moving_block_indices(0, block_length=1, n_replicates=2, seed=0))
    with pytest.raises(ValueError):
        list(iter_moving_block_indices(8, block_length=0, n_replicates=2, seed=0))
    with pytest.raises(ValueError):
        list(iter_moving_block_indices(8, block_length=9, n_replicates=2, seed=0))
    with pytest.raises(ValueError):
        list(iter_moving_block_indices(8, block_length=2, n_replicates=0, seed=0))

    with pytest.raises(ValueError):
        bootstrap_metric_ci(
            y_true,
            scores[:-1],
            metric=average_precision,
            block_length=2,
            n_replicates=5,
            seed=0,
            alpha=0.05,
        )
    with pytest.raises(ValueError):
        bootstrap_metric_ci(
            y_true,
            scores,
            metric=average_precision,
            block_length=9,
            n_replicates=5,
            seed=0,
            alpha=0.05,
        )
    with pytest.raises(ValueError):
        bootstrap_metric_ci(
            y_true,
            scores,
            metric=average_precision,
            block_length=2,
            n_replicates=0,
            seed=0,
            alpha=0.05,
        )
    for alpha in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            bootstrap_metric_ci(
                y_true,
                scores,
                metric=average_precision,
                block_length=2,
                n_replicates=5,
                seed=0,
                alpha=alpha,
            )

    with pytest.raises(ValueError):
        bootstrap_metric_difference(
            y_true,
            scores,
            scores[:-1],
            metric=average_precision,
            block_length=2,
            n_replicates=5,
            seed=0,
            alpha=0.05,
        )
    with pytest.raises(ValueError):
        bootstrap_metric_difference(
            y_true,
            scores,
            scores,
            metric=average_precision,
            block_length=9,
            n_replicates=5,
            seed=0,
            alpha=0.05,
        )
    with pytest.raises(ValueError):
        bootstrap_metric_difference(
            y_true,
            scores,
            scores,
            metric=average_precision,
            block_length=2,
            n_replicates=5,
            seed=0,
            alpha=1.0,
        )
