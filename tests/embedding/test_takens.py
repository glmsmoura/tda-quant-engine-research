"""Feature: Takens delay embeddings for univariate and multivariate series."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tda_engine.embedding.takens import (
    TakensEmbedding,
    multivariate_takens_embedding,
    takens_embedding,
)
from tda_engine.topology.backend import compute_persistence

# Unit circle sampled at 64 points has a Vietoris-Rips H1 bar with lifetime
# well above 0.5; the harmonic multivariate embedding is a rigid rotation of
# two copies of that circle, so its H1 lifetime must exceed the same 0.5 bound.
HARMONIC_H1_MIN_LIFETIME = 0.5


def test_univariate_ramp_embedding_is_exact_algebraic_oracle() -> None:
    """Given a linear ramp x[t] = t of length 10, dim 3 and delay 2.
    When the Takens embedding is computed.
    Then rows are [x[e-4], x[e-2], x[e]] for end indices 4..9 exactly and the
    input array is not mutated.
    """
    values = np.arange(10, dtype=float)
    original = values.copy()

    embedding = takens_embedding(values, dim=3, delay=2)

    assert isinstance(embedding, TakensEmbedding)
    assert embedding.points.dtype == float
    assert embedding.points.shape == (6, 3)
    expected = np.array(
        [
            [0.0, 2.0, 4.0],
            [1.0, 3.0, 5.0],
            [2.0, 4.0, 6.0],
            [3.0, 5.0, 7.0],
            [4.0, 6.0, 8.0],
            [5.0, 7.0, 9.0],
        ]
    )
    assert np.array_equal(embedding.points, expected)
    assert np.array_equal(embedding.end_indices, np.arange(4, 10))
    assert embedding.end_indices.dtype.kind == "i"
    assert embedding.end_timestamps is None
    assert np.array_equal(values, original)


def test_univariate_constant_series_embeds_exactly_without_exception() -> None:
    """Given a constant finite series of length 12, dim 2 and delay 3.
    When the Takens embedding is computed.
    Then every coordinate equals the constant exactly and end indices start at 3.
    """
    values = np.full(12, 7.5)
    original = values.copy()

    embedding = takens_embedding(values, dim=2, delay=3)

    assert embedding.points.shape == (9, 2)
    assert np.array_equal(embedding.points, np.full((9, 2), 7.5))
    assert np.array_equal(embedding.end_indices, np.arange(3, 12))
    assert np.array_equal(values, original)


def test_timestamps_align_exactly_with_end_indices() -> None:
    """Given a DatetimeIndex and an unsorted list of string timestamps.
    When each is supplied to the univariate embedding.
    Then end_timestamps[k] equals timestamps[end_indices[k]] positionally.
    """
    values = np.arange(9, dtype=float)
    dates = pd.bdate_range("2024-01-02", periods=9)
    labels = [f"label-{index}" for index in reversed(range(9))]

    by_date = takens_embedding(values, dim=2, delay=2, timestamps=dates)
    by_label = takens_embedding(values, dim=2, delay=2, timestamps=labels)

    assert by_date.end_timestamps is not None
    assert by_label.end_timestamps is not None
    for position, end_index in enumerate(by_date.end_indices):
        assert by_date.end_timestamps[position] == dates[end_index]
    for position, end_index in enumerate(by_label.end_indices):
        assert by_label.end_timestamps[position] == labels[end_index]


def test_end_timestamp_arrays_preserve_native_input_dtype() -> None:
    """Given DatetimeIndex, string labels, and integer timestamps.
    When each is supplied to the Takens embedding.
    Then end_timestamps keeps datetime64, unicode and integer dtype rather than
    forcing object dtype while preserving exact positional elements.
    """
    values = np.arange(10, dtype=float)
    dates = pd.bdate_range("2024-01-02", periods=10)
    labels = [f"t-{index}" for index in range(10)]
    numbers = list(range(100, 110))

    by_date = takens_embedding(values, dim=2, delay=2, timestamps=dates)
    by_label = takens_embedding(values, dim=2, delay=2, timestamps=labels)
    by_number = takens_embedding(values, dim=2, delay=2, timestamps=numbers)

    assert by_date.end_timestamps is not None
    assert by_label.end_timestamps is not None
    assert by_number.end_timestamps is not None
    assert by_date.end_timestamps.dtype.kind == "M"
    assert by_label.end_timestamps.dtype.kind == "U"
    assert by_number.end_timestamps.dtype.kind in ("i", "u")
    assert list(by_date.end_timestamps) == list(dates[2:])
    assert list(by_label.end_timestamps) == labels[2:]
    assert list(by_number.end_timestamps) == numbers[2:]


def test_takens_arrays_are_read_only() -> None:
    """Given a univariate and a multivariate embedding with timestamps.
    When writing to returned points, end_indices or end_timestamps is attempted.
    Then NumPy rejects the write because all result arrays are marked read-only.
    """
    values = np.arange(10, dtype=float)
    dates = pd.bdate_range("2024-01-02", periods=10)
    univariate = takens_embedding(values, dim=2, delay=2, timestamps=dates)
    multivariate = multivariate_takens_embedding(
        np.column_stack([values, values + 100.0]), dim=2, delay=2, timestamps=dates
    )

    for embedding in (univariate, multivariate):
        assert not embedding.points.flags.writeable
        assert not embedding.end_indices.flags.writeable
        assert embedding.end_timestamps is not None
        assert not embedding.end_timestamps.flags.writeable
        with pytest.raises(ValueError):
            embedding.points[0, 0] = 99.0
        with pytest.raises(ValueError):
            embedding.end_indices[0] = 99
        with pytest.raises(ValueError):
            embedding.end_timestamps[0] = dates[0]


def test_timestamps_validation_rejects_wrong_length_rank_and_nulls() -> None:
    """Given timestamps of wrong length, wrong rank, or containing None/NaN/NaT.
    When the embedding is requested.
    Then each malformed timestamp input raises ValueError.
    """
    values = np.arange(8, dtype=float)
    invalid = (
        ["t0", "t1", "t2"],
        np.arange(8, dtype=float).reshape(2, 4),
        [None] + [f"t{index}" for index in range(1, 8)],
        [np.nan] + list(range(1, 8)),
        [pd.NaT] + list(pd.bdate_range("2024-01-02", periods=7)),
    )
    for timestamps in invalid:
        with pytest.raises(ValueError, match="timestamps"):
            takens_embedding(values, dim=2, delay=1, timestamps=timestamps)


def test_multivariate_embedding_concatenates_variable_fastest() -> None:
    """Given an 8x2 matrix with distinct columns, dim 2 and delay 2.
    When the multivariate embedding is computed.
    Then each row is [x[i,0], x[i,1], x[i+2,0], x[i+2,1]] with aligned timestamps.
    """
    values = np.column_stack([np.arange(8, dtype=float), 100.0 + np.arange(8, dtype=float)])
    original = values.copy()
    timestamps = [f"d{index}" for index in range(8)]

    embedding = multivariate_takens_embedding(values, dim=2, delay=2, timestamps=timestamps)

    assert embedding.points.shape == (6, 4)
    expected = np.array([[float(i), 100.0 + i, float(i + 2), 100.0 + i + 2] for i in range(6)])
    assert np.array_equal(embedding.points, expected)
    assert np.array_equal(embedding.end_indices, np.arange(2, 8))
    assert embedding.end_timestamps is not None
    assert list(embedding.end_timestamps) == [f"d{index}" for index in range(2, 8)]
    assert np.array_equal(values, original)


def test_multivariate_harmonic_embedding_recovers_persistent_h1() -> None:
    """Given a 64-sample unit circle parametrisation as two columns (cos, sin).
    When a multivariate embedding with dim 2 and delay 3 is computed.
    Then concatenation order is exact and the cloud has one persistent H1 loop.
    """
    theta = 2.0 * np.pi * np.arange(64, dtype=float) / 64.0
    values = np.column_stack([np.cos(theta), np.sin(theta)])

    embedding = multivariate_takens_embedding(values, dim=2, delay=3)

    first = embedding.points[0]
    assert first[0] == pytest.approx(values[0, 0])
    assert first[1] == pytest.approx(values[0, 1])
    assert first[2] == pytest.approx(values[3, 0])
    assert first[3] == pytest.approx(values[3, 1])
    diagrams = compute_persistence(embedding.points, maxdim=1)
    h1 = diagrams[1].positive_bars()
    assert h1.n_features == 1
    assert float(np.max(h1.lifetimes())) > HARMONIC_H1_MIN_LIFETIME


def test_takens_rejects_invalid_arguments_and_short_series() -> None:
    """Given short series, NaN/inf values, bad ranks, and invalid dim/delay types.
    When univariate or multivariate embeddings are requested.
    Then ValueError is raised for every invalid input.
    """
    valid = np.arange(10, dtype=float)
    cases = [
        lambda: takens_embedding(valid, dim=0, delay=1),
        lambda: takens_embedding(valid, dim=-1, delay=1),
        lambda: takens_embedding(valid, dim=True, delay=1),
        lambda: takens_embedding(valid, dim=2.0, delay=1),
        lambda: takens_embedding(valid, dim=2, delay=0),
        lambda: takens_embedding(valid, dim=2, delay=-2),
        lambda: takens_embedding(valid, dim=2, delay=False),
        lambda: takens_embedding(valid, dim=2, delay=2.5),
        lambda: takens_embedding(valid.reshape(2, 5), dim=2, delay=1),
        lambda: takens_embedding(np.array([1.0, np.nan, 3.0, 4.0]), dim=1, delay=1),
        lambda: takens_embedding(np.array([1.0, np.inf, 3.0, 4.0]), dim=1, delay=1),
        lambda: takens_embedding(np.arange(5, dtype=float), dim=3, delay=2),
    ]
    for call in cases:
        with pytest.raises(ValueError):
            call()

    multivariate_cases = [
        lambda: multivariate_takens_embedding(valid, dim=2, delay=1),
        lambda: multivariate_takens_embedding(np.ones((6, 0)), dim=1, delay=1),
        lambda: multivariate_takens_embedding(
            np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0], [7.0, 8.0]]),
            dim=1,
            delay=1,
        ),
        lambda: multivariate_takens_embedding(np.ones((3, 2)), dim=2, delay=2),
    ]
    for call in multivariate_cases:
        with pytest.raises(ValueError):
            call()
