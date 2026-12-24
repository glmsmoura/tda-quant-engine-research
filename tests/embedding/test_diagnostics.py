"""Feature: AMI/FNN embedding diagnostics and training-only parameter selection."""

from __future__ import annotations

import math
import warnings
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from tda_engine.embedding.diagnostics import (
    EmbeddingDiagnostics,
    ami_curve,
    choose_delay,
    choose_dimension,
    false_nearest_neighbor_curve,
    fit_embedding_parameters,
    select_embedding_parameters,
)
from tda_engine.embedding.takens import takens_embedding
from tda_engine.synthetic.dynamics import (
    lorenz_attractor,
    periodic_series,
    rossler_attractor,
    white_noise,
)
from tda_engine.topology.backend import compute_persistence, pairwise_diameter
from tda_engine.topology.distances import bottleneck_distance

# Float64 log/sum rounding for a five-pair manual histogram oracle.
AMI_ORACLE_TOL = 1e-12

# Standard false-nearest-neighbor threshold and Theiler window used in tests.
FNN_THRESHOLD = 0.05
FNN_THEILER = 10
# FNN fractions are exact integer counts divided by M. This tolerance guards
# only floating mean/division rounding and is far below the smallest possible
# fraction difference for the small oracle fixtures (>= 1/30).
FNN_ORACLE_FRACTION_TOL = 1e-12

# Periodic sine: period 36, quarter-period target 9. The AMI minimum on a
# sampled periodic signal is smooth around T/4; +/-2 samples (about 5% of
# period) covers discretization/finite-bin estimation without hiding a wrong lag.
PERIODIC_N = 400
PERIODIC_PERIOD = 36.0
PERIODIC_MAX_DELAY = 20
PERIODIC_AMI_BINS = 12
PERIODIC_AMI_DELAY_TOLERANCE = 2
PERIODIC_FNN_DIM_RANGE = (1, 4)
PERIODIC_H1_MIN_LIFETIME = 0.5

# White noise with a fixed seed. Independent Gaussian samples have no finite
# delay that collapses the false-neighbor fraction at rtol=10 for N=1000 and
# candidate dims 1..3 (the deterministic fixture fractions are all > 0.19).
# The H1 bound is calibrated against the deterministic fixture (observed max
# lifetime 0.4303) with margin, far below the periodic H1 lifetime.
WHITE_NOISE_N = 1000
WHITE_NOISE_SEED = 12345
WHITE_NOISE_DELAY = 3
WHITE_NOISE_DIM_RANGE = (1, 3)
WHITE_NOISE_MAX_H1_LIFETIME = 0.6

# Lorenz RK4 fixture: dt=0.01, subsample every 4 steps (effective dt=0.04).
# With selected delay 5 the FNN curve is ~[0.88, 0.071, 0.0, 0.0, 0.0], so
# the first dimension at/below 0.05 is d=3 while d=2 stays above threshold.
LORENZ_N = 1400
LORENZ_DT = 0.01
LORENZ_BURN_IN = 1000
LORENZ_SUBSAMPLE = 4
LORENZ_MAX_DELAY = 20
LORENZ_FNN_DIM_RANGE = (1, 5)
LORENZ_DIM = 3
# Bottleneck distance is scale-dependent while Takens' map is a diffeomorphism,
# not an isometry; both clouds are unit-diameter normalized before persistence.
# On the deterministic fixture the normalized H1 bottleneck distance is ~0.039.
LORENZ_BOTTLENECK_TOLERANCE = 0.1

# Rossler RK4 fixture: dt=0.02, subsample every 5 steps (effective dt=0.1).
ROSSLER_N = 2000
ROSSLER_DT = 0.02
ROSSLER_BURN_IN = 1000
ROSSLER_SUBSAMPLE = 5
ROSSLER_MAX_DELAY = 20
ROSSLER_DIM_RANGE = (2, 5)
# Deterministic selected parameters for the calibrated Rossler fixture:
# AMI selects lag 11 and FNN crosses 0.05 first at dimension 2.
ROSSLER_DIM = 2
ROSSLER_TAU = 11
# A persistent chaotic loop in the delay embedding must exceed this lifetime.
ROSSLER_H1_MIN_LIFETIME = 0.4


def test_ami_curve_matches_manual_histogram_oracle() -> None:
    """Given the alternating series [0, 1, 0, 1, 0, 1] with two bins.
    When the AMI curve is computed up to lag 2.
    Then lag 1 equals the manual nats mutual-information sum and lag 2 equals
    ln(2) for identical half-half pairs, with the last bin inclusive.
    """
    values = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])

    curve = ami_curve(values, max_delay=2, n_bins=2)

    expected_lag1 = 0.6 * math.log(5.0 / 3.0) + 0.4 * math.log(2.5)
    assert curve.shape == (2,)
    assert curve[0] == pytest.approx(expected_lag1, rel=0.0, abs=AMI_ORACLE_TOL)
    assert curve[1] == pytest.approx(math.log(2.0), rel=0.0, abs=AMI_ORACLE_TOL)
    assert np.all(curve >= 0.0)


def test_ami_curve_constant_series_returns_zero_without_warning() -> None:
    """Given a constant series and max_delay 5.
    When the AMI curve is computed.
    Then all lags are exactly 0.0 and no warning is emitted.
    """
    values = np.full(30, 2.5)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        curve = ami_curve(values, max_delay=5, n_bins=8)

    assert curve.shape == (5,)
    assert np.array_equal(curve, np.zeros(5))


def test_ami_curve_validation_rejects_invalid_inputs() -> None:
    """Given wrong rank, NaN/inf, invalid max_delay or n_bins, and too-short series.
    When the AMI curve is requested.
    Then ValueError is raised for each invalid input.
    """
    valid = np.arange(10, dtype=float)
    cases = [
        lambda: ami_curve(valid.reshape(2, 5), 2),
        lambda: ami_curve(np.array([1.0, np.nan, 3.0]), 1),
        lambda: ami_curve(np.array([1.0, np.inf, 3.0]), 1),
        lambda: ami_curve(valid, 0),
        lambda: ami_curve(valid, 10),
        lambda: ami_curve(valid, True),
        lambda: ami_curve(valid, 2.0),
        lambda: ami_curve(valid, 2, n_bins=1),
        lambda: ami_curve(valid, 2, n_bins=2.0),
        lambda: ami_curve(valid, 2, n_bins=True),
    ]
    for call in cases:
        with pytest.raises(ValueError):
            call()


def test_choose_delay_local_minimum_platform_and_fallbacks() -> None:
    """Given AMI curves with local minima, platforms, ties, and boundary minima.
    When choose_delay is applied.
    Then the first strict-left/non-strict-right local minimum wins, or the earliest
    global minimum with fallback=True when no interior local minimum exists.
    """
    assert choose_delay(np.array([1.0, 0.5, 1.0, 0.2])) == (2, False)
    assert choose_delay(np.array([1.0, 0.3, 0.3, 1.0])) == (2, False)
    assert choose_delay(np.array([0.0, 1.0, 0.5, 1.0])) == (3, False)
    assert choose_delay(np.array([5.0, 4.0, 3.0, 2.0, 1.0])) == (5, True)
    assert choose_delay(np.array([1.0, 2.0, 3.0, 4.0])) == (1, True)
    assert choose_delay(np.array([0.0, 0.0, 1.0])) == (1, True)
    assert choose_delay(np.array([1.0, 1.0])) == (1, True)
    assert choose_delay(np.array([0.0, 0.0, 0.0, 0.0])) == (1, True)
    assert choose_delay(np.array([0.5])) == (1, True)


def test_choose_delay_validation_rejects_invalid_curves() -> None:
    """Given empty, rank-2, non-finite, or boolean AMI arrays.
    When choose_delay is called.
    Then ValueError is raised.
    """
    for bad in (
        np.array([]),
        np.array([[1.0, 2.0]]),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([True, False]),
    ):
        with pytest.raises(ValueError):
            choose_delay(bad)


def _bruteforce_fnn_oracle(
    values: np.ndarray,
    delay: int,
    dim_range: tuple[int, int],
    *,
    theiler_window: int,
    rtol: float,
    atol: float,
) -> tuple[tuple[int, float], ...]:
    """Compute FNN fractions by explicit brute-force Euclidean distances.

    Intentionally brute-force and limited to small oracle fixtures; do not use
    on production-sized series.
    """
    series = np.asarray(values, dtype=float)
    low, high = dim_range
    result: list[tuple[int, float]] = []
    for dimension in range(low, high + 1):
        count = len(series) - dimension * delay
        base = np.empty((count, dimension), dtype=float)
        for coordinate in range(dimension):
            offset = coordinate * delay
            base[:, coordinate] = series[offset : offset + count]
        extra = series[dimension * delay : dimension * delay + count]
        is_false = np.zeros(count, dtype=bool)
        for row in range(count):
            best_distance = np.inf
            best_neighbor = -1
            for candidate in range(count):
                if abs(row - candidate) <= theiler_window:
                    continue
                difference = base[row] - base[candidate]
                distance = float(np.sqrt(np.sum(difference * difference)))
                if distance < best_distance or (
                    distance == best_distance and (best_neighbor < 0 or candidate < best_neighbor)
                ):
                    best_distance = distance
                    best_neighbor = candidate
            assert best_neighbor >= 0
            extra_difference = abs(float(extra[row]) - float(extra[best_neighbor]))
            if best_distance <= atol:
                is_false[row] = extra_difference > atol
            else:
                is_false[row] = extra_difference / best_distance > rtol
        result.append((dimension, float(np.mean(is_false))))
    return tuple(result)


def test_fnn_curve_deterministic_tie_break_and_theiler_window() -> None:
    """Given crafted small series with distance ties and with a nearby excluded point.
    When false_nearest_neighbor_curve is computed.
    Then the smallest-index tie wins and the Theiler exclusion changes the fraction
    exactly as hand-computed.
    """
    tie_values = np.array([0.0, -1.0, 1.0, 10.0, 5.0])
    tie_curve = false_nearest_neighbor_curve(
        tie_values,
        delay=1,
        dim_range=(1, 1),
        theiler_window=0,
        rtol=10.0,
        atol=1e-12,
    )
    assert tie_curve == ((1, 0.25),)

    theiler_values = np.array([0.0, 0.0, 10.0, 0.0, 0.0])
    without_theiler = false_nearest_neighbor_curve(
        theiler_values,
        delay=1,
        dim_range=(1, 1),
        theiler_window=0,
        rtol=10.0,
        atol=1e-12,
    )
    with_theiler = false_nearest_neighbor_curve(
        theiler_values,
        delay=1,
        dim_range=(1, 1),
        theiler_window=1,
        rtol=10.0,
        atol=1e-12,
    )
    assert without_theiler == ((1, 0.5),)
    assert with_theiler == ((1, 0.25),)


def test_fnn_curve_matches_bruteforce_oracle_on_small_cases() -> None:
    """Given small deterministic series with duplicates, exact ties and seeded quantized noise.
    When false_nearest_neighbor_curve is compared with an explicit brute-force NumPy oracle.
    Then candidate dimensions and fractions match within the rational-count tolerance.
    """
    rng = np.random.default_rng(20261224)
    quantized_noise = rng.integers(-2, 3, size=28).astype(float)
    repeated_with_spikes = np.array(
        [
            0.0,
            1.0,
            5.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            9.0,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            7.0,
            0.0,
            1.0,
            0.0,
            1.0,
        ]
    )
    cases = (
        (quantized_noise, 1, (1, 3), 0, 10.0, 1e-12),
        (quantized_noise, 2, (1, 3), 2, 10.0, 1e-12),
        (repeated_with_spikes, 1, (1, 3), 0, 10.0, 1e-12),
        (repeated_with_spikes, 1, (1, 3), 2, 2.0, 1e-12),
        (np.array([0.0, -1.0, 1.0, 10.0, 5.0, 1.0, -1.0, 0.0, 5.0]), 1, (1, 2), 0, 10.0, 1e-12),
    )
    for values, delay, dim_range, theiler, rtol, atol in cases:
        expected = _bruteforce_fnn_oracle(
            values,
            delay,
            dim_range,
            theiler_window=theiler,
            rtol=rtol,
            atol=atol,
        )
        actual = false_nearest_neighbor_curve(
            values,
            delay,
            dim_range,
            theiler_window=theiler,
            rtol=rtol,
            atol=atol,
        )
        assert [dimension for dimension, _ in actual] == [dimension for dimension, _ in expected]
        for (actual_dim, actual_fraction), (expected_dim, expected_fraction) in zip(
            actual, expected, strict=True
        ):
            assert actual_dim == expected_dim
            assert actual_fraction == pytest.approx(
                expected_fraction,
                rel=0.0,
                abs=FNN_ORACLE_FRACTION_TOL,
            )


def test_fnn_duplicate_cloud_tie_break_is_deterministic_and_correct() -> None:
    """Given a duplicate-heavy cloud where only the final observation is non-zero.
    When FNN is computed with Theiler window 0.
    Then the ball fallback completes with deterministic fractions 1/13 and 1/12
    for dimensions 1 and 2, confirming smallest-index tie-breaking does not break.
    """
    values = np.concatenate([np.zeros(13, dtype=float), np.array([5.0])])

    actual = false_nearest_neighbor_curve(
        values,
        delay=1,
        dim_range=(1, 2),
        theiler_window=0,
        rtol=10.0,
        atol=1e-12,
    )

    assert [dimension for dimension, _ in actual] == [1, 2]
    assert actual[0][1] == pytest.approx(1.0 / 13.0, rel=0.0, abs=FNN_ORACLE_FRACTION_TOL)
    assert actual[1][1] == pytest.approx(1.0 / 12.0, rel=0.0, abs=FNN_ORACLE_FRACTION_TOL)


def test_fnn_curve_shape_finite_fraction_and_determinism() -> None:
    """Given a deterministic periodic series and an inclusive dimension range.
    When the FNN curve is computed twice.
    Then dimensions are ascending and inclusive, fractions are in [0, 1], and both
    calls are identical.
    """
    values = periodic_series(n=200, period=20.0)
    first = false_nearest_neighbor_curve(
        values,
        delay=5,
        dim_range=(1, 3),
        theiler_window=5,
        rtol=10.0,
        atol=1e-12,
    )
    second = false_nearest_neighbor_curve(
        values,
        delay=5,
        dim_range=(1, 3),
        theiler_window=5,
        rtol=10.0,
        atol=1e-12,
    )
    assert [dim for dim, _ in first] == [1, 2, 3]
    assert all(0.0 <= fraction <= 1.0 for _, fraction in first)
    assert all(np.isfinite(fraction) for _, fraction in first)
    assert first == second


def test_fnn_curve_validation_rejects_invalid_and_short_inputs() -> None:
    """Given invalid series, delay, dim_range, Theiler, tolerance, or too-short length.
    When the FNN curve is requested.
    Then ValueError is raised for each malformed input.
    """
    valid = np.arange(40, dtype=float)
    cases = [
        lambda: false_nearest_neighbor_curve(valid.reshape(4, 10), 1),
        lambda: false_nearest_neighbor_curve(np.append(valid, np.nan), 1),
        lambda: false_nearest_neighbor_curve(valid, 0, (1, 2)),
        lambda: false_nearest_neighbor_curve(valid, True, (1, 2)),
        lambda: false_nearest_neighbor_curve(valid, 1, (0, 2)),
        lambda: false_nearest_neighbor_curve(valid, 1, (3, 2)),
        lambda: false_nearest_neighbor_curve(valid, 1, (1,)),
        lambda: false_nearest_neighbor_curve(valid, 1, (1.0, 2)),
        lambda: false_nearest_neighbor_curve(valid, 1, (1, 2), theiler_window=-1),
        lambda: false_nearest_neighbor_curve(valid, 1, (1, 2), theiler_window=True),
        lambda: false_nearest_neighbor_curve(valid, 1, (1, 2), rtol=0.0),
        lambda: false_nearest_neighbor_curve(valid, 1, (1, 2), rtol=np.inf),
        lambda: false_nearest_neighbor_curve(valid, 1, (1, 2), atol=-1.0),
        lambda: false_nearest_neighbor_curve(
            np.arange(6, dtype=float), 1, (1, 1), theiler_window=2
        ),
    ]
    for call in cases:
        with pytest.raises(ValueError):
            call()


def test_fnn_prevalidates_highest_dimension_before_neighbor_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given a series long enough for dimension 1 but too short for dimension 4.
    When FNN is requested for range (1, 4).
    Then ValueError is raised for dimension 4 before any nearest-neighbor search runs.
    """
    from tda_engine.embedding import diagnostics as diagnostics_module

    calls = 0

    def forbidden_neighbors(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        raise AssertionError("nearest-neighbor search must not run")

    monkeypatch.setattr(diagnostics_module, "_nearest_neighbors", forbidden_neighbors)
    values = np.arange(10, dtype=float)

    with pytest.raises(ValueError, match="dimension 4"):
        false_nearest_neighbor_curve(
            values,
            delay=1,
            dim_range=(1, 4),
            theiler_window=3,
        )
    assert calls == 0


def test_choose_dimension_threshold_and_fallback_ties() -> None:
    """Given FNN curves with and without a dimension below threshold.
    When choose_dimension is applied.
    Then the smallest passing dimension wins without fallback, otherwise the smallest
    fraction with smaller-dimension tie-break and fallback=True.
    """
    curve = ((1, 0.4), (2, 0.01), (3, 0.0), (4, 0.2))
    assert choose_dimension(curve, threshold=0.05) == (2, False)
    assert choose_dimension(((4, 0.01), (2, 0.02)), threshold=0.05) == (2, False)
    no_pass = ((1, 0.4), (2, 0.2), (3, 0.2))
    assert choose_dimension(no_pass, threshold=0.05) == (2, True)

    with pytest.raises(ValueError):
        choose_dimension(())
    with pytest.raises(ValueError):
        choose_dimension(((1, 0.5), (2,)))
    with pytest.raises(ValueError):
        choose_dimension(((0, 0.5),))
    with pytest.raises(ValueError):
        choose_dimension(((1, 1.5),))
    with pytest.raises(ValueError):
        choose_dimension(((1, 0.5),), threshold=-0.1)
    with pytest.raises(ValueError):
        choose_dimension(((1, 0.5),), threshold=np.nan)


def test_periodic_series_oracle() -> None:
    """Given a deterministic sine with period 36 and 400 samples.
    When AMI, delay selection, FNN and dimension selection are applied.
    Then the delay is within two samples of T/4, FNN selects d=2, and the Takens
    embedding carries one persistent H1 loop.
    """
    values = periodic_series(n=PERIODIC_N, period=PERIODIC_PERIOD)

    ami = ami_curve(values, max_delay=PERIODIC_MAX_DELAY, n_bins=PERIODIC_AMI_BINS)
    delay, delay_fallback = choose_delay(ami)
    assert abs(delay - int(PERIODIC_PERIOD // 4)) <= PERIODIC_AMI_DELAY_TOLERANCE
    assert delay_fallback is False

    fnn = false_nearest_neighbor_curve(
        values,
        delay=delay,
        dim_range=PERIODIC_FNN_DIM_RANGE,
        theiler_window=FNN_THEILER,
        rtol=10.0,
        atol=1e-12,
    )
    dimension, dimension_fallback = choose_dimension(fnn, threshold=FNN_THRESHOLD)
    assert dimension == 2
    assert dimension_fallback is False
    fractions = dict(fnn)
    assert fractions[1] > FNN_THRESHOLD
    assert fractions[2] <= FNN_THRESHOLD

    embedding = takens_embedding(values, dimension, delay)
    h1 = compute_persistence(embedding.points, maxdim=1)[1].positive_bars()
    assert h1.n_features >= 1
    assert float(np.max(h1.lifetimes())) > PERIODIC_H1_MIN_LIFETIME


def test_white_noise_fnn_does_not_saturate_and_has_no_persistent_h1() -> None:
    """Given seeded Gaussian white noise.
    When the FNN curve and an H1 persistence diagram are computed.
    Then every candidate fraction stays above threshold and no H1 bar is persistent.
    """
    values = white_noise(n=WHITE_NOISE_N, seed=WHITE_NOISE_SEED)
    fnn = false_nearest_neighbor_curve(
        values,
        delay=WHITE_NOISE_DELAY,
        dim_range=WHITE_NOISE_DIM_RANGE,
        theiler_window=FNN_THEILER,
        rtol=10.0,
        atol=1e-12,
    )
    assert all(fraction > FNN_THRESHOLD for _, fraction in fnn)
    assert choose_dimension(fnn, threshold=FNN_THRESHOLD) == (3, True)

    embedding = takens_embedding(values, dim=3, delay=WHITE_NOISE_DELAY)
    h1 = compute_persistence(embedding.points, maxdim=1)[1].positive_bars()
    max_lifetime = 0.0 if h1.is_empty else float(np.max(h1.lifetimes()))
    assert max_lifetime < WHITE_NOISE_MAX_H1_LIFETIME


def test_lorenz_diagnostics_select_dimension_three_and_match_direct_h1() -> None:
    """Given a deterministic subsampled Lorenz trajectory and its x coordinate.
    When embedding parameters are selected and H1 diagrams are compared.
    Then FNN selects dimension 3, the delay is finite positive, and the embedded
    H1 diagram is within the calibrated bottleneck tolerance of the direct 3D cloud.
    """
    trajectory = lorenz_attractor(n=LORENZ_N, dt=LORENZ_DT, burn_in=LORENZ_BURN_IN)
    subsampled = trajectory[::LORENZ_SUBSAMPLE]
    scalar = subsampled[:, 0]

    dimension, delay, diagnostics = select_embedding_parameters(
        scalar,
        dim_range=LORENZ_FNN_DIM_RANGE,
        max_delay=LORENZ_MAX_DELAY,
        theiler_window=FNN_THEILER,
        fnn_rtol=10.0,
        fnn_threshold=FNN_THRESHOLD,
    )
    assert dimension == LORENZ_DIM
    assert delay >= 1
    assert np.isfinite(delay)
    assert all(np.isfinite(value) for value in diagnostics.ami_curve)
    assert all(np.isfinite(fraction) for _, fraction in diagnostics.fnn_curve)

    embedding = takens_embedding(scalar, dimension, delay)
    direct_points = subsampled[embedding.end_indices]
    unit_diameter_takens = embedding.points / pairwise_diameter(embedding.points)
    unit_diameter_direct = direct_points / pairwise_diameter(direct_points)
    takens_h1 = compute_persistence(unit_diameter_takens, maxdim=1)[1]
    direct_h1 = compute_persistence(unit_diameter_direct, maxdim=1)[1]
    distance = bottleneck_distance(takens_h1, direct_h1)
    assert distance < LORENZ_BOTTLENECK_TOLERANCE


def test_rossler_diagnostics_are_finite_and_embedding_has_persistent_h1() -> None:
    """Given a deterministic subsampled Rossler trajectory x coordinate.
    When embedding parameters are selected and the embedded cloud is analyzed.
    Then diagnostics are finite and the H1 diagram contains a persistent loop.
    """
    trajectory = rossler_attractor(n=ROSSLER_N, dt=ROSSLER_DT, burn_in=ROSSLER_BURN_IN)
    scalar = trajectory[::ROSSLER_SUBSAMPLE, 0]

    dimension, delay, diagnostics = select_embedding_parameters(
        scalar,
        dim_range=ROSSLER_DIM_RANGE,
        max_delay=ROSSLER_MAX_DELAY,
        theiler_window=FNN_THEILER,
        fnn_rtol=10.0,
        fnn_threshold=FNN_THRESHOLD,
    )
    assert dimension == ROSSLER_DIM
    assert delay == ROSSLER_TAU
    assert ROSSLER_DIM_RANGE[0] <= dimension <= ROSSLER_DIM_RANGE[1]
    assert 1 <= delay <= ROSSLER_MAX_DELAY
    assert all(np.isfinite(value) for value in diagnostics.ami_curve)
    assert all(np.isfinite(fraction) for _, fraction in diagnostics.fnn_curve)

    embedding = takens_embedding(scalar, dimension, delay)
    h1 = compute_persistence(embedding.points, maxdim=1)[1].positive_bars()
    max_lifetime = 0.0 if h1.is_empty else float(np.max(h1.lifetimes()))
    assert max_lifetime > ROSSLER_H1_MIN_LIFETIME


def test_select_embedding_parameters_composes_diagnostics_immutably() -> None:
    """Given a deterministic periodic series and explicit diagnostic settings.
    When select_embedding_parameters is called twice.
    Then outputs are identical immutable records matching the standalone curves,
    and the input series is not mutated.
    """
    values = periodic_series(n=300, period=24.0)
    original = values.copy()

    first = select_embedding_parameters(
        values,
        dim_range=(1, 4),
        max_delay=12,
        n_bins=8,
        theiler_window=5,
        fnn_rtol=10.0,
        fnn_threshold=FNN_THRESHOLD,
    )
    second = select_embedding_parameters(
        values,
        dim_range=(1, 4),
        max_delay=12,
        n_bins=8,
        theiler_window=5,
        fnn_rtol=10.0,
        fnn_threshold=FNN_THRESHOLD,
    )
    assert first == second
    dimension, delay, diagnostics = first
    assert isinstance(diagnostics, EmbeddingDiagnostics)
    assert np.array_equal(values, original)

    expected_ami = ami_curve(values, max_delay=12, n_bins=8)
    expected_delay, expected_delay_fallback = choose_delay(expected_ami)
    expected_fnn = false_nearest_neighbor_curve(
        values,
        delay=expected_delay,
        dim_range=(1, 4),
        theiler_window=5,
        rtol=10.0,
        atol=1e-12,
    )
    expected_dimension, expected_dimension_fallback = choose_dimension(
        expected_fnn, threshold=FNN_THRESHOLD
    )
    assert delay == expected_delay
    assert dimension == expected_dimension
    assert diagnostics.selected_delay == delay
    assert diagnostics.selected_dimension == dimension
    assert diagnostics.delay_fallback is expected_delay_fallback
    assert diagnostics.dimension_fallback is expected_dimension_fallback
    assert np.array_equal(np.asarray(diagnostics.ami_curve), expected_ami)
    assert diagnostics.fnn_curve == expected_fnn
    assert diagnostics.n_bins == 8
    assert diagnostics.theiler_window == 5
    assert diagnostics.fnn_rtol == 10.0
    assert diagnostics.fnn_threshold == FNN_THRESHOLD
    assert diagnostics.dim_range == (1, 4)
    assert diagnostics.max_delay == 12
    with pytest.raises(FrozenInstanceError):
        diagnostics.selected_delay = 99  # type: ignore[misc]


def test_select_embedding_parameters_validation() -> None:
    """Given invalid inputs to the parameter selector.
    When the selector is called.
    Then ValueError is raised for each invalid series or option.
    """
    values = periodic_series(n=80, period=16.0)
    cases = [
        lambda: select_embedding_parameters(values.reshape(8, 10), max_delay=5),
        lambda: select_embedding_parameters(np.append(values, np.nan), max_delay=5),
        lambda: select_embedding_parameters(values, max_delay=0),
        lambda: select_embedding_parameters(values, max_delay=80),
        lambda: select_embedding_parameters(values, dim_range=(0, 3), max_delay=5),
        lambda: select_embedding_parameters(values, dim_range=(3, 2), max_delay=5),
        lambda: select_embedding_parameters(values, max_delay=5, n_bins=1),
        lambda: select_embedding_parameters(values, max_delay=5, theiler_window=-1),
        lambda: select_embedding_parameters(values, max_delay=5, fnn_rtol=0.0),
        lambda: select_embedding_parameters(values, max_delay=5, fnn_threshold=-0.1),
        lambda: select_embedding_parameters(
            np.arange(20, dtype=float),
            dim_range=(3, 5),
            max_delay=5,
            theiler_window=10,
        ),
    ]
    for call in cases:
        with pytest.raises(ValueError):
            call()


def test_fit_embedding_parameters_calls_selector_once_on_training_only() -> None:
    """Given a training series, a spy selector, and an external poisoned test tail.
    When fit_embedding_parameters is called and returned parameters are applied.
    Then the selector is called exactly once with the unmodified training values only,
    and applying frozen parameters does not call it again.
    """
    training = periodic_series(n=160, period=20.0)
    training_snapshot = training.copy()
    poisoned_test = np.array([1e12, -1e12] * 30, dtype=float)
    full_with_test = np.concatenate([training, poisoned_test])
    training_view = full_with_test[: len(training)]
    calls: list[np.ndarray] = []

    def spy(
        values: np.ndarray,
        dim_range: tuple[int, int] = (3, 5),
        max_delay: int = 20,
        **kwargs: object,
    ) -> tuple[int, int, EmbeddingDiagnostics]:
        calls.append(values)
        return select_embedding_parameters(
            values,
            dim_range=dim_range,
            max_delay=max_delay,
            **kwargs,  # type: ignore[arg-type]
        )

    dimension, delay, diagnostics = fit_embedding_parameters(
        training_view,
        dim_range=(1, 4),
        max_delay=10,
        selector=spy,
        theiler_window=5,
    )
    assert len(calls) == 1
    assert calls[0] is training_view
    assert calls[0].shape == training_view.shape
    assert np.array_equal(calls[0], training_snapshot)
    assert not np.any(np.asarray(calls[0]) == poisoned_test[0])

    # Frozen parameters apply to new data without re-entering the selector.
    test_series = periodic_series(n=90, period=12.0)
    test_embedding = takens_embedding(test_series, dimension, delay)
    assert test_embedding.points.ndim == 2
    assert len(calls) == 1
    assert diagnostics.selected_dimension == dimension
    assert diagnostics.selected_delay == delay


def test_fit_embedding_parameters_isolations_and_leaky_metatest() -> None:
    """Given training data and two different external futures.
    When a training-only selector and a deliberately leaky future-reading selector
    are probed for selection invariance.
    Then the training-only selector passes and the leaky selector is detected.
    """
    training = periodic_series(n=160, period=20.0)
    future_a = periodic_series(n=80, period=20.0)
    future_b = np.full(80, 1e6, dtype=float)

    def selection_probe(
        selector_factory: object,
    ) -> bool:
        def fit(future: np.ndarray) -> tuple[int, int]:
            selector = selector_factory(future)  # type: ignore[operator]
            result = fit_embedding_parameters(
                training,
                dim_range=(1, 4),
                max_delay=10,
                selector=selector,
                theiler_window=5,
            )
            return result[0], result[1]

        return fit(future_a) == fit(future_b)

    def clean_factory(_: np.ndarray) -> object:
        def selector(
            values: np.ndarray,
            dim_range: tuple[int, int] = (3, 5),
            max_delay: int = 20,
            **kwargs: object,
        ) -> tuple[int, int, EmbeddingDiagnostics]:
            return select_embedding_parameters(
                values,
                dim_range=dim_range,
                max_delay=max_delay,
                **kwargs,  # type: ignore[arg-type]
            )

        return selector

    def leaky_factory(future: np.ndarray) -> object:
        def selector(
            values: np.ndarray,
            dim_range: tuple[int, int] = (3, 5),
            max_delay: int = 20,
            **kwargs: object,
        ) -> tuple[int, int, EmbeddingDiagnostics]:
            combined = np.concatenate([np.asarray(values, dtype=float), future])
            return select_embedding_parameters(
                combined,
                dim_range=dim_range,
                max_delay=max_delay,
                **kwargs,  # type: ignore[arg-type]
            )

        return selector

    assert selection_probe(clean_factory) is True
    assert selection_probe(leaky_factory) is False


def test_embedding_package_reexports_public_api() -> None:
    """Given the embedding package public contract.
    When the package is imported as a namespace.
    Then every Takens, window and diagnostics public symbol is re-exported and
    listed in __all__.
    """
    from tda_engine import embedding

    expected = {
        "TakensEmbedding",
        "takens_embedding",
        "multivariate_takens_embedding",
        "CausalWindow",
        "iter_causal_windows",
        "EmbeddingDiagnostics",
        "ami_curve",
        "choose_delay",
        "false_nearest_neighbor_curve",
        "choose_dimension",
        "select_embedding_parameters",
        "fit_embedding_parameters",
    }
    assert set(embedding.__all__) == expected
    for name in expected:
        assert hasattr(embedding, name)
