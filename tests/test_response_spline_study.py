import numpy as np
import pytest

from response_spline_study import (
    bspline_design,
    fit_maximum_likelihood,
    frequency_knots,
    least_squares_log_surface,
)


def test_design_matrix_is_a_partition_of_unity():
    x = np.linspace(0.0, 1.0, 50)
    basis = bspline_design(x, np.linspace(0.0, 1.0, 6)[1:-1])
    assert basis.shape == (50, 8)
    assert np.allclose(basis.sum(axis=1), 1.0)


def test_design_matrix_rejects_knots_outside_the_range():
    x = np.linspace(0.0, 1.0, 20)
    with pytest.raises(ValueError):
        bspline_design(x, np.array([0.5, 1.0]))


def test_least_squares_projection_is_exact_for_a_surface_in_the_span():
    time = np.linspace(0.0, 1.0, 30)
    frequency = np.geomspace(1.0e-4, 1.0e-1, 200)
    time_basis = bspline_design(time, np.linspace(0.0, 1.0, 5)[1:-1])
    frequency_basis = bspline_design(frequency, frequency_knots(frequency, 6, "log"))
    truth = np.arange(time_basis.shape[1] * frequency_basis.shape[1], dtype=float)
    truth = truth.reshape(time_basis.shape[1], frequency_basis.shape[1]) / 100.0
    surface = time_basis @ truth @ frequency_basis.T

    recovered = least_squares_log_surface(surface, time_basis, frequency_basis)
    assert np.allclose(recovered, truth, atol=1.0e-8)


def test_maximum_likelihood_recovers_a_known_log_surface():
    rng = np.random.default_rng(11)
    time = np.linspace(0.0, 1.0, 40)
    frequency = np.geomspace(1.0e-4, 1.0e-1, 400)
    time_basis = bspline_design(time, np.linspace(0.0, 1.0, 4)[1:-1])
    frequency_basis = bspline_design(frequency, frequency_knots(frequency, 5, "log"))

    log_truth = (
        np.log(frequency)[None, :] * -1.5 + 0.3 * np.sin(2.0 * np.pi * time)[:, None]
    )
    # Chi-squared_1 coefficient powers about the true variance, as in the WDM
    # working likelihood.
    power = np.exp(log_truth) * rng.standard_normal(log_truth.shape) ** 2

    weights, report = fit_maximum_likelihood(power, time_basis, frequency_basis)
    fitted = time_basis @ weights @ frequency_basis.T
    assert report["converged"]
    assert np.sqrt(np.mean((fitted - log_truth) ** 2)) < 0.1


def test_known_log_offset_is_equivalent_to_dividing_the_data():
    rng = np.random.default_rng(3)
    time = np.linspace(0.0, 1.0, 24)
    frequency = np.geomspace(1.0e-4, 1.0e-1, 300)
    time_basis = bspline_design(time, np.linspace(0.0, 1.0, 4)[1:-1])
    frequency_basis = bspline_design(frequency, frequency_knots(frequency, 5, "log"))
    offset = np.tile(np.log(1.0 + 5.0 * np.sin(30.0 * frequency) ** 2), (time.size, 1))
    power = np.exp(offset) * rng.standard_normal((time.size, frequency.size)) ** 2

    with_offset, _ = fit_maximum_likelihood(
        power, time_basis, frequency_basis, log_offset=offset)
    divided, _ = fit_maximum_likelihood(
        power / np.exp(offset), time_basis, frequency_basis)
    # Same optimum, up to where L-BFGS stops on a flat objective; compare the
    # surfaces rather than the coefficients, since that is what is scored.
    difference = time_basis @ (with_offset - divided) @ frequency_basis.T
    assert np.max(np.abs(difference)) < 1.0e-3


def test_hybrid_and_log_knots_differ_where_the_nulls_are():
    frequency = np.geomspace(1.0e-4, 1.0e-1, 1000)
    log_knots = frequency_knots(frequency, 20, "log")
    hybrid = frequency_knots(frequency, 20, "hybrid")
    assert np.sum(log_knots > 2.0e-2) < np.sum(hybrid > 2.0e-2)
