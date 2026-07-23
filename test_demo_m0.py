import numpy as np

from demo_m1 import _m0_surface, fit_m0
from tv_pspline_psd.splines import (
    create_bspline_basis,
    create_difference_penalty_matrix,
)


def test_m0_fit_returns_positive_total_surface_for_constant_power():
    """M0 should represent its direct total-spectrum estimand on a simple grid."""
    time = np.linspace(0.0, 1.0, 12, endpoint=False)
    frequency_coordinate = np.linspace(0.0, 1.0, 15)
    basis_time, _ = create_bspline_basis(time, n_interior_knots=3, degree=3)
    basis_frequency, _ = create_bspline_basis(
        frequency_coordinate, n_interior_knots=4, degree=3
    )
    penalty_time = create_difference_penalty_matrix(basis_time.shape[1], diff_order=2)
    penalty_frequency = create_difference_penalty_matrix(
        basis_frequency.shape[1], diff_order=2
    )
    power = np.full((time.size, frequency_coordinate.size), 2.5)

    fit = fit_m0(
        power,
        basis_time,
        basis_frequency,
        penalty_time,
        penalty_frequency,
        smoothing_time=1.0,
        smoothing_freq=1.0,
    )
    total = _m0_surface(fit, basis_time, basis_frequency)

    assert fit.success
    assert total.shape == power.shape
    assert np.all(np.isfinite(total)) and np.all(total > 0.0)
    np.testing.assert_allclose(total, power, rtol=0.02, atol=0.0)
