import numpy as np
import pytest

from response_template import flattening_metrics, log_log_curvature


def _notched_surface(frequency, times, depth=1.0e-6):
    """A smooth power law times a moving, deep, narrow notch."""
    template = np.empty((times.size, frequency.size))
    for row, drift in enumerate(np.linspace(-1.0, 1.0, times.size)):
        centre = 0.05 * (1.0 + 2.0e-3 * drift)
        notch = np.exp(-0.5 * ((frequency - centre) / 2.0e-4) ** 2)
        template[row] = frequency**2 * (1.0 - (1.0 - depth) * notch)
    return template


def test_curvature_is_blind_to_power_laws_and_sees_cusps():
    frequency = np.linspace(1.0e-4, 1.0e-1, 2000)
    power_law = np.tile(frequency**-2.5, (3, 1))
    curvature = log_log_curvature(power_law, frequency)
    assert np.max(curvature) < 1.0e-6

    notched = _notched_surface(frequency, np.arange(3.0))
    assert np.percentile(log_log_curvature(notched, frequency), 99) > 10.0


def test_curvature_is_insensitive_to_grid_spacing():
    # The same function on a four-times finer grid must give the same curvature;
    # a plain second difference would fall by sixteen.
    coarse = np.linspace(1.0e-3, 1.0e-1, 500)
    fine = np.linspace(1.0e-3, 1.0e-1, 2000)

    def surface(frequency):
        return np.tile(np.exp(-0.5 * (np.log(frequency / 0.01) ** 2)), (2, 1))

    ratio = (
        np.median(log_log_curvature(surface(fine), fine))
        / np.median(log_log_curvature(surface(coarse), coarse))
    )
    assert ratio == pytest.approx(1.0, rel=0.05)


def test_flattening_metrics_report_the_gain_of_dividing_by_the_template():
    frequency = np.linspace(1.0e-4, 1.0e-1, 2000)
    times = np.arange(4.0)
    template = _notched_surface(frequency, times)
    # A genuinely smooth remainder: the surface is the template times a smooth
    # spectrum, which is exactly the factorization the technique assumes.
    surface = template * (1.0 + (frequency / 0.01) ** -1.5)[None, :]

    metrics = flattening_metrics(surface, template, frequency)
    # The notch is narrow, so away from it the curvature is that of the smooth
    # factor and normalizing neither helps nor hurts -- exactly what the real
    # surface does below 3 mHz, where there are no nulls.  The gain is in the
    # tail and in the dynamic range.
    assert metrics["log_curvature_median_ratio"] == pytest.approx(1.0, rel=0.05)
    assert metrics["log_curvature_p99_ratio"] < 1.0e-3
    assert metrics["dynamic_range_ratio"] < 0.3


def test_curvature_rejects_non_positive_and_mismatched_input():
    frequency = np.linspace(1.0e-4, 1.0e-1, 10)
    with pytest.raises(ValueError):
        log_log_curvature(np.zeros((2, 10)), frequency)
    with pytest.raises(ValueError):
        log_log_curvature(np.ones((2, 9)), frequency)
    with pytest.raises(ValueError):
        log_log_curvature(np.ones(10), frequency)
