import numpy as np
import pytest

from model import (
    HarmonicModulation,
    harmonic_power_envelope,
    m1_total_variance,
    power_whittle_log_likelihood,
    rcl_galactic_psd,
)


def test_zero_harmonics_are_unit_mean_and_positive():
    t = np.linspace(0.0, 1.0, 128, endpoint=False)
    r = harmonic_power_envelope(t, HarmonicModulation(np.zeros(0), np.zeros(0)))
    np.testing.assert_allclose(r, 1.0)
    assert np.all(r > 0)


def test_harmonic_envelope_normalizes_discrete_grid():
    t = np.linspace(0.0, 1.0, 257, endpoint=False)
    mod = HarmonicModulation(np.array([0.4, -0.2]), np.array([0.1, 0.3]))
    r = harmonic_power_envelope(t, mod)
    assert np.all(np.isfinite(r)) and np.all(r > 0)
    np.testing.assert_allclose(np.mean(r), 1.0, rtol=0, atol=1e-14)


def test_m1_surface_is_additive_and_broadcasts_stationary_instrument():
    f = np.geomspace(1e-4, 3e-3, 17)
    t = np.linspace(0.0, 1.0, 12, endpoint=False)
    inst_log = np.log(np.linspace(2.0, 4.0, f.size))
    inst, gal, total = m1_total_variance(
        inst_log, f, t, galactic_amplitude=9e-45,
        modulation=HarmonicModulation(np.array([0.2]), np.array([-0.1])),
    )
    assert inst.shape == gal.shape == total.shape == (t.size, f.size)
    np.testing.assert_allclose(total, inst + gal)
    assert np.all(inst > 0) and np.all(gal > 0)


def test_rcl_psd_rejects_invalid_frequency():
    with pytest.raises(ValueError):
        rcl_galactic_psd(np.array([0.0, 1e-3]))


def test_power_whittle_matches_manual_expression():
    power = np.array([[2.0, 3.0]])
    counts = np.array([[1.0, 2.0]])
    variance = np.array([[4.0, 5.0]])
    expected = -0.5 * np.sum(counts * np.log(variance) + power / variance)
    assert power_whittle_log_likelihood(power, counts, variance) == pytest.approx(expected)
