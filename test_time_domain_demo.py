import numpy as np
import pytest

from time_domain_demo import (
    SECONDS_PER_YEAR,
    _colored_series,
    injection,
    sample_count,
    tobs_key,
)


@pytest.mark.parametrize("dt", (1.0, 5.0))
def test_colored_series_realizes_its_target_one_sided_psd(dt):
    """The injected PSD must be the requested one, not a multiple of it."""
    rng = np.random.default_rng(0)
    n = 2**16
    target = 3.0 * (1.0 + np.fft.rfftfreq(n, dt))
    series = _colored_series(target, rng, dt)
    periodogram = (2.0 * dt / n) * np.abs(np.fft.rfft(series)) ** 2
    # Averaging over many bins beats down the chi-squared_2 scatter.
    ratio = np.mean(periodogram[1:-1] / target[1:-1])
    np.testing.assert_allclose(ratio, 1.0, rtol=0.02)
    np.testing.assert_allclose(np.var(series), np.trapezoid(target, dx=1.0 / (n * dt)), rtol=0.05)


def test_tobs_key_snaps_to_tabulated_durations():
    assert tobs_key(1.0) == "1yr"
    assert tobs_key(2.0) == "2yr"
    assert tobs_key(1.9) == "2yr"


def test_sample_count_is_wdm_valid_and_within_requested_duration():
    n = sample_count(1.0, 5.0, 256)
    assert n % 256 == 0 and (n // 256) % 2 == 0
    duration = n * 5.0
    assert 0.99 * SECONDS_PER_YEAR < duration <= SECONDS_PER_YEAR
    with pytest.raises(ValueError):
        sample_count(1.0, 5.0, 255)


def test_modulation_spans_real_annual_cycles_with_unit_mean():
    n = sample_count(2.0, 5.0, 256)
    _, _, _, modulation, _ = injection(n, 5.0, 2.0)
    np.testing.assert_allclose(np.mean(modulation), 1.0, atol=1e-12)
    # The dominant Digman & Cornish harmonic is k=2, so two years of data hold
    # four maxima rather than the two of the old compressed-phase pilot.
    peaks = np.sum((modulation[1:-1] > modulation[:-2]) & (modulation[1:-1] > modulation[2:]))
    assert peaks == 4
