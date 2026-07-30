"""Time-domain A/E/T simulation for the M0/M1 Galactic-confusion comparison.

Independent instrumental series plus orbit-modulated Galactic series are
transformed with the package WDM implementation and persisted as calibrated
coefficient powers.  The observation spans a real multi-year time axis, so the
Digman & Cornish annual harmonics sit at their physical periods rather than
being compressed into a short pilot segment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from wdm_transform import TimeSeries

CHANNELS = ("A", "E", "T")
FREQUENCY_BAND = (1.0e-4, 1.0e-1)
NOISE_SCALES = np.array((1.0, 1.25, 0.75))
SECONDS_PER_YEAR = 365.25 * 86400.0
# Only these keys are tabulated by *both* the Robson RCL spectrum fit and the
# Digman & Cornish annual harmonics; a sub-year run uses the one-year entries.
_TOBS_KEYS = {1.0: "1yr", 2.0: "2yr", 4.0: "4yr"}


def tobs_key(years: float) -> str:
    """Nearest tabulated Robson/Digman observation-time key."""
    return _TOBS_KEYS[min(_TOBS_KEYS, key=lambda candidate: abs(candidate - years))]


def sample_count(years: float, dt: float, nt: int) -> int:
    """Largest WDM-valid sample count for the requested duration.

    ``TimeSeries.to_wdm`` requires ``nt`` and ``nf = n / nt`` to both be even,
    so the duration is truncated to the nearest valid grid.
    """
    if nt % 2:
        raise ValueError("nt must be even")
    nf = int(years * SECONDS_PER_YEAR / (dt * nt)) // 2 * 2
    if nf < 2:
        raise ValueError("duration is too short for the requested dt and nt")
    return nt * nf


def injection(n: int, dt: float, years: float):
    """Normalized component PSDs on the rFFT grid plus the orbital power envelope.

    Both PSDs are divided by the median of their sum so the WDM coefficients are
    O(1); ``scale`` is returned so a parametric model can be expressed in the
    same units.

    The spectra come from ``tv_pspline_psd``, imported here rather than at module
    scope so that ``realistic_data.py`` -- which reuses only the band, channel
    names, and Gaussian draw below -- and the response-normalized study can run
    without the inference package installed.
    """
    from tv_pspline_psd.datasets.lisa_tdi import (
        digman_cornish_power_modulation,
        lisa_galactic_confusion_psd,
        lisa_instrument_psd,
    )

    frequencies = np.fft.rfftfreq(n, dt)
    key = tobs_key(years)
    safe = np.maximum(frequencies, 1.0e-6)
    instrument = lisa_instrument_psd(safe)
    galactic = lisa_galactic_confusion_psd(safe, tobs_key=key)
    scale = float(np.median(instrument + galactic))
    modulation = digman_cornish_power_modulation(
        np.arange(n) / n, channel="A", tobs_key=key, n_year_cycles=years
    )
    return frequencies, instrument / scale, galactic / scale, modulation / np.mean(modulation), scale


def _colored_series(psd: np.ndarray, rng: np.random.Generator, dt: float) -> np.ndarray:
    """Draw a real Gaussian series with an approximate one-sided target PSD."""
    n = 2 * (psd.size - 1)
    spectrum = np.zeros(psd.size, dtype=complex)
    # ``irfft`` inverts the convention S(f_k) = (2 dt / n) |X_k|^2, so a
    # one-sided target PSD needs E[|X_k|^2] = n S(f_k) / (2 dt) at the interior
    # frequencies.  The two independent real/imaginary draws each carry half of
    # that variance; the purely real DC and Nyquist bins carry all of it.
    spectrum[1:-1] = np.sqrt(np.maximum(psd[1:-1], 0.0) * n / (4.0 * dt)) * (
        rng.standard_normal(psd.size - 2) + 1j * rng.standard_normal(psd.size - 2)
    )
    spectrum[0] = np.sqrt(max(psd[0], 0.0) * n / (2.0 * dt)) * rng.standard_normal()
    spectrum[-1] = np.sqrt(max(psd[-1], 0.0) * n / (2.0 * dt)) * rng.standard_normal()
    return np.fft.irfft(spectrum, n=n)


def _band_coefficients(series: np.ndarray, dt: float, nt: int, keep: np.ndarray) -> np.ndarray:
    return np.asarray(TimeSeries(series, dt).to_wdm(nt=nt).coeffs)[:, :, keep]


def run_demo(output_dir: Path, *, seed: int = 20260723, years: float = 1.0,
             dt: float = 5.0, nt: int = 256) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    n = sample_count(years, dt, nt)
    frequencies, instrument, galactic, modulation, psd_scale = injection(n, dt, years)

    noise_series = np.stack([
        _colored_series(instrument * channel_scale, rng, dt)
        for channel_scale in NOISE_SCALES
    ])
    # The simplified diagonal A/E/T model assumes the same Galactic *PSD*, not
    # the same stochastic realization in each channel.
    galactic_series = np.stack([
        np.sqrt(modulation) * _colored_series(galactic, rng, dt)
        for _ in NOISE_SCALES
    ])

    wdm = TimeSeries(noise_series + galactic_series, dt).to_wdm(nt=nt)
    frequency_grid = np.asarray(wdm.freq_grid)
    time_grid = np.asarray(wdm.time_grid)
    keep = (frequency_grid >= FREQUENCY_BAND[0]) & (frequency_grid <= FREQUENCY_BAND[1])
    coefficients = np.asarray(wdm.coeffs)[:, :, keep]
    del wdm
    noise_coefficients = _band_coefficients(noise_series, dt, nt, keep)
    galactic_coefficients = _band_coefficients(galactic_series, dt, nt, keep)
    del noise_series, galactic_series

    frequency_grid = frequency_grid[keep]
    instrument_selected = instrument[np.searchsorted(frequencies, frequency_grid)]
    galactic_selected = galactic[np.searchsorted(frequencies, frequency_grid)]

    # Estimate the transform calibration from unit white noise on the same grid.
    white = TimeSeries(rng.standard_normal((1, n)), dt).to_wdm(nt=nt)
    calibration = np.mean(np.asarray(white.coeffs)[:, :, keep] ** 2, axis=(0, 1))
    del white
    power = coefficients**2 / calibration[None, None, :]
    del coefficients
    noise_power = noise_coefficients**2 / calibration[None, None, :]
    galactic_power = galactic_coefficients**2 / calibration[None, None, :]

    # ``calibration`` is the mean squared coefficient of a unit-variance white
    # series, whose one-sided PSD is 2 dt.  A calibrated power is therefore a
    # PSD in units of 2 dt, which is the conversion a parametric model needs.
    # The measured check uses the instrument-only band above the Galactic knee,
    # where the injected spectrum is smooth and the foreground is absent.
    psd_to_power = 1.0 / (2.0 * dt)
    check_band = frequency_grid > 1.0e-2
    measured = float(np.median(
        np.mean(noise_power, axis=1)[:, check_band]
        / (NOISE_SCALES[:, None] * instrument_selected[None, check_band] * psd_to_power)
    ))

    output_dir.mkdir(parents=True, exist_ok=True)
    # ponytail: only squared coefficients ever enter the likelihood, so the
    # signed coefficient array is not archived; M0 reconstructs it from power.
    np.savez(
        output_dir / "time_domain_arrays.npz",
        power=power, calibration=calibration,
        noise_power=noise_power, galactic_power=galactic_power,
        frequency_hz=frequency_grid, time_grid=time_grid,
        modulation=modulation, instrument_psd=instrument_selected,
        galactic_psd=galactic_selected, noise_scales=NOISE_SCALES,
        dt=dt, nt=nt, n_samples=n, years=years, psd_scale=psd_scale,
        psd_to_power=psd_to_power, tobs_key=tobs_key(years),
    )
    metrics = {
        "seed": seed, "n_samples": n, "dt_seconds": dt, "wdm_nt": nt,
        "years": years, "tobs_key": tobs_key(years),
        "duration_seconds": n * dt,
        "duration_years": n * dt / SECONDS_PER_YEAR,
        "time_pixel_days": n * dt / nt / 86400.0,
        "n_channels": len(CHANNELS), "n_frequency_bins": int(frequency_grid.size),
        "n_time_bins": int(time_grid.size),
        "frequency_min_hz": float(frequency_grid.min()),
        "frequency_max_hz": float(frequency_grid.max()),
        "psd_scale": psd_scale,
        "psd_to_power": psd_to_power,
        "psd_to_power_measured_ratio": measured,
        "mean_calibration": float(np.mean(calibration)),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results" / "time_domain_demo")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--years", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=5.0, help="sample spacing; 5 s puts Nyquist at the 0.1 Hz band edge")
    parser.add_argument("--nt", type=int, default=256, help="WDM time pixels; sets time resolution and channel count")
    args = parser.parse_args()
    print(json.dumps(run_demo(args.output_dir, seed=args.seed, years=args.years,
                              dt=args.dt, nt=args.nt), indent=2))
