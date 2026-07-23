"""Small time-domain pilot for the M0/M1 shared-Galaxy comparison.

The pilot synthesizes independent A/E/T time series, modulates independent
Galactic realizations with the common known orbital envelope, transforms the result
with the package WDM implementation, and persists calibrated coefficient
powers for downstream inference.  The short pilot uses orbital phase as its
time coordinate; it is a plumbing test, not a full one-year production run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from wdm_transform import TimeSeries

from tv_pspline_psd.datasets.lisa_tdi import (
    digman_cornish_power_modulation,
    lisa_galactic_confusion_psd,
    lisa_instrument_psd,
)


CHANNELS = ("A", "E", "T")


def _colored_series(psd: np.ndarray, rng: np.random.Generator, dt: float) -> np.ndarray:
    """Draw a real Gaussian series with an approximate one-sided target PSD."""
    n = 2 * (psd.size - 1)
    spectrum = np.zeros(psd.size, dtype=complex)
    # For the rFFT convention used by ``irfft``, a one-sided target PSD needs
    # E[|X_k|^2] = n S(f_k) / dt at positive frequencies.  The two independent
    # real/imaginary draws therefore each carry half of that variance.
    spectrum[1:-1] = np.sqrt(np.maximum(psd[1:-1], 0.0) * n / (2.0 * dt)) * (
        rng.standard_normal(psd.size - 2) + 1j * rng.standard_normal(psd.size - 2)
    )
    spectrum[0] = np.sqrt(max(psd[0], 0.0) * n / dt) * rng.standard_normal()
    spectrum[-1] = np.sqrt(max(psd[-1], 0.0) * n / dt) * rng.standard_normal()
    return np.fft.irfft(spectrum, n=n)


def run_demo(output_dir: Path, *, seed: int = 20260723) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    # Long enough to resolve the requested 10^{-4} Hz lower edge while keeping
    # the pilot lightweight.  The phase coordinate still spans one synthetic
    # orbital cycle; a full-year run is a later scaling study.
    n = 4_194_304
    dt = 1.0
    nt = 32
    frequencies = np.fft.rfftfreq(n, dt)
    instrument = lisa_instrument_psd(np.maximum(frequencies, 1.0e-6))
    galactic = lisa_galactic_confusion_psd(np.maximum(frequencies, 1.0e-6), tobs_key="1yr")
    scale = float(np.median(instrument + galactic))
    instrument /= scale
    galactic /= scale
    phase = np.arange(n) / n
    modulation = digman_cornish_power_modulation(phase, channel="A", tobs_key="1yr", n_year_cycles=1.0)
    modulation /= np.mean(modulation)
    noise_scales = np.array((1.0, 1.25, 0.75))

    noise_series = np.stack([
        _colored_series(instrument * channel_scale, rng, dt)
        for channel_scale in noise_scales
    ])
    # The simplified diagonal A/E/T model assumes the same Galactic *PSD*, not
    # the same stochastic realization in each channel.
    galactic_series = np.stack([
        np.sqrt(modulation) * _colored_series(galactic, rng, dt)
        for _ in noise_scales
    ])
    time_series = noise_series + galactic_series
    wdm = TimeSeries(time_series, dt).to_wdm(nt=nt)
    noise_wdm = TimeSeries(noise_series, dt).to_wdm(nt=nt)
    galactic_wdm = TimeSeries(galactic_series, dt).to_wdm(nt=nt)
    coefficients = np.asarray(wdm.coeffs)
    frequency_grid = np.asarray(wdm.freq_grid)
    keep = (frequency_grid >= 1.0e-4) & (frequency_grid <= 1.0e-1)
    coefficients = coefficients[:, :, keep]
    noise_coefficients = np.asarray(noise_wdm.coeffs)[:, :, keep]
    galactic_coefficients = np.asarray(galactic_wdm.coeffs)[:, :, keep]
    frequency_grid = frequency_grid[keep]
    instrument_selected = instrument[np.searchsorted(frequencies, frequency_grid)]
    galactic_selected = galactic[np.searchsorted(frequencies, frequency_grid)]

    # Estimate the transform calibration from unit white noise on the same grid.
    white = TimeSeries(rng.standard_normal((1, n)), dt).to_wdm(nt=nt)
    calibration = np.mean(np.asarray(white.coeffs)[:, :, keep] ** 2, axis=(0, 1))
    power = coefficients**2 / calibration[None, None, :]
    noise_power = noise_coefficients**2 / calibration[None, None, :]
    galactic_power = galactic_coefficients**2 / calibration[None, None, :]

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "time_domain_arrays.npz", time_series=time_series,
        coefficients=coefficients, power=power, calibration=calibration,
        noise_power=noise_power, galactic_power=galactic_power,
        frequency_hz=frequency_grid, time_grid=np.asarray(wdm.time_grid),
        modulation=modulation, instrument_psd=instrument_selected,
        galactic_psd=galactic_selected,
        noise_scales=noise_scales,
        dt=dt, nt=nt,
    )
    metrics = {
        "seed": seed, "n_samples": n, "dt_seconds": dt, "wdm_nt": nt,
        "n_channels": len(CHANNELS), "n_frequency_bins": int(frequency_grid.size),
        "frequency_min_hz": float(frequency_grid.min()),
        "frequency_max_hz": float(frequency_grid.max()),
        "mean_calibration": float(np.mean(calibration)),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results" / "time_domain_demo")
    parser.add_argument("--seed", type=int, default=20260723)
    args = parser.parse_args()
    print(json.dumps(run_demo(args.output_dir, seed=args.seed), indent=2))
