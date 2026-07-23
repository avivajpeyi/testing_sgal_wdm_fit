"""Estimate a fixed WDM-domain Galactic template from independent simulations.

The output is deliberately separate from the inference realization.  It
contains the mean calibrated WDM power surface of foreground-only draws, which
can be turned into the fixed ``G(f) r(t)`` template by
``posterior_time_domain.py``.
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

from time_domain_demo import _colored_series


def run(data_path: Path, output_path: Path, *, n_realizations: int = 16,
        seed: int = 20260724, component: str = "galactic") -> dict[str, float | int | str]:
    """Average independent component-only WDM powers on the saved grid."""
    if n_realizations < 1:
        raise ValueError("n_realizations must be positive")
    if component not in {"galactic", "instrument"}:
        raise ValueError("component must be 'galactic' or 'instrument'")
    data = np.load(data_path)
    n = int(data["time_series"].shape[-1])
    dt = float(data["dt"])
    nt = int(data["nt"])
    frequency = np.asarray(data["frequency_hz"], dtype=float)
    calibration = np.asarray(data["calibration"], dtype=float)
    rng = np.random.default_rng(seed)

    fft_frequency = np.fft.rfftfreq(n, dt)
    instrument = lisa_instrument_psd(np.maximum(fft_frequency, 1.0e-6))
    galactic = lisa_galactic_confusion_psd(
        np.maximum(fft_frequency, 1.0e-6), tobs_key="1yr"
    )
    scale = float(np.median(instrument + galactic))
    instrument /= scale
    galactic /= scale
    phase = np.arange(n) / n
    modulation = digman_cornish_power_modulation(
        phase, channel="A", tobs_key="1yr", n_year_cycles=1.0
    )
    modulation /= np.mean(modulation)

    accumulator = np.zeros((int(data["time_grid"].size), frequency.size), dtype=float)
    for _ in range(n_realizations):
        if component == "galactic":
            series = np.sqrt(modulation) * _colored_series(galactic, rng, dt)
        else:
            series = _colored_series(instrument, rng, dt)
        wdm = TimeSeries(series[None, :], dt).to_wdm(nt=nt)
        coeffs = np.asarray(wdm.coeffs)[0]
        wdm_frequency = np.asarray(wdm.freq_grid)
        keep = (wdm_frequency >= 1.0e-4) & (wdm_frequency <= 1.0e-1)
        if not np.allclose(wdm_frequency[keep], frequency):
            raise RuntimeError("foreground calibration WDM grid does not match inference data")
        accumulator += coeffs[:, keep] ** 2 / calibration[None, :]

    mean_power = accumulator / n_realizations
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "frequency_hz": frequency,
        "time_grid": np.asarray(data["time_grid"], dtype=float),
        "n_realizations": n_realizations,
        "seed": seed,
    }
    arrays[f"{component}_power_mean"] = mean_power
    np.savez_compressed(output_path, **arrays)
    metrics = {
        "n_realizations": n_realizations,
        "seed": seed,
        "n_time": int(mean_power.shape[0]),
        "n_frequency": int(mean_power.shape[1]),
        "component": component,
    }
    output_path.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="time-domain archive whose grid and calibration are reused")
    parser.add_argument("--output", type=Path, required=True,
                        help="output template archive")
    parser.add_argument("--n-realizations", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--component", choices=("galactic", "instrument"), default="galactic")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output, n_realizations=args.n_realizations,
                         seed=args.seed, component=args.component), indent=2))
