"""Smooth an independently calibrated WDM component-variance surface.

The calibration mean at an individual WDM pixel still has Monte-Carlo error.
This utility applies a local Gaussian smoother to log variance, preserving a
general time--frequency surface rather than imposing a separable model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def run(input_path: Path, output_path: Path, *, component: str,
        sigma_time: float = 0.75, sigma_frequency: float = 3.0) -> dict[str, float | str]:
    if component not in {"galactic", "instrument"}:
        raise ValueError("component must be 'galactic' or 'instrument'")
    if sigma_time < 0 or sigma_frequency < 0:
        raise ValueError("smoothing widths must be non-negative")
    source = np.load(input_path)
    key = f"{component}_power_mean"
    power = np.asarray(source[key], dtype=float)
    if np.any(power <= 0) or not np.all(np.isfinite(power)):
        raise ValueError("template power must be finite and strictly positive")
    smooth = np.exp(gaussian_filter(np.log(power), sigma=(sigma_time, sigma_frequency), mode="nearest"))
    # The template amplitude convention is linear variance.  Log smoothing
    # otherwise changes the arithmetic mean (Jensen's inequality), which would
    # be spuriously absorbed by the inferred Galactic amplitude.
    normalization = float(np.mean(power) / np.mean(smooth))
    smooth *= normalization
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        **{
            key: smooth,
            f"raw_{key}": power,
            "frequency_hz": np.asarray(source["frequency_hz"], dtype=float),
            "time_grid": np.asarray(source["time_grid"], dtype=float),
            "component": component,
            "sigma_time": sigma_time,
            "sigma_frequency": sigma_frequency,
            "linear_mean_normalization": normalization,
            "source": str(input_path),
        },
    )
    metrics = {
        "component": component,
        "sigma_time": sigma_time,
        "sigma_frequency": sigma_frequency,
        "input": str(input_path),
        "linear_mean_normalization": normalization,
    }
    output_path.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--component", choices=("galactic", "instrument"), required=True)
    parser.add_argument("--sigma-time", type=float, default=0.75)
    parser.add_argument("--sigma-frequency", type=float, default=3.0)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, component=args.component,
                         sigma_time=args.sigma_time, sigma_frequency=args.sigma_frequency), indent=2))
