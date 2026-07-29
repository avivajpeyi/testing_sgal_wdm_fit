"""Seed-level robustness figure for the realistic M0 surface recovery.

One realization can only show that recovery is possible.  This figure asks
whether it is repeatable: the same mask, basis and held-out split applied to
independent noise realizations of the same anisotropic simulation.

The two panels are the two claims a global fit needs.  Left: the recovered
annual modulation on withheld time rows, overlaid across realizations against
the injected curve.  Right: held-out whitening, which is the quantity that
actually scales global-fit residuals -- it must sit at one, and a stationary
noise model does not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE = "#2C6EAA"
ORANGE = "#D17A22"
DARK = "#262626"
GREEN = "#1B9E77"
LOW_BAND_HZ = 3.0e-3


def _band_curve(arrays, key: str, band: np.ndarray) -> np.ndarray:
    """Band-mean surface over the low-frequency retained channels, normalized."""
    surface = np.asarray(arrays[key], dtype=float)[:, band]
    curve = surface.mean(axis=1)
    return curve / curve.mean()


def make_figure(run_dirs: list[Path], output: Path) -> dict:
    runs = []
    for directory in sorted(run_dirs):
        arrays = np.load(directory / "surface_arrays.npz")
        metrics = json.loads((directory / "metrics.json").read_text())
        retained = np.asarray(arrays["retained_frequency"], dtype=bool)
        frequency = np.asarray(arrays["frequency_hz"], dtype=float)
        band = retained & (frequency <= LOW_BAND_HZ)
        runs.append({
            "name": directory.name,
            "time_days": np.asarray(arrays["time_seconds"], dtype=float) / 86400.0,
            "heldout": np.asarray(arrays["evaluation_time"], dtype=bool),
            "injected": _band_curve(arrays, "target_surface", band),
            "fitted": _band_curve(arrays, "fitted_surface", band),
            "metrics": metrics,
        })
    if not runs:
        raise ValueError("no run directories given")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)

    ax = axes[0]
    reference = runs[0]
    ax.plot(reference["time_days"], reference["injected"], color=ORANGE, lw=2.4,
            label="injected", zorder=3)
    for index, run in enumerate(runs):
        ax.plot(run["time_days"], run["fitted"], color=BLUE, lw=1.0, alpha=0.75,
                label="M0, independent realizations" if index == 0 else None)
        held = run["heldout"]
        ax.plot(run["time_days"][held], run["fitted"][held], ".", color=BLUE,
                ms=3.0, alpha=0.6)
    ax.axhline(1.0, color=DARK, ls=":", lw=1.0, label="stationary model")
    correlation = np.array([r["metrics"]["low_frequency_centered_log_correlation"] for r in runs])
    amplitude = np.array([r["metrics"]["low_frequency_variation_amplitude_ratio"] for r in runs])
    ax.set(xlabel="time [days]",
           ylabel=f"band-mean PSD / annual mean  ($f\\leq${LOW_BAND_HZ*1e3:.0f} mHz)",
           title=f"Recovered annual modulation, {len(runs)} realizations")
    ax.legend(fontsize=8, loc="upper left")
    ax.text(0.02, 0.03,
            f"held-out corr $= {correlation.mean():.4f} \\pm {correlation.std(ddof=1):.4f}$\n"
            f"amplitude ratio $= {amplitude.mean():.4f} \\pm {amplitude.std(ddof=1):.4f}$",
            transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(facecolor="white", edgecolor=DARK, alpha=0.85, linewidth=0.6))

    ax = axes[1]
    positions = np.arange(len(runs))
    fitted_z2 = np.array([r["metrics"]["heldout_mean_z2_low_frequency"] for r in runs])
    stationary_z2 = np.array([r["metrics"]["stationary_heldout_mean_z2_low_frequency"] for r in runs])
    ax.plot(positions, fitted_z2, "o-", color=BLUE, lw=1.2, ms=6, label="M0")
    ax.plot(positions, stationary_z2, "s--", color=GREEN, lw=1.2, ms=5,
            label="stationary training baseline")
    ax.axhline(1.0, color=ORANGE, ls="--", lw=1.4, label="correctly scaled")
    ax.set_xticks(positions)
    ax.set_xticklabels([r["name"].removeprefix("s") for r in runs], rotation=30, fontsize=8)
    ax.set(xlabel="realization seed",
           ylabel=r"held-out mean $z^2$  ($f\leq3$ mHz)",
           title="Held-out whitening: the global-fit-relevant check")
    ax.legend(fontsize=8)

    fig.suptitle("Realistic anisotropic simulation: M0 time-varying PSD is repeatable",
                 fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)

    def _spread(key: str) -> dict:
        values = np.array([r["metrics"][key] for r in runs], dtype=float)
        return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                "min": float(values.min()), "max": float(values.max())}

    summary = {
        "n_realizations": len(runs),
        "seeds": [r["name"] for r in runs],
        "total_divergences": int(sum(r["metrics"]["divergences"] for r in runs)),
    }
    for key in ("low_frequency_centered_log_correlation",
                "low_frequency_variation_amplitude_ratio",
                "log_rmse_low_frequency", "log_rmse_retained",
                "stationary_training_log_rmse_retained",
                "heldout_nll_improvement_low_frequency",
                "heldout_mean_z2_low_frequency",
                "stationary_heldout_mean_z2_low_frequency",
                "truth_log_bias_low_frequency", "truth_log_scatter_low_frequency",
                "truth_coverage_90_low_frequency", "credible_width_90_low_frequency",
                "truth_log_bias_retained", "truth_coverage_90_retained"):
        if key not in runs[0]["metrics"]:
            continue
        summary[key] = _spread(key)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make_figure(args.run_dirs, args.output), indent=2))
