"""Compare the estimated M0 surface with the exact injected surface.

The simulation archives the truth, so recovery can be scored directly rather
than only through whitening.  All four panels use time rows that never entered
the likelihood, and the injected surface -- not a noisy realisation -- as the
reference.

Panel 1 asks whether the spectrum is right, panel 2 where in the plane the error
lives, panel 3 whether the error is bias or scatter, and panel 4 whether the
posterior interval is honest about it: a 90% interval should contain the truth
90% of the time, and a smoothing model has no guarantee that it does.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

BLUE = "#2C6EAA"
ORANGE = "#D17A22"
GREEN = "#1B9E77"
DARK = "#262626"
LOW_BAND_HZ = 3.0e-3


def _load(run_dir: Path) -> dict:
    arrays = np.load(run_dir / "surface_arrays.npz")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    retained = np.asarray(arrays["retained_frequency"], dtype=bool)
    heldout = np.asarray(arrays["evaluation_time"], dtype=bool)
    return {
        "name": run_dir.name,
        "frequency": np.asarray(arrays["frequency_hz"], dtype=float),
        "time_days": np.asarray(arrays["time_seconds"], dtype=float) / 86400.0,
        "retained": retained,
        "heldout": heldout,
        "fitted": np.asarray(arrays["fitted_surface"], dtype=float),
        "target": np.asarray(arrays["target_surface"], dtype=float),
        "log_lower": np.asarray(arrays["fitted_log_lower"], dtype=float),
        "log_upper": np.asarray(arrays["fitted_log_upper"], dtype=float),
        "metrics": metrics,
    }


def _binned(frequency: np.ndarray, values: np.ndarray, n_bins: int = 60):
    """Mean of ``values`` in log-frequency bins, for a readable trend line."""
    edges = np.geomspace(frequency[0], frequency[-1], n_bins + 1)
    index = np.clip(np.digitize(frequency, edges) - 1, 0, n_bins - 1)
    centres = np.sqrt(edges[:-1] * edges[1:])
    means = np.full(n_bins, np.nan)
    for bin_index in range(n_bins):
        selection = index == bin_index
        if np.any(selection):
            means[bin_index] = values[selection].mean()
    return centres, means


def make_figure(run_dir: Path, output: Path) -> dict:
    run = _load(run_dir)
    frequency = run["frequency"]
    retained = run["retained"]
    heldout = run["heldout"]
    fitted = run["fitted"]
    target = run["target"]
    metrics = run["metrics"]

    log_error = np.log(fitted) - np.log(target)
    covered = (np.log(target) >= run["log_lower"]) & (np.log(target) <= run["log_upper"])
    band_frequency = frequency[retained]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4), constrained_layout=True)

    ax = axes[0, 0]
    truth_spectrum = target[heldout][:, retained].mean(axis=0)
    fitted_spectrum = fitted[heldout][:, retained].mean(axis=0)
    ax.loglog(band_frequency, truth_spectrum, color=ORANGE, lw=2.6, label="injected truth")
    ax.loglog(band_frequency, fitted_spectrum, color=BLUE, lw=1.2, label="M0 posterior mean")
    ax.fill_between(band_frequency,
                    np.exp(run["log_lower"][heldout][:, retained].mean(axis=0)),
                    np.exp(run["log_upper"][heldout][:, retained].mean(axis=0)),
                    color=BLUE, alpha=0.3, lw=0, label="90% credible")
    ax.axvline(LOW_BAND_HZ, color=DARK, ls=":", lw=1.0)
    ax.set(xlabel="Frequency [Hz]", ylabel="$S(f)$, held-out time mean",
           title="Time-averaged spectrum on held-out rows")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[0, 1]
    plane = np.where(retained[None, :], log_error, np.nan)
    limit = float(np.nanpercentile(np.abs(plane), 99))
    mesh = ax.pcolormesh(frequency, run["time_days"], plane, shading="nearest",
                         cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -limit, limit))
    ax.set_xscale("log")
    ax.set(xlabel="Frequency [Hz]", ylabel="Time [days]",
           title=r"$\log(\hat S / S_{\rm true})$; grey = masked nulls")
    ax.set_facecolor("0.85")
    fig.colorbar(mesh, ax=ax, label="log ratio")

    ax = axes[1, 0]
    low = retained & (frequency <= LOW_BAND_HZ)
    limit_x = 0.5
    for name, mask, colour in (("$f \\leq 3$ mHz", low, GREEN),
                               ("all retained", retained, BLUE)):
        values = log_error[np.ix_(heldout, mask)].ravel()
        outside = float(np.mean(np.abs(values) > limit_x))
        ax.hist(np.clip(values, -limit_x, limit_x), bins=90, histtype="step",
                density=True, lw=1.6, color=colour,
                label=f"{name}: bias {values.mean():+.4f}, sd {values.std():.4f}"
                      f", {outside:.2%} beyond $\\pm${limit_x}")
    ax.axvline(0.0, color=DARK, ls="--", lw=1.2)
    ax.set_xlim(-limit_x, limit_x)
    ax.set(xlabel=r"$\log(\hat S / S_{\rm true})$ per held-out cell", ylabel="density",
           title="Is the error bias or scatter?")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[1, 1]
    centres, bias = _binned(band_frequency, log_error[np.ix_(heldout, retained)].mean(axis=0))
    _, scatter = _binned(band_frequency, log_error[np.ix_(heldout, retained)].std(axis=0))
    coverage_centres, coverage = _binned(
        band_frequency, covered[np.ix_(heldout, retained)].mean(axis=0), n_bins=24)
    ax.plot(centres, bias, color=BLUE, lw=1.6, label="bias")
    ax.plot(centres, scatter, color=ORANGE, lw=1.6, label="scatter (sd)")
    ax.axhline(0.0, color=DARK, ls="--", lw=1.0)
    ax.set_xscale("log")
    ax.set(xlabel="Frequency [Hz]", ylabel=r"$\log(\hat S / S_{\rm true})$",
           title="Error and interval calibration versus frequency")
    ax.grid(alpha=0.25, lw=0.5)
    twin = ax.twinx()
    twin.plot(coverage_centres, coverage, color=GREEN, lw=1.4, ls=":",
              label="90% interval coverage")
    twin.axhline(0.9, color=GREEN, ls="--", lw=1.0, alpha=0.6)
    twin.set_ylim(0, 1.05)
    twin.set_ylabel("fraction of cells covered", color=GREEN)
    handles, labels = ax.get_legend_handles_labels()
    twin_handles, twin_labels = twin.get_legend_handles_labels()
    ax.legend(handles + twin_handles, labels + twin_labels, fontsize=8, loc="lower left")

    fig.suptitle(
        f"M0 against the injected surface, channel {metrics['channel']}, "
        f"held-out rows: log-RMSE {metrics['log_rmse_low_frequency']:.4f} below 3 mHz, "
        f"{metrics['log_rmse_retained']:.4f} over the retained band",
        fontsize=12)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {key: metrics[key] for key in sorted(metrics)
               if key.startswith(("truth_", "credible_width_", "log_rmse_"))}
    summary["run"] = run["name"]
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make_figure(args.run_dir, args.output), indent=2))
