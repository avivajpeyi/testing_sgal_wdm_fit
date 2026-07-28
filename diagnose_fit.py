"""Goodness-of-fit diagnostics for the time-domain M0/M1 posteriors.

The panels answer three separate questions:

* is the posterior total variance calibrated (whitening)?
* is the annual Galactic modulation actually recovered?
* where do the fitted parameters sit relative to the injection?

Whitening uses ``z^2 = w^2 / S`` rather than ``z = w / sqrt(S)`` because the
data archive stores only squared coefficients; for a zero-mean Gaussian the
sign carries no calibration information.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

from time_domain_demo import SECONDS_PER_YEAR


BLUE, ORANGE, DARK = "#2C6EAA", "#D17A22", "#262626"
TIME_KEEP, FREQUENCY_KEEP = slice(2, -2), slice(4, -1)
# Below this frequency the Galactic foreground dominates the total variance, so
# it is where the annual envelope is measurable.
GALACTIC_BAND_HZ = 3.0e-3


def _mean_z2_reference(n_cells: np.ndarray) -> np.ndarray:
    """Standard deviation of a mean of ``n`` independent chi-squared_1 draws."""
    return np.sqrt(2.0 / np.asarray(n_cells, dtype=float))


def _whiten(power: np.ndarray, variance: np.ndarray) -> np.ndarray:
    return power / variance


def make_figure(output: Path, *, data_path: Path, m1_dir: Path,
                m0_dir: Path | None = None) -> dict[str, float]:
    data = np.load(data_path)
    power = np.asarray(data["power"], dtype=float)[:, TIME_KEEP, FREQUENCY_KEEP]
    galactic_power = np.asarray(data["galactic_power"], dtype=float)[:, TIME_KEEP, FREQUENCY_KEEP]
    frequency = np.asarray(data["frequency_hz"], dtype=float)[FREQUENCY_KEEP]
    time_days = np.asarray(data["time_grid"], dtype=float)[TIME_KEEP] / 86400.0

    m1 = np.load(m1_dir / "posterior_arrays.npz", allow_pickle=True)
    starts = np.asarray(m1["m1_bin_starts"], dtype=int)
    stops = np.asarray(m1["m1_bin_stops"], dtype=int)
    counts = (stops - starts).astype(float)
    binned_frequency = np.asarray(m1["m1_frequency"], dtype=float)
    # Each bin holds one variance value, so expanding it back over its channels
    # whitens every cell without ever forming a per-cell posterior surface.
    segment = np.repeat(np.arange(starts.size), counts.astype(int))
    m1_total_median = np.asarray(m1["m1_total_q"], dtype=float)[1]
    # Whiten only the channels M1 was actually fitted on.
    m1_channels = list(np.asarray(m1["m1_channels"], dtype=int)) if "m1_channels" in m1.files else [0, 1, 2]
    z2 = _whiten(power[m1_channels], m1_total_median[:, :, segment])

    m0_z2 = None
    if m0_dir is not None:
        m0 = np.load(m0_dir / "m0_posterior_arrays.npz")
        m0_metrics = json.loads((m0_dir / "m0_metrics.json").read_text())
        # The stride must come from the fit, not from a size ratio: the strided
        # grid length rounds up, so dividing the sizes is off by one.
        stride = int(m0_metrics["m0_frequency_stride"])
        channel = int(m0_metrics.get("m0_channel", 0))
        m0_z2 = _whiten(power[channel, :, ::stride][None, :, :],
                        np.asarray(m0["median"], dtype=float)[None, :, :])

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.0), constrained_layout=True)

    ax = axes[0, 0]
    edges = np.linspace(0.0, 6.0, 90)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.hist(z2.ravel(), bins=edges, density=True, color=BLUE, alpha=0.55, label=r"$M_1$")
    if m0_z2 is not None:
        ax.hist(m0_z2.ravel(), bins=edges, density=True, histtype="step",
                color=DARK, lw=1.4, label=r"$M_0$ (channel A)")
    ax.plot(centers, chi2(1).pdf(centers), color=ORANGE, lw=1.8, ls="--", label=r"$\chi^2_1$")
    ax.set(xlabel=r"$z^2 = w^2 / \hat S$", ylabel="density", yscale="log",
           title="Whitening: pointwise calibration")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    row_mean = np.mean(z2, axis=(0, 2))
    sigma = _mean_z2_reference(z2.shape[0] * z2.shape[2])
    # M0 is fitted on a strided grid, so it averages far fewer cells per time
    # row and is intrinsically noisier. Each model needs its own sampling band
    # or the comparison reads as a model difference when it is a count
    # difference.
    ax.fill_between(time_days, 1.0 - 2.0 * sigma, 1.0 + 2.0 * sigma,
                    color=BLUE, alpha=0.25, linewidth=0, label=r"$M_1$ $\pm 2\sigma$")
    if m0_z2 is not None:
        m0_row_mean = np.mean(m0_z2, axis=(0, 2))
        m0_sigma = _mean_z2_reference(m0_z2.shape[0] * m0_z2.shape[2])
        ax.fill_between(time_days, 1.0 - 2.0 * m0_sigma, 1.0 + 2.0 * m0_sigma,
                        color=DARK, alpha=0.12, linewidth=0, label=r"$M_0$ $\pm 2\sigma$")
        ax.plot(time_days, m0_row_mean, color=DARK, lw=1.1, label=r"$M_0$ (A)")
    ax.plot(time_days, row_mean, color=BLUE, lw=1.3, label=r"$M_1$")
    ax.axhline(1.0, color=ORANGE, ls="--", lw=1.4)
    ax.set(xlabel="time [days]", ylabel=r"mean $z^2$",
           title="Whitening vs time: is the annual envelope captured?")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[0, 2]
    bin_mean = np.stack([np.mean(z2[:, :, s:e]) for s, e in zip(starts, stops)])
    bin_sigma = _mean_z2_reference(z2.shape[0] * z2.shape[1] * counts)
    ax.plot(binned_frequency, bin_mean, color=BLUE, lw=1.0)
    ax.fill_between(binned_frequency, 1.0 - 2.0 * bin_sigma, 1.0 + 2.0 * bin_sigma,
                    color=ORANGE, alpha=0.2, linewidth=0)
    ax.axhline(1.0, color=ORANGE, ls="--", lw=1.4)
    ax.set(xlabel="frequency [Hz]", ylabel=r"mean $z^2$", xscale="log",
           title="Whitening vs frequency: spectral misfit")

    ax = axes[1, 0]
    # Bins are adaptively sized, so the posterior must be averaged with channel
    # counts as weights, over exactly the channels the selected bins cover.
    # A plain mean over bins over-weights the narrow low-frequency ones.
    low = binned_frequency <= GALACTIC_BAND_HZ
    channel_mask = np.zeros(frequency.size, dtype=bool)
    for start, stop in zip(starts[low], stops[low]):
        channel_mask[start:stop] = True
    weights = counts[low]
    galactic_q = (np.asarray(m1["m1_galactic_q"], dtype=float)[:, :, low] * weights).sum(axis=2) / weights.sum()
    realized = np.mean(galactic_power[m1_channels][:, :, channel_mask], axis=(0, 2))
    ax.fill_between(time_days, galactic_q[0], galactic_q[2], color=ORANGE, alpha=0.3, linewidth=0)
    ax.plot(time_days, galactic_q[1], color=ORANGE, lw=1.8, label=r"$M_1$ posterior, 90\% CI")
    ax.plot(time_days, realized, color=DARK, lw=1.0, ls="--", label="realized Galactic power")
    ax.set(xlabel="time [days]", ylabel="mean coefficient variance",
           title=f"Galactic power below {GALACTIC_BAND_HZ:g} Hz: annual modulation")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    amplitude = np.asarray(m1["amplitude"], dtype=float)
    f_knee = np.asarray(m1["f_knee"], dtype=float)
    if f_knee.size:
        metrics = json.loads((m1_dir / "metrics.json").read_text())
        reference = float(metrics["m1_f_knee_reference"])
        ax.scatter(amplitude, f_knee * 1e3, s=5, color=BLUE, alpha=0.4)
        ax.axvline(1.0, color=ORANGE, ls="--", lw=1.4)
        ax.axhline(reference * 1e3, color=ORANGE, ls="--", lw=1.4, label="injected value")
        ax.set(xlabel=r"$A_{\rm gal}$", ylabel=r"$f_{\rm knee}$ [mHz]",
               title="Parametric M1 joint posterior")
        ax.legend(fontsize=8)
    else:
        ax.hist(amplitude, bins=40, color=BLUE, alpha=0.6)
        ax.axvline(1.0, color=ORANGE, ls="--", lw=1.4, label="injected value")
        ax.set(xlabel=r"$A_{\rm gal}$", ylabel="draws", title="M1 amplitude posterior")
        ax.legend(fontsize=8)

    ax = axes[1, 2]
    # The component split is only identifiable where the foreground is a
    # non-negligible share of the total, so this panel bounds where any
    # statement about Galactic recovery can be made at all.
    galactic_truth_bins = np.stack([np.mean(galactic_power[m1_channels][:, :, s:e]) for s, e in zip(starts, stops)])
    instrument_bins = np.asarray(m1["m1_instrument_q"], dtype=float)[1].mean(axis=0)
    share = galactic_truth_bins / instrument_bins
    ax.loglog(binned_frequency, share, color=ORANGE, lw=1.2)
    ax.axhline(1.0, color=DARK, ls=":", lw=1.0)
    ax.axhline(0.03, color=DARK, ls="--", lw=1.0)
    ax.set(xlabel="frequency [Hz]", ylabel="Galactic / instrument variance",
           ylim=(1e-4, 2.0 * share.max()),
           title="Realized foreground share (identifiable band)")

    fig.suptitle(f"Fit diagnostics: {m1_dir.name}", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "m1_mean_z2": float(np.mean(z2)),
        "m1_median_z2": float(np.median(z2)),
        "m1_frac_z2_above_3.84": float(np.mean(z2 > 3.84)),
        # Deviations are quoted in units of each model's own sampling sigma, so
        # M0 and M1 are comparable despite their different cell counts. The
        # expected maximum over ``n_time`` rows is about 3 sigma.
        "m1_max_time_row_deviation_sigmas": float(np.max(np.abs(row_mean - 1.0)) / sigma),
        "m1_max_abs_frequency_bin_deviation": float(np.max(np.abs(bin_mean - 1.0))),
        "m1_max_frequency_bin_deviation_sigmas": float(np.max(np.abs(bin_mean - 1.0) / bin_sigma)),
        "galactic_modulation_range": float(realized.max() / realized.min()),
    }
    if m0_z2 is not None:
        summary["m0_mean_z2"] = float(np.mean(m0_z2))
        summary["m0_max_time_row_deviation_sigmas"] = float(
            np.max(np.abs(np.mean(m0_z2, axis=(0, 2)) - 1.0))
            / _mean_z2_reference(m0_z2.shape[0] * m0_z2.shape[2])
        )
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--m1-dir", type=Path, required=True)
    parser.add_argument("--m0-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make_figure(args.output, data_path=args.data,
                                 m1_dir=args.m1_dir, m0_dir=args.m0_dir), indent=2))
