"""Render posterior median/90% bands for the converged M0/M1 pilot."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLUE, ORANGE, DARK = "#2C6EAA", "#D17A22", "#262626"


def _band(ax, x, quantiles, color, label):
    lower, median, upper = quantiles
    ax.fill_between(x, lower, upper, color=color, alpha=0.28, linewidth=0)
    ax.plot(x, lower, color=color, alpha=0.65, lw=0.7, ls=":")
    ax.plot(x, upper, color=color, alpha=0.65, lw=0.7, ls=":")
    ax.plot(x, median, color=color, lw=1.8, label=label)


def make_figure(output: Path, *, m0_dir: Path | None = None, m1_dir: Path | None = None,
                truth_data: Path | None = None, galactic_template: Path | None = None,
                instrument_template: Path | None = None) -> None:
    if m0_dir is None:
        raise ValueError("m0_dir is required; pass the M0 output from the same data run")
    m0 = np.load(m0_dir / "m0_posterior_arrays.npz")
    if m1_dir is None:
        raise ValueError("m1_dir is required; pass the M1 output from the same data run")
    m1 = np.load(m1_dir / "posterior_arrays.npz", allow_pickle=True)
    if truth_data is None:
        raise ValueError("truth_data is required; use the matching time-domain archive")
    truth = np.load(truth_data)

    f0 = m0["frequency"]
    fm = m1["m1_frequency"]
    ftruth = truth["frequency_hz"][4:-1]
    noise_truth_cells = truth["noise_power"][:, 2:-2, 4:-1]
    gal_truth_cells = truth["galactic_power"][:, 2:-2, 4:-1]

    m0_mean = np.mean(m0["median"], axis=0)
    m0_q = np.stack((np.mean(m0["lower"], axis=0), m0_mean, np.mean(m0["upper"], axis=0)))
    m1_total_q = np.mean(m1["m1_total_q"][:, 0], axis=1)
    m1_gal_q = np.mean(m1["m1_galactic_q"], axis=1)
    m1_noise_q = m1["m1_instrument_q"][:, 0]
    groups = [np.arange(start, stop) for start, stop in zip(m1["m1_bin_starts"], m1["m1_bin_stops"])]
    if galactic_template is not None and instrument_template is not None:
        galibration = np.load(galactic_template)
        instrument_calibration = np.load(instrument_template)
        galactic_mean = np.asarray(galibration["galactic_power_mean"], dtype=float)[2:-2, 4:-1]
        instrument_mean = np.asarray(instrument_calibration["instrument_power_mean"], dtype=float)[2:-2, 4:-1]
        channel_scales = np.asarray(truth["noise_scales"], dtype=float) if "noise_scales" in truth.files else np.array((1.0, 1.25, 0.75))
        noise_truth = np.asarray([channel_scales[0] * np.mean(instrument_mean[:, group]) for group in groups])
        gal_truth = np.asarray([np.mean(galactic_mean[:, group]) for group in groups])
        reference_label = "independent WDM variance reference"
    else:
        noise_truth = np.asarray([np.mean(noise_truth_cells[0, :, group]) for group in groups])
        gal_truth = np.asarray([np.mean(gal_truth_cells[:, :, group]) for group in groups])
        reference_label = "realized WDM component power"

    fig, axes = plt.subplots(3, 1, figsize=(8.4, 9.2), constrained_layout=True)
    ax = axes[0]
    _band(ax, f0, m0_q, DARK, r"$M_0$ total (A), posterior median + 90\% CI")
    _band(ax, fm, m1_total_q, BLUE, r"$M_1$ total (A), posterior median + 90\% CI")
    ax.loglog(fm, noise_truth + gal_truth, color="0.4", ls="--", label=reference_label)
    ax.set(xlabel="frequency [Hz]", ylabel="coefficient variance", title="Total-spectrum comparison")
    ax.legend(fontsize=8)

    ax = axes[1]
    _band(ax, fm, m1_gal_q, ORANGE, r"$M_1$ shared Galactic component")
    _band(ax, fm, m1_noise_q, BLUE, r"$M_1$ instrumental A component")
    ax.loglog(fm, gal_truth, color=ORANGE, ls="--", label="Galactic variance reference")
    ax.loglog(fm, noise_truth, color=BLUE, ls="--", label="instrumental A variance reference")
    ax.set(xlabel="frequency [Hz]", ylabel="coefficient variance", title="M1 component posteriors")
    # Below this floor the Galactic component is negligible relative to the
    # instrumental reference; extending the log axis there only hides the CI.
    ax.set_ylim(0.2 * np.min(noise_truth), 2.0 * max(np.max(noise_truth), np.max(gal_truth)))
    ax.legend(fontsize=8, ncol=2)
    ax = axes[2]
    noise_ratio_q = m1_noise_q / noise_truth[None, :]
    gal_ratio_q = m1_gal_q / gal_truth[None, :]
    foreground_relevant = gal_truth >= 0.03 * noise_truth
    gal_ratio_q[:, ~foreground_relevant] = np.nan
    _band(ax, fm, noise_ratio_q, BLUE, r"instrumental A posterior / reference")
    _band(ax, fm, gal_ratio_q, ORANGE, r"Galactic posterior / reference")
    ax.axhline(1.0, color=DARK, lw=1.0, ls="--", label="reference value")
    ax.set(xlabel="frequency [Hz]", ylabel="posterior / reference", title="M1 component recovery: foreground-relevant band")
    ax.set_ylim(0.5, 1.5)
    ax.legend(fontsize=8, ncol=2)
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlim(1e-4, 1e-1)
    fig.suptitle("Time-domain pilot: posterior uncertainty", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m0-dir", type=Path, required=True)
    parser.add_argument("--m1-dir", type=Path, required=True)
    parser.add_argument("--truth-data", type=Path, required=True)
    parser.add_argument("--galactic-template", type=Path)
    parser.add_argument("--instrument-template", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "posterior_time_domain_m0_m1_ci.png")
    args = parser.parse_args()
    make_figure(args.output, m0_dir=args.m0_dir, m1_dir=args.m1_dir,
                truth_data=args.truth_data, galactic_template=args.galactic_template,
                instrument_template=args.instrument_template)
