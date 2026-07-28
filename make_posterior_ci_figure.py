"""Component decomposition figure for the time-domain M0/M1 posteriors.

The reference curves are the *analytic* injected spectra converted into the
calibrated WDM power convention with the archive's ``psd_to_power``.  That is
exact and noise free, so it replaces both the single noisy realization and the
Monte-Carlo template that earlier versions of this figure had to choose
between.  ``psd_to_power_measured_ratio`` in the data metrics is the end-to-end
check that the conversion holds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLUE, ORANGE, DARK, GREY = "#2C6EAA", "#D17A22", "#262626", "#9A9A9A"
TIME_KEEP, FREQUENCY_KEEP = slice(2, -2), slice(4, -1)
# A component contributes meaningfully to the total only above this share; the
# ratio panel is meaningless where it does not.
RELEVANT_SHARE = 0.03


def _band(ax, x, quantiles, color, label, alpha=0.3):
    lower, median, upper = quantiles
    ax.fill_between(x, lower, upper, color=color, alpha=alpha, linewidth=0)
    ax.plot(x, median, color=color, lw=1.7, label=label)


def _bin_mean(values: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    return np.stack([np.mean(values[..., s:e], axis=-1) for s, e in zip(starts, stops)], axis=-1)


def make_figure(output: Path, *, data_path: Path, m1_dir: Path,
                m0_dir: Path | None = None, channel: int = 0) -> None:
    data = np.load(data_path)
    power = np.asarray(data["power"], dtype=float)[channel, TIME_KEEP, FREQUENCY_KEEP]
    frequency = np.asarray(data["frequency_hz"], dtype=float)[FREQUENCY_KEEP]
    time_seconds = np.asarray(data["time_grid"], dtype=float)[TIME_KEEP]
    psd_to_power = float(data["psd_to_power"])
    noise_scale = np.asarray(data["noise_scales"], dtype=float)[channel]
    modulation = np.interp(
        np.linspace(0.0, 1.0, time_seconds.size),
        np.linspace(0.0, 1.0, np.asarray(data["modulation"]).size),
        np.asarray(data["modulation"], dtype=float),
    )

    m1 = np.load(m1_dir / "posterior_arrays.npz", allow_pickle=True)
    starts = np.asarray(m1["m1_bin_starts"], dtype=int)
    stops = np.asarray(m1["m1_bin_stops"], dtype=int)
    binned_frequency = np.asarray(m1["m1_frequency"], dtype=float)

    # Analytic truth in calibrated WDM power units, kept at full resolution so
    # it can also be evaluated on M0's strided grid.
    instrument_full = noise_scale * np.asarray(data["instrument_psd"], dtype=float)[FREQUENCY_KEEP] * psd_to_power
    galactic_full = np.asarray(data["galactic_psd"], dtype=float)[FREQUENCY_KEEP] * psd_to_power
    total_full = instrument_full + np.mean(modulation) * galactic_full
    instrument_truth = _bin_mean(instrument_full, starts, stops)
    galactic_shape_truth = _bin_mean(galactic_full, starts, stops)
    galactic_truth = np.mean(modulation) * galactic_shape_truth
    data_binned = _bin_mean(np.mean(power, axis=0), starts, stops)

    # M1 may have been fitted on a subset of channels, so the requested physical
    # channel has to be located within the channels it actually used.
    m1_channels = list(np.asarray(m1["m1_channels"], dtype=int)) if "m1_channels" in m1.files else [0, 1, 2]
    if channel not in m1_channels:
        raise ValueError(f"M1 was fitted on channels {m1_channels}, not {channel}")
    position = m1_channels.index(channel)
    instrument_q = np.asarray(m1["m1_instrument_q"], dtype=float)[:, position, :]
    galactic_q = np.asarray(m1["m1_galactic_q"], dtype=float)
    total_q = np.asarray(m1["m1_total_q"], dtype=float)[:, position]

    m0_quantiles = m0_frequency = m0_total_truth = None
    if m0_dir is not None:
        m0 = np.load(m0_dir / "m0_posterior_arrays.npz")
        m0_frequency = np.asarray(m0["frequency"], dtype=float)
        stride = int(json.loads((m0_dir / "m0_metrics.json").read_text())["m0_frequency_stride"])
        m0_total_truth = total_full[::stride]
        m0_quantiles = np.stack([np.mean(np.asarray(m0[key], dtype=float), axis=0)
                                 for key in ("lower", "median", "upper")])

    fig = plt.figure(figsize=(14.5, 9.5), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, width_ratios=(1.35, 1.0))
    ax = fig.add_subplot(grid[:, 0])

    ax.loglog(binned_frequency, data_binned, ".", color=GREY, ms=2.5, alpha=0.7,
              label="binned data (time averaged)")
    if m0_quantiles is not None:
        _band(ax, m0_frequency, m0_quantiles, DARK, r"$M_0$ total", alpha=0.22)
    _band(ax, binned_frequency, np.mean(total_q, axis=1), BLUE, r"$M_1$ total")
    _band(ax, binned_frequency, instrument_q, "#1B9E77", r"$M_1$ instrument")
    _band(ax, binned_frequency, np.mean(galactic_q, axis=1), ORANGE, r"$M_1$ Galactic")
    ax.loglog(binned_frequency, instrument_truth, color="#1B9E77", ls="--", lw=1.1)
    ax.loglog(binned_frequency, galactic_truth, color=ORANGE, ls="--", lw=1.1,
              label="analytic injected components")
    ax.set(xlabel="frequency [Hz]", ylabel="coefficient variance",
           xlim=(frequency[0], frequency[-1]),
           ylim=(0.2 * instrument_truth.min(), 5.0 * data_binned.max()),
           title=f"Component decomposition, channel {'AET'[channel]}")
    ax.legend(fontsize=8, loc="lower left")

    galactic_median = np.mean(galactic_q, axis=1)[1]
    total_truth = instrument_truth + galactic_truth

    ax = fig.add_subplot(grid[0, 1])
    if m0_quantiles is not None:
        _band(ax, m0_frequency, m0_quantiles / m0_total_truth[None, :], DARK, r"$M_0$", alpha=0.22)
    _band(ax, binned_frequency, np.mean(total_q, axis=1) / total_truth[None, :], BLUE, r"$M_1$")
    ax.axhline(1.0, color=ORANGE, ls="--", lw=1.0)
    # M0 misses by a factor of two at the confusion knee, so this panel needs a
    # log ratio axis while the component panel does not.
    ax.set(xscale="log", yscale="log", xlabel="frequency [Hz]", ylabel="posterior / truth",
           xlim=(frequency[0], frequency[-1]), ylim=(0.45, 2.2),
           title="Total-spectrum recovery")
    ax.set_yticks([0.5, 0.7, 1.0, 1.5, 2.0])
    ax.set_yticklabels(["0.5", "0.7", "1.0", "1.5", "2.0"])
    ax.legend(fontsize=8, ncol=2)

    ax = fig.add_subplot(grid[1, 1])
    for values, truth, color, label in (
        (instrument_q, instrument_truth, "#1B9E77", "instrument"),
        (np.mean(galactic_q, axis=1), galactic_truth, ORANGE, "Galactic"),
    ):
        relevant = truth >= RELEVANT_SHARE * total_truth
        ratio = np.full_like(values, np.nan)
        ratio[:, relevant] = values[:, relevant] / truth[None, relevant]
        _band(ax, binned_frequency, ratio, color, label)
    ax.axhline(1.0, color=DARK, ls="--", lw=1.0)
    ax.set(xscale="log", xlabel="frequency [Hz]", ylabel="posterior / truth",
           xlim=(frequency[0], frequency[-1]), ylim=(0.7, 1.3),
           title=f"Component recovery (component $\\geq$ {RELEVANT_SHARE:.0%} of total)")
    ax.legend(fontsize=8, ncol=2)

    ax = fig.add_subplot(grid[2, 1])
    # The instrument is stationary while the Galaxy slides with the annual
    # envelope: the two extreme time pixels make that separation visible in a
    # way the time-averaged panel cannot.
    high, low = int(np.argmax(modulation)), int(np.argmin(modulation))
    _band(ax, binned_frequency, galactic_q[:, high, :], ORANGE,
          f"Galactic, day {time_seconds[high] / 86400:.0f} (max)")
    _band(ax, binned_frequency, galactic_q[:, low, :], "#B25C9E",
          f"Galactic, day {time_seconds[low] / 86400:.0f} (min)")
    _band(ax, binned_frequency, instrument_q, "#1B9E77", "instrument (stationary)")
    ax.loglog(binned_frequency, modulation[high] * galactic_shape_truth, color=ORANGE, ls="--", lw=1.0)
    ax.loglog(binned_frequency, modulation[low] * galactic_shape_truth, color="#B25C9E", ls="--", lw=1.0)
    ax.set(xscale="log", yscale="log", xlabel="frequency [Hz]", ylabel="coefficient variance",
           xlim=(frequency[0], frequency[-1]),
           ylim=(0.2 * instrument_truth.min(), 5.0 * galactic_q.max()),
           title=f"Annual modulation: envelope spans {modulation.max() / modulation.min():.1f}x")
    ax.legend(fontsize=8)

    fig.suptitle(f"M0/M1 posterior components: {m1_dir.name}", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Both components are scored only where they matter; elsewhere the ratio is
    # dominated by a quantity the data cannot constrain.
    galactic_relevant = galactic_truth >= RELEVANT_SHARE * total_truth
    instrument_relevant = instrument_truth >= RELEVANT_SHARE * total_truth
    summary = {
        "channel": "AET"[channel],
        "instrument_max_abs_log_ratio_relevant": float(
            np.max(np.abs(np.log(instrument_q[1][instrument_relevant] / instrument_truth[instrument_relevant])))),
        "galactic_max_abs_log_ratio_relevant": float(
            np.max(np.abs(np.log(galactic_median[galactic_relevant] / galactic_truth[galactic_relevant])))),
        "galactic_relevant_band_hz": [float(binned_frequency[galactic_relevant].min()),
                                      float(binned_frequency[galactic_relevant].max())],
        "m1_total_max_abs_log_ratio": float(
            np.max(np.abs(np.log(np.mean(total_q, axis=1)[1] / total_truth)))),
        "modulation_range": float(modulation.max() / modulation.min()),
    }
    if m0_quantiles is not None:
        summary["m0_total_max_abs_log_ratio"] = float(
            np.max(np.abs(np.log(m0_quantiles[1] / m0_total_truth))))
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--m1-dir", type=Path, required=True)
    parser.add_argument("--m0-dir", type=Path)
    parser.add_argument("--channel", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make_figure(args.output, data_path=args.data, m1_dir=args.m1_dir,
                                 m0_dir=args.m0_dir, channel=args.channel), indent=2))
