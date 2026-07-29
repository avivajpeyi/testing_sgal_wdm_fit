"""Plot a null-tolerant realistic M0 surface-recovery experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402


BLUE = "#2C6EAA"
ORANGE = "#D17A22"
DARK = "#262626"
GREY = "#9A9A9A"
LIGHT_GREY = "#E5E5E5"


def make_figure(run_dir: Path, output: Path) -> dict[str, float | int | str]:
    """Create the four-panel truth, fit, residual, and modulation figure."""

    arrays = np.load(run_dir / "surface_arrays.npz")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    frequency = np.asarray(arrays["frequency_hz"], dtype=float)
    time_days = np.asarray(arrays["time_seconds"], dtype=float) / 86400.0
    target = np.asarray(arrays["target_surface"], dtype=float)
    fitted = np.asarray(arrays["fitted_surface"], dtype=float)
    excluded = np.asarray(arrays["excluded_frequency"], dtype=bool)
    heldout = np.asarray(arrays["evaluation_time"], dtype=bool)
    retained = ~excluded

    target_masked = np.ma.masked_where(
        np.broadcast_to(excluded[None, :], target.shape), target
    )
    fitted_masked = np.ma.masked_where(
        np.broadcast_to(excluded[None, :], fitted.shape), fitted
    )
    retained_values = target[:, retained]
    value_limits = np.quantile(retained_values, (1.0e-3, 1.0 - 1.0e-3))
    value_norm = LogNorm(vmin=max(value_limits[0], np.finfo(float).tiny),
                         vmax=value_limits[1])

    log_ratio = np.log10(fitted / target)
    log_ratio_masked = np.ma.masked_where(
        np.broadcast_to(excluded[None, :], log_ratio.shape), log_ratio
    )
    ratio_limit = max(0.15, float(np.quantile(np.abs(log_ratio[:, retained]), 0.995)))
    ratio_limit = min(ratio_limit, 0.5)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), constrained_layout=True)
    for ax, surface, title in (
        (axes[0, 0], target_masked, "Injected total PSD surface"),
        (axes[0, 1], fitted_masked, "M0 posterior geometric-mean surface"),
    ):
        mesh = ax.pcolormesh(
            frequency,
            time_days,
            surface,
            norm=value_norm,
            cmap="viridis",
            shading="auto",
            rasterized=True,
        )
        ax.set(xscale="log", xlabel="frequency [Hz]", ylabel="time [days]", title=title)
        ax.set_facecolor(LIGHT_GREY)
        fig.colorbar(mesh, ax=ax, label="WDM coefficient variance")

    ax = axes[1, 0]
    mesh = ax.pcolormesh(
        frequency,
        time_days,
        log_ratio_masked,
        norm=TwoSlopeNorm(vmin=-ratio_limit, vcenter=0.0, vmax=ratio_limit),
        cmap="RdBu_r",
        shading="auto",
        rasterized=True,
    )
    ax.set(
        xscale="log",
        xlabel="frequency [Hz]",
        ylabel="time [days]",
        title="Log residual outside excluded null corridors",
    )
    ax.set_facecolor(LIGHT_GREY)
    fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\widehat S/S_{\rm injected})$")

    ax = axes[1, 1]
    low = retained & (frequency <= 3.0e-3)
    target_envelope = np.mean(target[:, low], axis=1)
    fitted_envelope = np.mean(fitted[:, low], axis=1)
    target_envelope /= np.mean(target_envelope)
    fitted_envelope /= np.mean(fitted_envelope)
    ax.plot(time_days, target_envelope, color=ORANGE, lw=1.7, label="injected")
    ax.plot(time_days, fitted_envelope, color=BLUE, lw=1.5, label="M0")
    ax.plot(
        time_days[heldout],
        fitted_envelope[heldout],
        linestyle="none",
        marker="o",
        markersize=3.2,
        markerfacecolor="white",
        markeredgecolor=BLUE,
        label="M0 at held-out rows",
    )
    ax.axhline(1.0, color=DARK, ls=":", lw=1.0, label="stationary")
    ax.set(
        xlabel="time [days]",
        ylabel="band-mean PSD / annual mean",
        title="Recovered variation below 3 mHz",
    )
    ax.legend(frameon=False, fontsize=8, ncol=2)
    note = (
        f"held-out corr = {metrics['low_frequency_centered_log_correlation']:.3f}\n"
        f"variation amplitude = {metrics['low_frequency_variation_amplitude_ratio']:.3f}\n"
        f"non-null log-RMSE = {metrics['log_rmse_retained']:.3f}\n"
        f"excluded frequencies = {100 * metrics['excluded_frequency_fraction']:.1f}%"
    )
    ax.text(
        0.02,
        0.03,
        note,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color=DARK,
        bbox={"facecolor": "white", "edgecolor": GREY, "alpha": 0.9, "pad": 4},
    )

    fig.suptitle(
        f"Realistic {metrics['channel']}-channel M0 surface recovery, 1 year",
        fontsize=14,
        color=DARK,
    )
    fig.text(
        0.5,
        0.002,
        "Grey corridors are response-derived simulation masks; they are excluded from fitting and scoring.",
        ha="center",
        va="bottom",
        fontsize=8,
        color=DARK,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make_figure(args.run_dir, args.output), indent=2))
