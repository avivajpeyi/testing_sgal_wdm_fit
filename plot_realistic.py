"""Figures for the anisotropic-response dataset and the M0 fit to it.

Two panels answer the questions the analytic pilot could not: what the
realistic surface actually looks like, and where a smooth log-P-spline stops
being able to follow it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

BLUE, ORANGE, DARK, GREY = "#2C6EAA", "#D17A22", "#262626", "#9A9A9A"
GREEN, PURPLE = "#1B9E77", "#B25C9E"
TIME_KEEP, FREQUENCY_KEEP = slice(2, -2), slice(4, -1)
# Below this frequency the fitted surface is free of TDI transfer nulls.
NULL_FREE_HZ = 2.0e-2


def _load(data_path: Path, m0_dir: Path | None):
    data = np.load(data_path)
    out = {
        "frequency": np.asarray(data["frequency_hz"])[FREQUENCY_KEEP],
        "time_days": np.asarray(data["time_grid"])[TIME_KEEP] / 86400.0,
        "power": np.asarray(data["power"])[:, TIME_KEEP, FREQUENCY_KEEP],
        "galactic": np.asarray(data["galactic_target"])[:, TIME_KEEP, FREQUENCY_KEEP],
        "noise": np.asarray(data["noise_target"])[:, TIME_KEEP, FREQUENCY_KEEP],
    }
    out["total"] = out["galactic"] + out["noise"]
    if m0_dir is not None:
        m0 = np.load(m0_dir / "m0_posterior_arrays.npz")
        out["m0"] = np.asarray(m0["median"])
        out["m0_channel"] = int(json.loads(
            (m0_dir / "m0_metrics.json").read_text()).get("m0_channel", 0))
    return out


def make_figure(output: Path, *, data_path: Path, m0_dir: Path | None = None) -> dict:
    d = _load(data_path, m0_dir)
    f, t = d["frequency"], d["time_days"]
    channel = d.get("m0_channel", 0)

    fig = plt.figure(figsize=(14.0, 9.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)

    # --- components, time averaged -------------------------------------------
    ax = fig.add_subplot(grid[0, 0])
    ax.loglog(f, d["power"][channel].mean(0), ".", color=GREY, ms=1.5, alpha=0.5,
              label="data (time averaged)")
    ax.loglog(f, d["noise"][channel].mean(0), color=GREEN, lw=1.3, label="instrument")
    for c, colour, name in ((0, ORANGE, "A"), (2, PURPLE, "T")):
        ax.loglog(f, d["galactic"][c].mean(0), color=colour, lw=1.3,
                  label=f"Galactic, channel {name}")
    ax.set(xlabel="frequency [Hz]", ylabel="coefficient variance",
           xlim=(f[0], f[-1]), ylim=(1e-12, 1e5),
           title=f"Anisotropic-response components, channel {'AET'[channel]}")
    ax.legend(fontsize=8, loc="lower right")

    # --- annual modulation, from the response alone ---------------------------
    ax = fig.add_subplot(grid[0, 1])
    band = f <= 3.0e-3
    for c, colour, name in ((0, ORANGE, "A"), (1, BLUE, "E")):
        envelope = d["galactic"][c][:, band].mean(1)
        ax.plot(t, envelope / envelope.mean(), color=colour, lw=1.4, label=f"channel {name}")
    ax.axhline(1.0, color=DARK, ls=":", lw=1.0)
    ax.set(xlabel="time [days]", ylabel="Galactic power / mean",
           title="Annual modulation below 3 mHz, from the orbit")
    ax.legend(fontsize=8)

    # --- realistic surface ----------------------------------------------------
    ax = fig.add_subplot(grid[1, 0])
    surface = d["total"][channel]
    mesh = ax.pcolormesh(f, t, surface, norm=LogNorm(vmin=max(surface.min(), 1e-8),
                                                     vmax=surface.max()),
                         shading="auto", cmap="viridis", rasterized=True)
    ax.set(xscale="log", xlabel="frequency [Hz]", ylabel="time [days]",
           title="Injected total surface $S(t,f)$")
    fig.colorbar(mesh, ax=ax, label="coefficient variance")

    # --- M0 against the realized surface --------------------------------------
    ax = fig.add_subplot(grid[1, 1])
    summary: dict = {}
    if "m0" in d:
        realized = d["power"][channel].mean(0)
        fitted = d["m0"].mean(0)
        ratio = fitted / realized
        ax.loglog(f, ratio, color=BLUE, lw=0.8)
        ax.axhline(1.0, color=ORANGE, ls="--", lw=1.2)
        ax.axvspan(NULL_FREE_HZ, f[-1], color=DARK, alpha=0.07)
        ax.text(NULL_FREE_HZ * 1.15, 3e3, "TDI transfer nulls", fontsize=8, color=DARK)
        ax.set(xlabel="frequency [Hz]", ylabel="$M_0$ posterior / realized",
               xlim=(f[0], f[-1]), ylim=(1e-2, 1e6),
               title="$M_0$ recovery: exact below the nulls, blind above")
        good = f < NULL_FREE_HZ
        summary = {
            "channel": "AET"[channel],
            "rms_log_ratio_below_nulls": float(np.sqrt(np.mean(np.log(ratio[good]) ** 2))),
            "max_abs_log_ratio_below_nulls": float(np.max(np.abs(np.log(ratio[good])))),
            "max_abs_log_ratio_all": float(np.max(np.abs(np.log(ratio)))),
            "worst_frequency_hz": float(f[np.argmax(np.abs(np.log(ratio)))]),
            "null_free_band_hz": NULL_FREE_HZ,
        }
    else:
        ax.set_axis_off()

    fig.suptitle(f"Realistic anisotropic dataset: {data_path.parent.name}", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    if summary:
        output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--m0-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make_figure(args.output, data_path=args.data, m0_dir=args.m0_dir), indent=2))
