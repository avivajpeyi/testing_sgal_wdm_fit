"""Plot the raw-vs-response-normalized spline comparison."""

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
GREY = "#9A9A9A"
LIGHT_GREY = "#E5E5E5"

ARM_STYLE = {
    "raw": (ORANGE, "spline on the data"),
    "normalized": (BLUE, "spline on data / response"),
}


def make_figure(run_dir: Path, output: Path, *, zoom_hz: tuple[float, float] = (0.0570, 0.0630)):
    """Four panels: spectra, a null zoom, the log ratio, and error vs knot count."""

    arrays = np.load(run_dir / "response_spline_arrays.npz")
    summary = json.loads((run_dir / "response_spline_study.json").read_text())
    frequency = np.asarray(arrays["frequency_hz"], dtype=float)
    target = np.asarray(arrays["target_surface"], dtype=float)
    retained = np.asarray(arrays["retained_frequency"], dtype=bool)
    heldout = np.asarray(arrays["evaluation_time"], dtype=bool)
    surfaces = {arm: np.asarray(arrays[f"best_{arm}_surface"], dtype=float)
                for arm in ARM_STYLE if f"best_{arm}_surface" in arrays}

    excluded = ~retained
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), constrained_layout=True)

    # (a) time-averaged spectra over the whole band
    ax = axes[0, 0]
    ax.loglog(frequency, np.mean(target[heldout], axis=0), color=DARK, lw=1.0,
              label="injected (held-out mean)")
    for arm, surface in surfaces.items():
        colour, label = ARM_STYLE[arm]
        best = summary["best"][arm]
        ax.loglog(frequency, np.mean(surface[heldout], axis=0), color=colour, lw=1.0,
                  label=f"{label}, {best['frequency_knot_strategy']} x "
                        f"{best['knots_frequency']}")
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("coefficient variance")
    ax.set_title("(a) time-averaged surface")
    ax.legend(fontsize=8)

    # (b) zoom on a TDI null, the region the raw spline has to bend into
    ax = axes[0, 1]
    window = (frequency >= zoom_hz[0]) & (frequency <= zoom_hz[1])
    ax.semilogy(frequency[window], np.mean(target[heldout][:, window], axis=0),
                color=DARK, lw=1.2, label="injected")
    for arm, surface in surfaces.items():
        colour, _ = ARM_STYLE[arm]
        ax.semilogy(frequency[window], np.mean(surface[heldout][:, window], axis=0),
                    color=colour, lw=1.2)
    masked = window & excluded
    if np.any(masked):
        ax.fill_between(frequency[window], *ax.get_ylim(), where=excluded[window],
                        color=LIGHT_GREY, zorder=0, label="masked null corridor")
    ax.set_xlabel("frequency [Hz]")
    ax.set_title(f"(b) TDI null zoom, {zoom_hz[0]:.4g}-{zoom_hz[1]:.4g} Hz")
    ax.legend(fontsize=8)

    # (c) log ratio on retained channels
    ax = axes[1, 0]
    for arm, surface in surfaces.items():
        colour, label = ARM_STYLE[arm]
        ratio = np.log10(surface / target)[heldout][:, retained]
        ax.plot(frequency[retained], np.mean(ratio, axis=0), color=colour, lw=0.7,
                label=label)
    ax.axhline(0.0, color=GREY, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel(r"mean $\log_{10}(\hat S / S)$")
    ax.set_title("(c) bias on retained channels, held-out rows")
    ax.legend(fontsize=8)

    # (d) held-out error against basis size
    ax = axes[1, 1]
    rows = summary["rows"]
    strategies = list(dict.fromkeys(row["frequency_knot_strategy"] for row in rows))
    for arm in ARM_STYLE:
        colour, label = ARM_STYLE[arm]
        for strategy, marker in zip(strategies, ("o", "s", "^")):
            selected = sorted(
                (row for row in rows
                 if row["arm"] == arm and row["frequency_knot_strategy"] == strategy),
                key=lambda row: row["knots_frequency"])
            if not selected:
                continue
            ax.plot([row["knots_frequency"] for row in selected],
                    [row["log_rmse_retained"] for row in selected],
                    marker=marker, color=colour, lw=1.0, ms=4,
                    label=f"{label}, {strategy} knots")
    baseline = rows[0]["stationary_training_log_rmse_retained"]
    ax.axhline(baseline, color=GREY, lw=1.0, ls=":",
               label=f"stationary baseline ({baseline:.3f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("frequency knots")
    ax.set_ylabel("held-out log-RMSE, retained band")
    ax.set_title("(d) error against basis size")
    ax.legend(fontsize=7)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)
    return summary["best"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zoom-hz", type=float, nargs=2, default=(0.0570, 0.0630))
    args = parser.parse_args()
    print(json.dumps(make_figure(args.run_dir, args.output,
                                 zoom_hz=tuple(args.zoom_hz)), indent=2))
