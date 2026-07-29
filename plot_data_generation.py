"""Intermediate stages of the anisotropic data generation.

``realistic_data.py`` turns a Milky Way density map into a non-stationary A/E/T
series through several stages, and only the last one is visible in the dataset
figure.  These two figures expose the stages in between, so the annual
modulation and the TDI nulls in the final surface can be traced back to the
response that produced them.

Stage figure 1 -- the response: the amplitude skymap that is integrated over,
the resulting Galactic response diagonal ``R_c(f, t)``, and its time dependence,
which is where the annual modulation comes from.

Stage figure 2 -- the spectra: the Galactic strain PSD ``S_h(f)``, the
instrument diagonal ``N_c(f)`` carrying the TDI transfer nulls, the local target
``S_c(t, f) = N_c + R_c S_h`` at several times, and the overlap-add window that
realizes it.

The response is the expensive part, so it is cached in an ``npz`` beside the
figures and reused on subsequent runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import healpy as hp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from realistic_data import build_skymap, response_grids, write_orbits  # noqa: E402
from time_domain_demo import CHANNELS, SECONDS_PER_YEAR  # noqa: E402

COLORS = {"A": "#2C6EAA", "E": "#D17A22", "T": "#1B9E77"}
DARK = "#262626"
CACHE = "data_generation_stages.npz"


def compute_stages(output_dir: Path, *, map_nside: int = 16, n_times: int = 41,
                   years: float = 1.0) -> dict:
    """Response and noise diagonals on a one-year grid, cached to ``npz``."""
    cache = output_dir / CACHE
    if cache.exists():
        return dict(np.load(cache))

    output_dir.mkdir(parents=True, exist_ok=True)
    skymap = build_skymap(map_nside=map_nside)
    start = 1.0e4
    duration = years * SECONDS_PER_YEAR
    orbits = write_orbits(output_dir / "stage_orbits.h5", start + duration + 1.0e6)
    times = np.linspace(start, start + duration, n_times)
    f_response, galactic_response, f_noise, noise_diagonal, strain = response_grids(
        skymap, orbits, times, tobs_years=years)

    stages = {
        "skymap": skymap,
        "times": times - start,
        "f_response": f_response,
        "galactic_response": galactic_response,
        "f_noise": f_noise,
        "noise_diagonal": noise_diagonal,
        "strain_psd": strain(f_noise),
    }
    np.savez(cache, **stages)
    return stages


def _decorate(ax, *, xlabel="Frequency [Hz]", ylabel=None, title=None):
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=0.25, lw=0.5)


def make_response_figure(stages: dict, output: Path) -> None:
    skymap = stages["skymap"]
    times = stages["times"] / 86400.0
    frequency = stages["f_response"]
    response = stages["galactic_response"]  # (nf, nt, 3)

    fig = plt.figure(figsize=(12.5, 8.0))
    hp.mollview(skymap, fig=fig.number, sub=(2, 2, 1), cmap="viridis", coord=["C"],
                title=f"Galactic amplitude skymap, nside {hp.npix2nside(skymap.size)}"
                      " (equatorial)",
                unit="amplitude", cbar=True)

    ax = fig.add_subplot(2, 2, 2)
    for index, channel in enumerate(CHANNELS):
        # A and E have almost equal response magnitude, so E is dashed to stay
        # visible underneath A.
        ax.loglog(frequency, np.abs(response[:, 0, index]), color=COLORS[channel],
                  lw=1.6, ls="--" if channel == "E" else "-", label=channel)
    _decorate(ax, ylabel=r"$R_c(f, t_0)$",
              title="Anisotropic TDI response diagonal")
    ax.legend(fontsize=9)

    ax = fig.add_subplot(2, 2, 3)
    # The frequency dependence spans six decades and is already in the panel
    # above; dividing it out is what exposes the time structure.
    surface = np.abs(response[:, :, 0])
    surface = (surface / surface.mean(axis=1, keepdims=True)).T
    mesh = ax.pcolormesh(frequency, times, surface, shading="nearest", cmap="magma",
                         vmin=0.4, vmax=1.6)
    ax.set_xscale("log")
    _decorate(ax, ylabel="Time [days]",
              title=r"$R_A(f, t)\,/\,\langle R_A(f)\rangle_t$ over one year")
    fig.colorbar(mesh, ax=ax, label="modulation")

    ax = fig.add_subplot(2, 2, 4)
    bin_index = int(np.argmin(np.abs(frequency - 1.0e-3)))
    for index, channel in enumerate(CHANNELS):
        curve = np.abs(response[bin_index, :, index])
        ax.plot(times, curve / curve.mean(), color=COLORS[channel], lw=1.6, label=channel)
    ax.axhline(1.0, color=DARK, ls=":", lw=1.0)
    _decorate(ax, xlabel="Time [days]", ylabel=r"$R_c(t)\,/\,\langle R_c\rangle$",
              title=f"Annual modulation at {frequency[bin_index]*1e3:.2f} mHz")
    ax.legend(fontsize=9)

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_spectrum_figure(stages: dict, output: Path, *, segment_pixels: int = 4) -> None:
    f_noise = stages["f_noise"]
    noise = stages["noise_diagonal"]  # (nf, nt, 3)
    strain = stages["strain_psd"]
    f_response = stages["f_response"]
    response = stages["galactic_response"]
    times = stages["times"] / 86400.0

    # R_c is smooth in log-frequency; S_h is analytic and carries the knee, which
    # is why the generator interpolates the former and evaluates the latter.
    def galactic_on(index: int, channel: int) -> np.ndarray:
        interpolated = np.exp(np.interp(np.log(f_noise), np.log(f_response),
                                        np.log(np.abs(response[:, index, channel]))))
        return interpolated * strain

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))

    ax = axes[0, 0]
    ax.loglog(f_noise, strain, color=DARK, lw=1.6)
    # The tanh factor underflows above ~0.02 Hz; the decades below that are noise.
    ax.set_ylim(strain.max() * 1e-10, strain.max() * 3)
    _decorate(ax, ylabel=r"$S_h(f)$ [1/Hz]",
              title="Galactic strain PSD, one-year residual foreground")

    ax = axes[0, 1]
    for channel_index, channel in enumerate(CHANNELS):
        ax.loglog(f_noise, np.abs(noise[:, 0, channel_index]), color=COLORS[channel],
                  lw=1.4, ls="--" if channel == "E" else "-", label=channel)
    _decorate(ax, ylabel=r"$N_c(f, t_0)$",
              title="Instrument diagonal: OMS + test mass through TDI")
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    ax.loglog(f_noise, np.abs(noise[:, 0, 0]), color=DARK, lw=1.2, ls="--",
              label="instrument $N_A$")
    picks = [0, noise.shape[1] // 4, noise.shape[1] // 2]
    shades = ["#8FB8DA", "#2C6EAA", "#12395C"]
    for shade, index in zip(shades, picks):
        ax.loglog(f_noise, np.abs(noise[:, index, 0]) + galactic_on(index, 0),
                  color=shade, lw=1.5, label=f"total, day {times[index]:.0f}")
    _decorate(ax, ylabel=r"$S_A(t, f)$",
              title="Local target spectrum, $N_A + R_A S_h$")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    hop = 64
    length = 2 * hop
    window = np.sin(np.pi * (np.arange(length) + 0.5) / length)
    total = np.zeros(4 * hop)
    for start in range(0, 3 * hop, hop):
        ax.plot(np.arange(start, start + length), window**2, color="#8FB8DA", lw=1.2)
        total[start: start + length] += window**2
    ax.plot(np.arange(total.size), total, color=DARK, lw=1.8, label=r"$\sum_k w^2 = 1$")
    ax.set_ylim(0, 1.25)
    _decorate(ax, xlabel=f"Sample (schematic hop; the generator uses {segment_pixels}"
                         " WDM pixels)",
              ylabel=r"$w^2$",
              title="Overlap-add is exactly COLA in power")
    ax.legend(fontsize=9)

    fig.suptitle("Stage 2: local spectra are overlap-added into a non-stationary series",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "diagnostics")
    parser.add_argument("--map-nside", type=int, default=16)
    parser.add_argument("--n-times", type=int, default=41)
    args = parser.parse_args()
    stages = compute_stages(args.output_dir, map_nside=args.map_nside, n_times=args.n_times)
    make_response_figure(stages, args.output_dir / "generation_stage_response.png")
    make_spectrum_figure(stages, args.output_dir / "generation_stage_spectra.png")
    print(f"wrote figures to {args.output_dir}")
