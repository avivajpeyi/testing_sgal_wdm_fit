"""Realistic A/E/T simulation from the anisotropic LISA response.

This replaces the analytic separable foreground of ``time_domain_demo.py``.
The Galactic confusion term is built from a Milky Way density skymap pushed
through the true anisotropic TDI response on Keplerian orbits, so its annual
modulation is a consequence of the orbit and the sky distribution rather than a
tabulated envelope, and it differs per channel (T is very nearly a null).
Instrument noise comes from the analytic OMS and test-mass models through the
same TDI transfer functions.

The observed variance in channel ``c`` is

    S_c(t, f) = N_c(t, f) + R_c(t, f) * S_h(f),

with ``R_c`` the dimensionless response kernel diagonal, ``S_h`` the Galactic
strain spectrum, and ``N_c`` the instrument contribution.

Because ``S_c`` is genuinely non-separable in time and frequency, the series is
synthesized segment by segment with a square-root-Hann window at 50% overlap.
That window is exactly COLA in power (``sin^2 + cos^2 = 1``), so overlap-adding
independent coloured segments reproduces the intended local variance with no
empirical normalization.  ``metrics.json`` reports the measured realized/target
power ratio, which is the end-to-end check that it did.

The output archive uses the same schema as ``time_domain_demo.py``, so
``posterior_time_domain.py`` reads it unchanged.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from wdm_transform import TimeSeries

from response_template import flattening_metrics, normalized_template
from time_domain_demo import (
    CHANNELS,
    FREQUENCY_BAND,
    SECONDS_PER_YEAR,
    _colored_series,
)

# lisaconstants warns about an astropy version mismatch on import; it does not
# affect the constants this module uses.
warnings.filterwarnings("ignore", category=UserWarning)

import healpy as hp  # noqa: E402
import jax  # noqa: E402

# ``backgrounds`` builds the TDI kernels in JAX, whose default single precision
# underflows to zero on physical TDI spectra (~1e-42).  This must run before any
# JAX array is created, hence before importing the package itself.
jax.config.update("jax_enable_x64", True)

from backgrounds import StochasticBackgroundResponse, noise as bnoise, signal, tdi as btdi  # noqa: E402
from lisaorbits import KeplerianOrbits  # noqa: E402


def build_skymap(nside: int = 32, map_nside: int = 16, n_points: int = 400) -> np.ndarray:
    """Galactic amplitude skymap, normalized so the total power over the sky is 1.

    ``backgrounds`` takes an *amplitude* map while ``Galaxy.compute_map`` returns
    a power density, hence the square root.  Note ``lmin`` must stay strictly
    positive: the line-of-sight integral divides by the distance and returns an
    all-NaN map at ``lmin = 0``.
    """
    galaxy = signal.Galaxy(nside=nside)
    power = galaxy.compute_map(n_points=n_points, lmin=1.0e-3, lmax=20.0, xsun=-8.1, coord="C")
    if not np.all(np.isfinite(power)):
        raise RuntimeError("Galactic density map is not finite")
    # Coarse-grain in power, then renormalize; the response cost is linear in
    # the pixel count, so this dominates the runtime of the whole generator.
    coarse = hp.ud_grade(power, nside_out=map_nside, power=0)
    amplitude = np.sqrt(coarse / np.sum(coarse))
    return amplitude


def write_orbits(path: Path, end_time: float, orbits_dt: float = 100_000.0) -> Path:
    """Write a Keplerian orbit file covering ``[0, end_time]`` with margin.

    The light-travel-time interpolator raises rather than extrapolating, so the
    file has to cover the synthesis padding at both ends, not just the
    observation itself.
    """
    if path.exists():
        path.unlink()
    size = int(end_time // orbits_dt) + 4
    KeplerianOrbits(t_init=0).write(str(path), dt=orbits_dt, size=size, mode="w")
    #TODO: we need to change this to "OEMORbits"
    return path

"""
from lisaorbits import OEMOrbits
a_day = 24 * 3600 # s
a_year = 365.25 * a_day # s

orbits_t0 = 2073211130.8175
orbits_dt = 100000
# We use a 2 year orbit (to allow for margin)
orbits_size = int(2 * a_year // orbits_dt) + 1
orbits_path = os.path.join(BASEDIR, "orbits.h5")
orbits = OEMOrbits.from_included(
name="esa-trailing")
orbits.write(orbits_path, mode='w', dt=orbits_dt, size=orbits_size, t0=orbits_t0)
"""


def response_grids(skymap, orbits_path: Path, times: np.ndarray, *,
                   tobs_years: float, n_response_freq: int = 128,
                   n_noise_freq: int = 1024):
    """Galactic response and instrument noise diagonals on interpolation grids.

    The Galactic kernel needs a sky integral over every pixel, so it is computed
    on a coarse log-frequency grid; it is smooth, and the sharp part of the
    foreground lives in the analytic ``S_h(f)`` which is evaluated exactly on the
    fine grid later.  The instrument term needs no sky integral but does carry
    the oscillatory TDI nulls, so it gets a much denser grid.
    """
    f_low, f_high = FREQUENCY_BAND
    f_response = np.geomspace(f_low, f_high, n_response_freq)
    f_noise = np.geomspace(f_low, f_high, n_noise_freq)

    sgwb = StochasticBackgroundResponse(skymap, orbits=str(orbits_path))
    kernel = sgwb.compute_tdi_kernel(f_response, times, tdi_var="aet", gen="2.0")
    galactic_response = np.real(np.einsum("...ii->...i", kernel))

    oms = bnoise.AnalyticOMSNoiseModel(f_noise, times, str(orbits_path),
                                       tdi_tf_func=btdi.compute_aet_tf, gen="2.0")
    tm = bnoise.AnalyticTMNoiseModel(f_noise, times, str(orbits_path),
                                     tdi_tf_func=btdi.compute_aet_tf_tm, gen="2.0")
    noise_cov = oms.compute_covariances(0.0) + tm.compute_covariances(0.0)
    noise_diagonal = np.real(np.einsum("...ii->...i", noise_cov))

    strain = signal.Galaxy(nside=8, tobs_yrs=tobs_years).psd
    return f_response, galactic_response, f_noise, noise_diagonal, strain


def analytic_noise_diagonal(frequency_hz: np.ndarray, times: np.ndarray,
                            orbits_path: Path, *, gen: str = "2.0",
                            frequency_chunk: int = 2048) -> np.ndarray:
    """OMS + test-mass TDI noise diagonal evaluated *exactly* on ``frequency_hz``.

    Returns ``(n_time, n_frequency, 3)``.

    The interpolated path below samples the instrument term on 1024 log-spaced
    frequencies.  Near ``0.06 Hz`` those are ``4e-4 Hz`` apart while a TDI null is
    an order of magnitude narrower, so log-interpolation moves the null by up to
    half a grid step and flattens its bottom.  That is invisible in a broadband
    figure and fatal for anything that has to line a *known* null up with the
    injected one, so the exact evaluation is the default.  It costs one transfer
    matrix per frequency chunk and no sky integral.
    """
    frequency = np.asarray(frequency_hz, dtype=float)
    time = np.atleast_1d(np.asarray(times, dtype=float))
    clamped = np.clip(frequency, *FREQUENCY_BAND)
    diagonal = np.empty((time.size, frequency.size, 3), dtype=float)
    for start in range(0, frequency.size, frequency_chunk):
        block = slice(start, start + frequency_chunk)
        oms = bnoise.AnalyticOMSNoiseModel(clamped[block], time, str(orbits_path),
                                           tdi_tf_func=btdi.compute_aet_tf, gen=gen)
        tm = bnoise.AnalyticTMNoiseModel(clamped[block], time, str(orbits_path),
                                        tdi_tf_func=btdi.compute_aet_tf_tm, gen=gen)
        covariance = oms.compute_covariances(0.0) + tm.compute_covariances(0.0)
        # (n_frequency, n_time, 3) -> (n_time, n_frequency, 3)
        diagonal[:, block, :] = np.real(
            np.einsum("...ii->...i", covariance)
        ).transpose(1, 0, 2)
    if np.any(~np.isfinite(diagonal)) or np.any(diagonal <= 0):
        raise RuntimeError("analytic noise diagonal is not finite and positive")
    return diagonal


def _log_interpolator(frequency: np.ndarray, times: np.ndarray, values: np.ndarray):
    """Interpolate a positive ``(nf, nt, 3)`` array in log-frequency and time."""
    floor = np.maximum(values, 1.0e-300)
    return RegularGridInterpolator(
        (np.log(frequency), times), np.log(floor),
        bounds_error=False, fill_value=None,
    )


def _evaluate(interpolator, frequency: np.ndarray, time: float) -> np.ndarray:
    """Evaluate an interpolator at one time on a frequency grid, clamped in band."""
    clamped = np.clip(frequency, *FREQUENCY_BAND)
    points = np.stack([np.log(clamped), np.full(clamped.size, time)], axis=-1)
    return np.exp(interpolator(points))


def synthesize(segment_psd, n_samples: int, hop: int, dt: float,
               rng: np.random.Generator) -> np.ndarray:
    """Overlap-add a non-stationary Gaussian series from local spectra.

    ``segment_psd(index, frequency)`` returns the one-sided PSD for the segment
    centred on ``index``.  The square-root-Hann window at 50% overlap satisfies
    ``sum_k w^2 = 1``, so the realized local variance is the target with no
    fudge factor.
    """
    length = 2 * hop
    window = np.sin(np.pi * (np.arange(length) + 0.5) / length)
    frequency = np.fft.rfftfreq(length, dt)
    # Pad by one hop at each end so the first and last samples are covered by a
    # full window pair rather than a partial one.
    series = np.zeros(n_samples + 2 * hop, dtype=float)
    n_segments = (n_samples + hop - 1) // hop + 1
    for index in range(n_segments):
        psd = segment_psd(index, frequency)
        series[index * hop: index * hop + length] += window * _colored_series(psd, rng, dt)
    return series[hop: hop + n_samples]


def run_demo(output_dir: Path, *, seed: int = 20260729, years: float = 1.0,
             dt: float = 5.0, nt: int = 256, map_nside: int = 16,
             n_response_times: int = 65, segment_pixels: int = 4,
             noise_frequency_mode: str = "exact") -> dict:
    rng = np.random.default_rng(seed)
    if noise_frequency_mode not in ("exact", "interp"):
        raise ValueError("noise_frequency_mode must be 'exact' or 'interp'")

    # Reuse the WDM sizing rule of the analytic generator: nt and nf = n/nt both
    # even.  The synthesis hop is a whole number of WDM time pixels: the
    # overlap-add smooths the spectrum with a kernel of width 1/(2 hop dt), so a
    # one-pixel hop would smooth by exactly the WDM channel width and bias steep
    # spectra by a few percent.  Four pixels puts the kernel well inside a
    # channel while keeping the synthesis time resolution far finer than the
    # monthly timescale on which the response actually moves.
    if nt % segment_pixels:
        raise ValueError("nt must be divisible by segment_pixels")
    nf = int(years * SECONDS_PER_YEAR / (dt * nt)) // 2 * 2
    n = nt * nf
    hop = segment_pixels * nf
    duration = n * dt
    # Segment k is centred on output sample k*hop, and the synthesis pads by one
    # hop at each end, so the observation starts one hop into the orbit file.
    start_time = hop * dt + 1.0e4

    skymap = build_skymap(map_nside=map_nside)
    orbits_path = output_dir / "keplerian_orbits.h5"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_orbits(orbits_path, start_time + duration + hop * dt)

    # Response sample times must span the padded synthesis window.
    response_times = np.linspace(start_time - hop * dt, start_time + duration + hop * dt,
                                 n_response_times)
    f_response, galactic_response, f_noise, noise_diagonal, strain = response_grids(
        skymap, orbits_path, response_times, tobs_years=max(years, 0.25))

    galactic_interp = _log_interpolator(f_response, response_times, galactic_response)
    noise_interp = _log_interpolator(f_noise, response_times, noise_diagonal)

    def segment_time(index: int) -> float:
        return start_time + index * hop * dt

    # Instrument noise on the synthesis grid.  In exact mode every segment's
    # spectrum is evaluated analytically at its own time, which also fixes the
    # null positions in time; the interpolated mode is kept to reproduce older
    # archives.
    n_segments = (n + hop - 1) // hop + 1
    segment_frequency = np.fft.rfftfreq(2 * hop, dt)
    segment_times = np.array([segment_time(index) for index in range(n_segments)])
    if noise_frequency_mode == "exact":
        segment_noise = analytic_noise_diagonal(
            segment_frequency, segment_times, orbits_path)
    else:
        segment_noise = np.stack([
            _evaluate(noise_interp, segment_frequency, t) for t in segment_times])

    def noise_at(frequency, time, channel):
        """Instrument diagonal at one time, on an arbitrary frequency grid."""
        if noise_frequency_mode == "exact":
            return analytic_noise_diagonal(frequency, [time], orbits_path)[0, :, channel]
        return _evaluate(noise_interp, frequency, time)[:, channel]

    def _galactic_raw(frequency, time, channel):
        response = _evaluate(galactic_interp, frequency, time)[:, channel]
        # S_h is analytic and carries the sharp confusion knee, so it is applied
        # on the fine grid rather than interpolated.
        spectrum = np.zeros_like(frequency)
        positive = frequency > 0
        spectrum[positive] = strain(frequency[positive])
        return response * spectrum

    # Physical TDI spectra are ~1e-40, and the downstream inference guards its
    # logarithms with an absolute 1e-30 floor, which would clamp the entire
    # surface flat.  Normalize to O(1) here and record the factor so physical
    # units stay recoverable, matching the convention of the analytic generator.
    probe_frequency = np.geomspace(*FREQUENCY_BAND, 512)
    probe_total = np.concatenate([
        _galactic_raw(probe_frequency, t, c) + noise_at(probe_frequency, t, c)
        for t in response_times[::8] for c in range(len(CHANNELS))
    ])
    psd_scale = float(np.median(probe_total[probe_total > 0]))

    def galactic_psd_at(index, frequency, channel):
        return _galactic_raw(frequency, segment_time(index), channel) / psd_scale

    def noise_psd_at(index, frequency, channel):
        if frequency.shape != segment_frequency.shape:
            raise ValueError("synthesis frequency grid does not match the cached one")
        return segment_noise[index, :, channel] / psd_scale

    noise_series = np.stack([
        synthesize(lambda i, f, c=c: noise_psd_at(i, f, c), n, hop, dt, rng)
        for c in range(len(CHANNELS))
    ])
    galactic_series = np.stack([
        synthesize(lambda i, f, c=c: galactic_psd_at(i, f, c), n, hop, dt, rng)
        for c in range(len(CHANNELS))
    ])

    wdm = TimeSeries(noise_series + galactic_series, dt).to_wdm(nt=nt)
    frequency_grid = np.asarray(wdm.freq_grid)
    time_grid = np.asarray(wdm.time_grid)
    keep = (frequency_grid >= FREQUENCY_BAND[0]) & (frequency_grid <= FREQUENCY_BAND[1])
    coefficients = np.asarray(wdm.coeffs)[:, :, keep]
    del wdm
    noise_coefficients = np.asarray(TimeSeries(noise_series, dt).to_wdm(nt=nt).coeffs)[:, :, keep]
    galactic_coefficients = np.asarray(TimeSeries(galactic_series, dt).to_wdm(nt=nt).coeffs)[:, :, keep]
    del noise_series, galactic_series

    frequency_grid = frequency_grid[keep]
    # The calibration enters as 1/calibration, so a noisy estimate is biased
    # high by Jensen: one white channel gives only nt samples per frequency and
    # a bias of about 2/nt (6% at nt=32, 0.8% at nt=256).  Accumulate enough
    # realizations to push that below a few parts in a thousand.
    n_calibration = max(1, -(-1024 // nt))
    accumulator = np.zeros(int(keep.sum()), dtype=float)
    for _ in range(n_calibration):
        white = TimeSeries(rng.standard_normal((1, n)), dt).to_wdm(nt=nt)
        accumulator += np.sum(np.asarray(white.coeffs)[:, :, keep] ** 2, axis=(0, 1))
        del white
    calibration = accumulator / (n_calibration * nt)

    power = coefficients**2 / calibration[None, None, :]
    del coefficients
    noise_power = noise_coefficients**2 / calibration[None, None, :]
    galactic_power = galactic_coefficients**2 / calibration[None, None, :]

    # Target surfaces on the WDM grid, for the archive and for the closure check.
    psd_to_power = 1.0 / (2.0 * dt)
    # ``time_grid`` is relative to the start of the series; the response was
    # sampled on absolute orbit time.
    absolute_time = start_time + time_grid
    galactic_target = np.stack([
        np.stack([_galactic_raw(frequency_grid, t, c) for t in absolute_time])
        for c in range(len(CHANNELS))
    ]) * (psd_to_power / psd_scale)
    if noise_frequency_mode == "exact":
        noise_target = np.moveaxis(
            analytic_noise_diagonal(frequency_grid, absolute_time, orbits_path), -1, 0
        ) * (psd_to_power / psd_scale)
    else:
        noise_target = np.stack([
            np.stack([_evaluate(noise_interp, frequency_grid, t)[:, c] for t in absolute_time])
            for c in range(len(CHANNELS))
        ]) * (psd_to_power / psd_scale)

    # Known geometric response factor on the same grid.  It is built from the
    # orbit file alone, so a fit may divide by it without using injected truth;
    # see ``response_template.py``.
    response_template = normalized_template(
        frequency_grid, absolute_time, orbits_path, kind="oms", gen="2.0"
    )
    flattening = flattening_metrics(
        noise_target[0] + galactic_target[0], response_template[0], frequency_grid
    )

    # The synthesis is validated where the component dominates and the WDM
    # transform is clean: interior time rows, and frequencies away from the band
    # edges.  A ratio far from 1 means the overlap-add is mis-normalized.
    # This must be a mean, not a median: a single realization's coefficient
    # power is chi-squared_1 about the target, whose median is 0.4549 of its
    # mean, so a median here reads as a spurious factor of two.
    interior = slice(2, -2)
    band = (frequency_grid > 3.0e-4) & (frequency_grid < 5.0e-3)
    measured_galactic = float(np.mean(
        galactic_power[0, interior][:, band] / galactic_target[0, interior][:, band]))
    # For the instrument the check has to avoid the TDI nulls.  A segment is
    # only ``2 * segment_pixels`` WDM time pixels long, so the synthesis cannot
    # resolve a notch six decades deep and a few channels wide: inside a null
    # core the realized power sits far above the target, and including those
    # channels turns this closure check into a null-depth measurement.  Keep the
    # channels where the known response is within a factor of two of its own
    # median above 20 mHz.
    template_high = response_template[0][:, frequency_grid > 2.0e-2]
    null_free = np.min(response_template[0], axis=0) > 0.5 * np.median(template_high)
    band_noise = (frequency_grid > 2.0e-2) & null_free
    measured_noise = float(np.mean(
        noise_power[0, interior][:, band_noise] / noise_target[0, interior][:, band_noise]))

    # Scalar references kept only so the adaptive-binning pilot in
    # posterior_time_domain.py has the fields it expects.
    instrument_reference = np.mean(noise_target[0], axis=0) / psd_to_power
    galactic_reference = np.mean(galactic_target[0], axis=0) / psd_to_power
    low = frequency_grid <= 3.0e-3
    envelope = np.mean(galactic_target[0][:, low], axis=1)
    envelope = envelope / np.mean(envelope)

    np.savez(
        output_dir / "time_domain_arrays.npz",
        power=power, calibration=calibration,
        noise_power=noise_power, galactic_power=galactic_power,
        galactic_target=galactic_target, noise_target=noise_target,
        response_template=response_template,
        response_template_kind="oms", response_template_gen="2.0",
        frequency_hz=frequency_grid, time_grid=time_grid, start_time=start_time,
        modulation=envelope, instrument_psd=instrument_reference,
        galactic_psd=galactic_reference,
        noise_scales=np.ones(len(CHANNELS)),
        dt=dt, nt=nt, n_samples=n, years=years, psd_scale=psd_scale,
        psd_to_power=psd_to_power, tobs_key=f"{years:g}yr",
        map_nside=map_nside,
    )
    metrics = {
        "generator": "realistic_data",
        "seed": seed, "n_samples": n, "dt_seconds": dt, "wdm_nt": nt,
        "years": years, "duration_years": duration / SECONDS_PER_YEAR,
        "time_pixel_days": duration / nt / 86400.0,
        "map_nside": map_nside, "n_sky_pixels": int(skymap.size),
        "n_response_times": n_response_times,
        "segment_pixels": segment_pixels,
        "noise_frequency_mode": noise_frequency_mode,
        "n_calibration_realizations": n_calibration,
        "n_channels": len(CHANNELS), "n_frequency_bins": int(frequency_grid.size),
        "n_time_bins": int(time_grid.size),
        "frequency_min_hz": float(frequency_grid.min()),
        "frequency_max_hz": float(frequency_grid.max()),
        "psd_to_power": psd_to_power,
        "psd_scale": psd_scale,
        "synthesis_galactic_ratio": measured_galactic,
        "synthesis_noise_ratio": measured_noise,
        "synthesis_noise_check_channels": int(np.sum(band_noise)),
        "galactic_modulation_range": float(envelope.max() / envelope.min()),
        "galactic_over_noise_peak": float(np.max(
            np.mean(galactic_target[0], axis=0) / np.mean(noise_target[0], axis=0))),
        "t_channel_galactic_fraction": float(
            np.mean(galactic_target[2]) / np.mean(galactic_target[0])),
        **{f"response_{key}": value for key, value in flattening.items()},
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "realistic_1yr")
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--years", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=5.0)
    parser.add_argument("--nt", type=int, default=256)
    parser.add_argument("--map-nside", type=int, default=16,
                        help="skymap resolution; response cost is linear in pixel count")
    parser.add_argument("--n-response-times", type=int, default=65)
    parser.add_argument("--segment-pixels", type=int, default=4,
                        help="synthesis hop in WDM time pixels; larger reduces spectral leakage")
    parser.add_argument("--noise-frequency-mode", choices=("exact", "interp"),
                        default="exact",
                        help="evaluate the instrument diagonal analytically on every "
                             "grid, or log-interpolate it as older archives did")
    args = parser.parse_args()
    print(json.dumps(run_demo(args.output_dir, seed=args.seed, years=args.years,
                              dt=args.dt, nt=args.nt, map_nside=args.map_nside,
                              n_response_times=args.n_response_times,
                              segment_pixels=args.segment_pixels,
                              noise_frequency_mode=args.noise_frequency_mode), indent=2))
