"""Deterministic TDI response normalization for the time-frequency spline.

The observed variance in channel ``c`` is

    S_c(t, f) = N_c(t, f) + R_c(t, f) S_h(f),

and *both* terms carry the same geometric factor: the transfer function from the
six single-link measurements to the AET combination.  Its zeros are the deep
"nulls" at multiples of ``c / (4 L)``, they move as the arm lengths breathe, and
they are the only part of the surface with a dynamic range of ten decades.
Writing that factor as ``T_c(t, f)`` the surface separates as

    S_c(t, f) = T_c(t, f) * S_c~(t, f),

where ``S_c~`` is smooth.  On the one-year A-channel surface of
``results/realistic_1yr`` the dynamic range falls from ``3.1e13`` to ``7.5e6``
and the median log-log curvature above ``20 mHz`` -- the quantity a smooth
frequency basis has to pay for -- from ``230`` to ``2.3e-4``.  Below ``3 mHz``,
where the Galactic foreground lives and there are no nulls, it is unchanged
(``2.13`` against ``2.10``): the normalization is a high-frequency measure and
neither helps nor hurts the foreground band.

So a log-spline should model ``log S~ = log S - log T_c``, not ``log S``.  The
template is a *known* function: it needs the orbit file and nothing else -- no
noise amplitudes, no Galactic spectrum, no injected truth -- so dividing by it
is not an oracle step, unlike the response-null mask of
``realistic_m0_study.py``.  In the likelihood it is exactly a fixed offset on
the log surface, hence dividing the coefficient powers before the fit and
multiplying the fitted surface afterwards is the same model as adding
``log T_c`` to the spline.

The factorization is not exact: the total is
``|M_oms|^2 S_oms + |M_tm|^2 S_tm + R S_h``, and the OMS and test-mass transfer
matrices do *not* share their zeros -- the test-mass path carries an extra
single-link delay factor.  It works because the term that dominates wherever a
null is deep, above ``20 mHz``, is the OMS one, while the band where the
test-mass term dominates has no nulls in it, only a smooth power law.  So
``kind="oms"`` is the right choice and ``kind="tm"`` is not: on the same surface
the median curvature above ``20 mHz`` is ``2.2e-4`` with OMS and ``9.8`` with
test-mass, against ``230`` unnormalized.  ``kind`` exists to make that
measurable, not because the two are interchangeable.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

# lisaconstants warns about an astropy version mismatch on import; it does not
# affect the constants this module uses.
warnings.filterwarnings("ignore", category=UserWarning)

TRANSFER_KINDS = ("oms", "tm")


def _enable_double_precision() -> None:
    """Make JAX default to float64 before ``backgrounds`` builds any array.

    The transfer matrix entries cancel to nine decades inside a null, and the
    physical spectra they multiply are ~1e-42.  In JAX's default single precision
    the null cores come out as noise or as exact zeros, which silently makes the
    template useless where it matters most.  ``realistic_data.py`` sets the same
    flag; this covers the standalone CLI and any other importer.
    """

    import jax

    jax.config.update("jax_enable_x64", True)


def _transfer_function(kind: str):
    """Return the ``backgrounds`` AET transfer-matrix builder for ``kind``."""

    _enable_double_precision()
    from backgrounds import tdi as btdi

    if kind == "oms":
        return btdi.compute_aet_tf
    if kind == "tm":
        return btdi.compute_aet_tf_tm
    raise ValueError(f"unknown kind {kind!r}: {TRANSFER_KINDS}")


def tdi_response_power(
    frequency_hz: np.ndarray,
    times: np.ndarray,
    orbits_path: str | Path,
    *,
    kind: str = "oms",
    gen: str = "2.0",
    orbit_interp_order: int = 1,
    frequency_chunk: int = 4096,
) -> np.ndarray:
    """Mean single-link response power ``T_c(t, f)`` on a ``(time, frequency)`` grid.

    ``T_c = mean_j |M_cj|^2`` over the six links, with ``M`` the transfer matrix
    from single-link noises to AET.  Returns ``(n_time, n_frequency, 3)``.

    Use ``kind="oms"``; see the module docstring for why the test-mass transfer
    function is *not* an equivalent normalizer.

    The frequency axis is processed in chunks: the intermediate transfer matrix
    holds ``18`` complex entries per ``(time, frequency)`` pair, which is 1.8 GB
    for a year-long WDM grid at ``nt = 256``.

    ``orbit_interp_order`` defaults to the value ``backgrounds`` noise models
    use, so the null positions of the template agree with those of a surface
    simulated through the same models.
    """

    frequency = np.asarray(frequency_hz, dtype=float)
    time = np.atleast_1d(np.asarray(times, dtype=float))
    if frequency.ndim != 1 or frequency.size == 0 or np.any(~np.isfinite(frequency)):
        raise ValueError("frequency_hz must be a non-empty finite 1-D array")
    if time.ndim != 1 or time.size == 0 or np.any(~np.isfinite(time)):
        raise ValueError("times must be a non-empty finite 1-D array")
    if frequency_chunk < 1:
        raise ValueError("frequency_chunk must be positive")

    transfer = _transfer_function(kind)
    from backgrounds import noise as bnoise

    response = bnoise.Response(
        str(orbits_path), orbit_interp_order=orbit_interp_order
    )

    power = np.empty((time.size, frequency.size, 3), dtype=float)
    for start in range(0, frequency.size, frequency_chunk):
        block = slice(start, start + frequency_chunk)
        matrix = np.asarray(transfer(frequency[block], response.ltt, time, gen=gen))
        # (n_frequency, n_time, 3, 6) -> (n_time, n_frequency, 3)
        power[:, block, :] = np.mean(np.abs(matrix) ** 2, axis=-1).transpose(1, 0, 2)
    if np.any(~np.isfinite(power)) or np.any(power < 0):
        raise RuntimeError("TDI response power is not finite and non-negative")
    return power


def normalized_template(
    frequency_hz: np.ndarray,
    times: np.ndarray,
    orbits_path: str | Path,
    *,
    kind: str = "oms",
    gen: str = "2.0",
    orbit_interp_order: int = 1,
    frequency_chunk: int = 4096,
    floor_ratio: float = 1.0e-8,
) -> np.ndarray:
    """Response template as ``(3, n_time, n_frequency)`` with unit geometric mean.

    The overall scale of the template is degenerate with the spline intercept,
    so it is divided out per channel: the archived template is dimensionless and
    ``O(1)``, and normalizing does not change the model.

    ``floor_ratio`` clips the template from below at that fraction of its own
    channel maximum.  The zeros are true zeros of the geometry, and dividing by
    them would turn a null into an infinity in the scaled data; the clip keeps
    the null cores finite, which costs nothing because a coefficient sitting in
    a null core carries no information either way.
    """

    if not 0.0 < floor_ratio < 1.0:
        raise ValueError("floor_ratio must lie in (0, 1)")
    power = tdi_response_power(
        frequency_hz,
        times,
        orbits_path,
        kind=kind,
        gen=gen,
        orbit_interp_order=orbit_interp_order,
        frequency_chunk=frequency_chunk,
    )
    template = np.moveaxis(power, -1, 0)
    ceiling = np.max(template, axis=(1, 2), keepdims=True)
    if np.any(ceiling <= 0):
        raise RuntimeError("a channel has an identically zero response template")
    template = np.maximum(template, floor_ratio * ceiling)
    scale = np.exp(np.mean(np.log(template), axis=(1, 2), keepdims=True))
    return template / scale


def log_log_curvature(surface: np.ndarray, frequency_hz: np.ndarray) -> np.ndarray:
    """``|d^2 log S / d(log f)^2|`` per cell of a ``(time, frequency)`` surface.

    This is what a smooth frequency basis actually has to pay for.  Curvature in
    ``log f`` rather than a second difference in ``f`` is the right measure for
    two reasons: a power law -- which a log-knot spline reproduces exactly -- is
    free, and the value does not depend on the grid spacing, so a coarse probe
    grid and a year-long WDM grid give comparable numbers.
    """

    values = np.asarray(surface, dtype=float)
    frequency = np.asarray(frequency_hz, dtype=float)
    if values.ndim != 2 or values.shape[1] < 3:
        raise ValueError("surface must be (time, frequency) with at least 3 channels")
    if frequency.shape != values.shape[1:]:
        raise ValueError("frequency_hz must match the surface frequency axis")
    if np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("surface must be finite and strictly positive")
    if np.any(frequency <= 0):
        raise ValueError("frequency_hz must be strictly positive")
    log_f = np.log(frequency)
    log_s = np.log(values)
    slope = np.gradient(log_s, log_f, axis=1)
    return np.abs(np.gradient(slope, log_f, axis=1))


def flattening_metrics(
    surface: np.ndarray, template: np.ndarray, frequency_hz: np.ndarray
) -> dict[str, float]:
    """How much dividing by ``template`` flattens one ``(time, frequency)`` surface.

    The curvature summaries are a median and a 99th percentile rather than an
    RMS: an exact zero of the geometry sends the curvature of *both* surfaces to
    the clipping level in a handful of channels, and an RMS reports only those.
    """

    values = np.asarray(surface, dtype=float)
    scaled = values / np.asarray(template, dtype=float)
    raw_curvature = log_log_curvature(values, frequency_hz)
    scaled_curvature = log_log_curvature(scaled, frequency_hz)
    metrics = {
        "dynamic_range_raw": float(values.max() / values.min()),
        "dynamic_range_scaled": float(scaled.max() / scaled.min()),
    }
    metrics["dynamic_range_ratio"] = (
        metrics["dynamic_range_scaled"] / metrics["dynamic_range_raw"]
    )
    for label, quantile in (("median", 50.0), ("p99", 99.0)):
        raw = float(np.percentile(raw_curvature, quantile))
        scaled_value = float(np.percentile(scaled_curvature, quantile))
        metrics[f"log_curvature_{label}_raw"] = raw
        metrics[f"log_curvature_{label}_scaled"] = scaled_value
        metrics[f"log_curvature_{label}_ratio"] = scaled_value / raw if raw else float("nan")
    return metrics


def _sidecar(data_path: Path, output_path: Path | None) -> Path:
    return output_path or data_path.with_name("response_template.npz")


def add_to_archive(
    data_path: Path,
    orbits_path: Path,
    *,
    output_path: Path | None = None,
    kind: str = "oms",
    gen: str = "2.0",
    start_time: float | None = None,
) -> dict[str, object]:
    """Write a template sidecar for an archive that predates this module.

    ``realistic_data.py`` stores ``response_template`` itself.  Archives made
    before it did are upgraded here rather than regenerated: the template only
    needs the archive's WDM grid and the orbit file the archive was built with.
    The sidecar is written next to the archive and left for the caller to load;
    the archive itself is never rewritten.
    """

    data = np.load(data_path)
    frequency = np.asarray(data["frequency_hz"], dtype=float)
    time_grid = np.asarray(data["time_grid"], dtype=float)
    if start_time is None:
        if "start_time" not in data:
            raise ValueError(
                "archive has no 'start_time'; pass --start-time with the absolute "
                "orbit time of the first WDM row used when it was generated"
            )
        start_time = float(data["start_time"])
    template = normalized_template(
        frequency, start_time + time_grid, orbits_path, kind=kind, gen=gen
    )
    target = _sidecar(data_path, output_path)
    np.savez_compressed(
        target,
        response_template=template,
        frequency_hz=frequency,
        time_grid=time_grid,
        start_time=float(start_time),
        response_template_kind=kind,
        response_template_gen=gen,
    )
    summary: dict[str, object] = {
        "path": str(target),
        "kind": kind,
        "gen": gen,
        "start_time": float(start_time),
        "shape": list(template.shape),
    }
    if "noise_target" in data and "galactic_target" in data:
        total = (
            np.asarray(data["noise_target"], dtype=float)[0]
            + np.asarray(data["galactic_target"], dtype=float)[0]
        )
        summary.update(flattening_metrics(total, template[0], frequency))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="time_domain_arrays.npz to build the template for")
    parser.add_argument("--orbits", type=Path, required=True,
                        help="orbit file the archive was generated with")
    parser.add_argument("--output", type=Path, default=None,
                        help="sidecar path; defaults to response_template.npz "
                             "beside the archive")
    parser.add_argument("--kind", choices=TRANSFER_KINDS, default="oms")
    parser.add_argument("--gen", default="2.0")
    parser.add_argument("--start-time", type=float, default=None,
                        help="absolute orbit time of the first WDM time row")
    args = parser.parse_args()
    print(json.dumps(add_to_archive(
        args.data, args.orbits, output_path=args.output, kind=args.kind,
        gen=args.gen, start_time=args.start_time,
    ), indent=2))


if __name__ == "__main__":
    main()


__all__ = [
    "add_to_archive",
    "flattening_metrics",
    "log_log_curvature",
    "normalized_template",
    "tdi_response_power",
]
