"""Deterministic building blocks for the first Galactic-component pilot.

This module is deliberately inference-framework agnostic.  It implements the
M1 estimand from ``docs/INVESTIGATION_PLAN.md``:

    S_total(t, f) = exp(log_S_inst(f)) + S_gal,0(f) r(t)

The instrumental log spectrum can later be supplied by a P-spline.  Keeping
the additive combination here in ordinary NumPy arrays makes the units and
positivity contract testable before adding a NumPyro model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_GALACTIC_FIT_PARAMS: dict[str, tuple[float, float, float, float, float]] = {
    "0.5yr": (0.133, 243.0, 482.0, 917.0, 2.58e-3),
    "1yr": (0.171, 292.0, 1020.0, 1680.0, 2.15e-3),
    "2yr": (0.165, 299.0, 611.0, 1340.0, 1.73e-3),
    "4yr": (0.138, -221.0, 521.0, 1680.0, 1.13e-3),
}


@dataclass(frozen=True)
class HarmonicModulation:
    """Log-power Fourier coefficients for a positive, unit-mean envelope.

    ``time_cycles`` is time measured in annual cycles.  The coefficients are
    interpreted as ``h = sum_k (a_k cos(2 pi k t) + b_k sin(2 pi k t))`` and
    the returned power envelope is ``exp(h)`` normalized to discrete mean one.
    """

    cosine: np.ndarray
    sine: np.ndarray

    def __post_init__(self) -> None:
        cosine = np.asarray(self.cosine, dtype=float)
        sine = np.asarray(self.sine, dtype=float)
        if cosine.ndim != 1 or sine.ndim != 1 or cosine.shape != sine.shape:
            raise ValueError("cosine and sine must be one-dimensional arrays of equal length")
        if not np.all(np.isfinite(cosine)) or not np.all(np.isfinite(sine)):
            raise ValueError("harmonic coefficients must be finite")
        object.__setattr__(self, "cosine", cosine)
        object.__setattr__(self, "sine", sine)


def rcl_galactic_psd(
    freq_hz: np.ndarray,
    *,
    amplitude: float = 9e-45,
    tobs_key: str = "1yr",
) -> np.ndarray:
    """Robson--Cornish--Liu-style time-averaged Galactic PSD.

    The result has the same physical units as the input amplitude.  A later
    WDM pilot must multiply it by the measured per-frequency coefficient
    calibration before adding it to ``w_nm**2``.
    """

    if tobs_key not in _GALACTIC_FIT_PARAMS:
        raise ValueError(f"unknown tobs_key {tobs_key!r}: {sorted(_GALACTIC_FIT_PARAMS)}")
    if amplitude <= 0 or not np.isfinite(amplitude):
        raise ValueError("amplitude must be finite and positive")
    f = np.asarray(freq_hz, dtype=float)
    if f.ndim != 1 or np.any(~np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("freq_hz must be a finite, strictly positive 1-D array")
    alpha, beta, kappa, gamma, f_knee = _GALACTIC_FIT_PARAMS[tobs_key]
    out = amplitude * f ** (-7.0 / 3.0)
    out *= np.exp(-(f**alpha) + beta * f * np.sin(kappa * f))
    out *= 1.0 + np.tanh(gamma * (f_knee - f))
    return out


def harmonic_power_envelope(time_cycles: np.ndarray, modulation: HarmonicModulation) -> np.ndarray:
    """Evaluate a positive Fourier log-power envelope with discrete mean one."""

    t = np.asarray(time_cycles, dtype=float)
    if t.ndim != 1 or np.any(~np.isfinite(t)):
        raise ValueError("time_cycles must be a finite 1-D array")
    h = np.zeros_like(t)
    for k, (a_k, b_k) in enumerate(zip(modulation.cosine, modulation.sine), start=1):
        phase = 2.0 * np.pi * k * t
        h = h + a_k * np.cos(phase) + b_k * np.sin(phase)
    # Stable normalization even when a pilot deliberately explores large
    # harmonic coefficients.
    h_max = float(np.max(h)) if h.size else 0.0
    scaled = np.exp(h - h_max)
    return np.exp(h - (h_max + np.log(np.mean(scaled))))


def m1_total_variance(
    log_instrument_variance: np.ndarray,
    freq_hz: np.ndarray,
    time_cycles: np.ndarray,
    *,
    galactic_amplitude: float = 9e-45,
    tobs_key: str = "1yr",
    modulation: HarmonicModulation | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(instrument, galactic, total)`` variance surfaces.

    ``log_instrument_variance`` may be frequency-only ``(nf,)`` or already be
    a time-frequency surface ``(nt, nf)``.  The returned arrays are always
    ``(nt, nf)`` and must be in the same coefficient-variance units.
    """

    freq = np.asarray(freq_hz, dtype=float)
    time = np.asarray(time_cycles, dtype=float)
    log_inst = np.asarray(log_instrument_variance, dtype=float)
    if freq.ndim != 1 or time.ndim != 1 or log_inst.ndim not in (1, 2):
        raise ValueError("frequency/time must be 1-D and instrument variance must be 1-D or 2-D")
    if log_inst.shape[-1] != freq.size or (log_inst.ndim == 2 and log_inst.shape[0] != time.size):
        raise ValueError("instrument variance shape is incompatible with time/frequency grids")
    if np.any(~np.isfinite(log_inst)):
        raise ValueError("log instrument variance must be finite")
    instrument = np.exp(log_inst) if log_inst.ndim == 2 else np.exp(log_inst)[None, :]
    instrument = np.broadcast_to(instrument, (time.size, freq.size)).copy()
    if modulation is None:
        modulation = HarmonicModulation(np.zeros(0), np.zeros(0))
    envelope = harmonic_power_envelope(time, modulation)
    galactic = envelope[:, None] * rcl_galactic_psd(
        freq, amplitude=galactic_amplitude, tobs_key=tobs_key
    )[None, :]
    total = instrument + galactic
    return instrument, galactic, total


def power_whittle_log_likelihood(
    summed_power: np.ndarray,
    counts: np.ndarray,
    variance: np.ndarray,
) -> float:
    """Power/count Whittle log likelihood, omitting data-only constants."""

    power = np.asarray(summed_power, dtype=float)
    nu = np.asarray(counts, dtype=float)
    s = np.asarray(variance, dtype=float)
    if np.any(~np.isfinite(power)) or np.any(~np.isfinite(nu)) or np.any(~np.isfinite(s)):
        raise ValueError("power, counts, and variance must be finite")
    if np.any(power < 0) or np.any(nu <= 0) or np.any(s <= 0):
        raise ValueError("power must be non-negative; counts and variance must be positive")
    return float(-0.5 * np.sum(nu * np.log(s) + power / s))


__all__ = [
    "HarmonicModulation",
    "harmonic_power_envelope",
    "m1_total_variance",
    "power_whittle_log_likelihood",
    "rcl_galactic_psd",
]
