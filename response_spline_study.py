"""Does dividing by the known response before splining actually help?

The M0 posterior in ``realistic_m0_study.py`` is a NUTS fit of a log-P-spline.
Its posterior *mean* surface is, to the accuracy that matters here, the
penalized-likelihood surface of the same basis, and the question asked in this
script is a property of the basis rather than of the sampler: given the same
knots and the same data, is the surface easier to describe as

    A. ``log S``                    ("raw")
    B. ``log T + log S/T``          ("normalized", ``T`` the known response)

So both arms are fitted here by maximum likelihood on the same tensor-product
B-spline basis, with no penalty and therefore no smoothing parameter that could
be tuned in favour of one arm.  Two things are measured for each arm:

*   **representability** -- the least-squares distance from the *injected*
    ``log`` surface to the span of the basis.  No data, no noise, no optimizer:
    a pure statement about what the basis can express.
*   **recovery** -- the maximum-likelihood fit to the actual WDM coefficient
    powers, scored with the same ``surface_metrics`` the posterior study uses,
    on the same held-out time rows and the same retained frequencies.

Both are reported for the physical surface: arm B multiplies the response back
before anything is scored, so the two columns are directly comparable.

The likelihood is the WDM working likelihood of the M0 model, one Gaussian
coefficient per cell,

    -2 log L = sum_cells [ log S + P / S ] + const,

which is convex in ``log S`` and hence in the spline coefficients, so L-BFGS on
the exact gradient finds the global optimum.  Nothing is coarse-grained in
frequency: the adaptive binning of the posterior study assumes ``S`` is constant
inside a bin, which is the assumption the raw arm violates near a null, and
leaving it out keeps that effect from being attributed to the basis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from realistic_m0_study import (
    FREQUENCY_KEEP,
    TIME_KEEP,
    hybrid_frequency_knots,
    regular_time_holdout,
    response_null_frequency_mask,
    surface_metrics,
)
from response_template import flattening_metrics, log_log_curvature

CHANNEL_NAMES = "AET"


def bspline_design(
    coordinate: np.ndarray, interior_knots: np.ndarray, degree: int = 3
) -> np.ndarray:
    """Dense clamped B-spline design matrix on ``coordinate``.

    ``interior_knots`` must lie strictly inside the coordinate range; the
    boundary knots are repeated ``degree + 1`` times, so the basis spans all
    polynomials of that degree and the fit never extrapolates.
    """

    x = np.asarray(coordinate, dtype=float)
    interior = np.asarray(interior_knots, dtype=float)
    lo, hi = float(x.min()), float(x.max())
    if interior.size and (interior.min() <= lo or interior.max() >= hi):
        raise ValueError("interior knots must lie strictly inside the coordinate range")
    knots = np.concatenate([
        np.full(degree + 1, lo), np.sort(interior), np.full(degree + 1, hi)
    ])
    return np.asarray(
        BSpline.design_matrix(np.clip(x, lo, hi), knots, degree, extrapolate=False).todense()
    )


def frequency_knots(
    frequency_hz: np.ndarray, n_knots: int, strategy: str, *,
    transition_hz: float = 1.0e-2, low_fraction: float = 0.5,
) -> np.ndarray:
    """Interior frequency knots for one of the study's knot strategies."""

    frequency = np.asarray(frequency_hz, dtype=float)
    if strategy == "log":
        return np.geomspace(frequency[0], frequency[-1], n_knots + 2)[1:-1]
    if strategy == "linear":
        return np.linspace(frequency[0], frequency[-1], n_knots + 2)[1:-1]
    if strategy == "hybrid":
        return hybrid_frequency_knots(
            frequency, n_knots, transition_hz=transition_hz, low_fraction=low_fraction
        )
    raise ValueError(f"unknown frequency knot strategy {strategy!r}")


def least_squares_log_surface(
    log_surface: np.ndarray, time_basis: np.ndarray, frequency_basis: np.ndarray
) -> np.ndarray:
    """Coefficients of the least-squares projection of a log surface on the basis.

    Separable normal equations: for a tensor-product basis the projector is the
    Kronecker product of the two one-dimensional projectors, so this costs two
    small solves instead of one ``(kt kf) x (kt kf)`` system.
    """

    time_projector = np.linalg.solve(
        time_basis.T @ time_basis, time_basis.T
    )
    frequency_projector = np.linalg.solve(
        frequency_basis.T @ frequency_basis, frequency_basis.T
    )
    return time_projector @ log_surface @ frequency_projector.T


def fit_maximum_likelihood(
    power: np.ndarray,
    time_basis: np.ndarray,
    frequency_basis: np.ndarray,
    *,
    log_offset: np.ndarray | float = 0.0,
    initial: np.ndarray | None = None,
    tolerance: float = 1.0e-8,
    max_iterations: int = 2000,
) -> tuple[np.ndarray, dict[str, float]]:
    """Maximize the WDM Gaussian likelihood over tensor-product spline coefficients.

    ``log_offset`` is the fixed, known part of the log surface: zero for the raw
    arm and ``log T`` for the normalized one.  Returns the coefficient matrix and
    a small convergence report.
    """

    observed = np.asarray(power, dtype=float)
    shape = (time_basis.shape[1], frequency_basis.shape[1])
    if initial is None:
        initial = np.zeros(shape)

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        weights = flat.reshape(shape)
        log_model = time_basis @ weights @ frequency_basis.T + log_offset
        # exp(-log_model) rather than 1/model: the surface spans many decades and
        # the reciprocal of a small model value is the term that dominates.
        whitened = observed * np.exp(-log_model)
        value = float(np.sum(log_model + whitened))
        residual = 1.0 - whitened
        gradient = time_basis.T @ residual @ frequency_basis
        return value, gradient.ravel()

    result = minimize(
        objective, initial.ravel(), jac=True, method="L-BFGS-B",
        options={"maxiter": max_iterations, "ftol": tolerance, "gtol": tolerance},
    )
    report = {
        "converged": bool(result.success),
        "iterations": int(result.nit),
        "objective": float(result.fun),
        "max_abs_gradient": float(np.max(np.abs(result.jac))),
    }
    return result.x.reshape(shape), report


def band_masks(frequency_hz: np.ndarray, retained: np.ndarray) -> dict[str, np.ndarray]:
    """The three frequency bands the M0 study reports, intersected with the mask."""

    frequency = np.asarray(frequency_hz, dtype=float)
    return {
        "low_frequency": retained & (frequency <= 3.0e-3),
        "mid_frequency": retained & (frequency > 3.0e-3) & (frequency < 2.0e-2),
        "high_frequency_non_null": retained & (frequency >= 2.0e-2),
        "retained": retained,
    }


def curvature_report(
    target: np.ndarray, template: np.ndarray, frequency_hz: np.ndarray,
    retained: np.ndarray,
) -> dict[str, float]:
    """Per-band log-log curvature of the injected surface, raw and normalized."""

    report: dict[str, float] = {}
    raw = log_log_curvature(target, frequency_hz)
    scaled = log_log_curvature(target / template, frequency_hz)
    for name, band in band_masks(frequency_hz, retained).items():
        if not np.any(band):
            continue
        for label, values in (("raw", raw), ("normalized", scaled)):
            report[f"curvature_median_{label}_{name}"] = float(np.median(values[:, band]))
            report[f"curvature_p99_{label}_{name}"] = float(
                np.percentile(values[:, band], 99))
    return report


def run(
    data_path: Path,
    output_dir: Path,
    *,
    channel: int = 0,
    knot_counts: tuple[int, ...] = (20, 40, 80, 160),
    knots_time: int = 8,
    strategies: tuple[str, ...] = ("log", "hybrid"),
    null_threshold: float = 0.9,
    null_minimum_frequency_hz: float = 2.0e-2,
    null_continuum_width: int = 1001,
    null_dilation_pixels: int = 16,
    holdout_stride: int = 5,
    hybrid_transition_hz: float = 1.0e-2,
    hybrid_low_fraction: float = 0.5,
) -> dict[str, object]:
    """Fit every (strategy, knot count) x (raw, normalized) combination and score it."""

    data = np.load(data_path)
    frequency = np.asarray(data["frequency_hz"], dtype=float)[FREQUENCY_KEEP]
    time_seconds = np.asarray(data["time_grid"], dtype=float)[TIME_KEEP]
    power = np.asarray(data["power"], dtype=float)[channel, TIME_KEEP, FREQUENCY_KEEP]
    noise_target = np.asarray(data["noise_target"], dtype=float)[
        channel, TIME_KEEP, FREQUENCY_KEEP]
    galactic_target = np.asarray(data["galactic_target"], dtype=float)[
        channel, TIME_KEEP, FREQUENCY_KEEP]
    target = noise_target + galactic_target
    if "response_template" not in data:
        raise ValueError("archive has no 'response_template'; see response_template.py")
    template = np.asarray(data["response_template"], dtype=float)[
        channel, TIME_KEEP, FREQUENCY_KEEP]

    excluded, minimum_response_ratio = response_null_frequency_mask(
        noise_target, frequency, relative_threshold=null_threshold,
        minimum_frequency_hz=null_minimum_frequency_hz,
        continuum_width=null_continuum_width, dilation_pixels=null_dilation_pixels,
    )
    retained = ~excluded
    training_time, evaluation_time = regular_time_holdout(power.shape[0], holdout_stride)
    time_coordinate = (time_seconds - time_seconds.min()) / (
        time_seconds.max() - time_seconds.min())

    time_basis_full = bspline_design(
        time_coordinate, np.linspace(0.0, 1.0, knots_time + 2)[1:-1])
    time_basis_training = time_basis_full[training_time]
    fit_power = power[training_time][:, retained]
    fit_frequency = frequency[retained]
    log_target = np.log(target)

    rows: list[dict[str, object]] = []
    # One fitted surface per arm is archived for the figure: the one that
    # actually minimizes held-out error, so the plot shows each arm at its best
    # rather than at a configuration chosen to flatter the other.
    best: dict[str, tuple[float, np.ndarray, dict[str, object]]] = {}
    for strategy in strategies:
        for n_knots in knot_counts:
            interior = frequency_knots(
                fit_frequency, n_knots, strategy,
                transition_hz=hybrid_transition_hz, low_fraction=hybrid_low_fraction)
            frequency_basis_fit = bspline_design(fit_frequency, interior)
            frequency_basis_full = bspline_design(frequency, interior)
            for arm in ("raw", "normalized"):
                offset_fit = (
                    0.0 if arm == "raw"
                    else np.log(template[training_time][:, retained]))
                offset_full = 0.0 if arm == "raw" else np.log(template)

                # Representability: project the injected log surface itself.
                projection_target = (
                    log_target if arm == "raw" else log_target - np.log(template))
                projected = (
                    time_basis_full
                    @ least_squares_log_surface(
                        projection_target[:, retained], time_basis_full,
                        frequency_basis_fit)
                    @ frequency_basis_full.T
                ) + offset_full

                # Start from the least-squares fit of the log periodogram *minus*
                # the offset, which is what the coefficients have to represent;
                # starting a normalized fit from the un-shifted log data would
                # begin sixteen e-folds away in the null corridors.
                start = least_squares_log_surface(
                    np.log(np.maximum(fit_power, np.finfo(float).tiny)) - offset_fit,
                    time_basis_training, frequency_basis_fit)
                weights, report = fit_maximum_likelihood(
                    fit_power, time_basis_training, frequency_basis_fit,
                    log_offset=offset_fit, initial=start,
                )
                fitted = np.exp(
                    time_basis_full @ weights @ frequency_basis_full.T + offset_full)

                metrics = surface_metrics(
                    fitted, target, power,
                    training_time=training_time, evaluation_time=evaluation_time,
                    retained_frequency=retained, frequency_hz=frequency,
                )
                row: dict[str, object] = {
                    "arm": arm,
                    "frequency_knot_strategy": strategy,
                    "knots_frequency": n_knots,
                    "knots_time": knots_time,
                    "n_coefficients": int(weights.size),
                    **report,
                }
                for name, band in band_masks(frequency, retained).items():
                    use = np.ones(power.shape[0], dtype=bool)[:, None] & band[None, :]
                    row[f"representability_log_rmse_{name}"] = float(np.sqrt(
                        np.mean((projected - log_target)[use] ** 2)))
                row.update({key: value for key, value in metrics.items()
                            if key.startswith(("log_rmse", "heldout", "low_frequency",
                                               "stationary"))})
                rows.append(row)
                score = float(metrics["log_rmse_retained"])
                if arm not in best or score < best[arm][0]:
                    best[arm] = (score, fitted, {
                        "arm": arm, "frequency_knot_strategy": strategy,
                        "knots_frequency": n_knots, "knots_time": knots_time,
                        "log_rmse_retained": score,
                    })
                print(json.dumps(row), flush=True)

    summary = {
        "data": str(data_path),
        "channel": CHANNEL_NAMES[channel],
        "n_time_rows": int(power.shape[0]),
        "n_frequency_channels": int(frequency.size),
        "n_retained_frequency": int(np.sum(retained)),
        "excluded_frequency_fraction": float(np.mean(excluded)),
        "n_evaluation_time": int(np.sum(evaluation_time)),
        "null_threshold": null_threshold,
        "null_dilation_pixels": null_dilation_pixels,
        "holdout_stride": holdout_stride,
        **{f"flattening_{key}": value for key, value in
           flattening_metrics(target, template, frequency).items()},
        **curvature_report(target, template, frequency, retained),
        "best": {arm: entry[2] for arm, entry in best.items()},
        "rows": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "response_spline_study.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        output_dir / "response_spline_arrays.npz",
        frequency_hz=frequency, time_seconds=time_seconds,
        retained_frequency=retained, minimum_response_ratio=minimum_response_ratio,
        training_time=training_time, evaluation_time=evaluation_time,
        response_template=template, target_surface=target, power=power,
        **{f"best_{arm}_surface": entry[1] for arm, entry in best.items()},
    )
    return summary


def print_table(summary: dict[str, object]) -> None:
    """Human-readable raw-vs-normalized comparison."""

    rows = summary["rows"]
    header = (f"{'basis':>16s} {'knots':>6s} | {'representability':>32s} | "
              f"{'held-out log-RMSE':>32s}")
    print("\n" + header)
    print(f"{'':>16s} {'':>6s} | {'low':>10s} {'high':>10s} {'all':>10s} | "
          f"{'low':>10s} {'high':>10s} {'all':>10s}")
    print("-" * len(header))
    for strategy in dict.fromkeys(row["frequency_knot_strategy"] for row in rows):
        for n_knots in dict.fromkeys(row["knots_frequency"] for row in rows):
            for arm in ("raw", "normalized"):
                match = [row for row in rows
                         if row["arm"] == arm
                         and row["frequency_knot_strategy"] == strategy
                         and row["knots_frequency"] == n_knots]
                if not match:
                    continue
                row = match[0]
                print(f"{strategy + '/' + arm:>16s} {n_knots:6d} | "
                      f"{row['representability_log_rmse_low_frequency']:10.4f} "
                      f"{row['representability_log_rmse_high_frequency_non_null']:10.4f} "
                      f"{row['representability_log_rmse_retained']:10.4f} | "
                      f"{row['log_rmse_low_frequency']:10.4f} "
                      f"{row['log_rmse_high_frequency_non_null']:10.4f} "
                      f"{row['log_rmse_retained']:10.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--channel", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--knot-counts", type=int, nargs="+", default=[20, 40, 80, 160])
    parser.add_argument("--knots-time", type=int, default=8)
    parser.add_argument("--strategies", nargs="+", default=["log", "hybrid"],
                        choices=("log", "linear", "hybrid"))
    parser.add_argument("--null-threshold", type=float, default=0.9)
    parser.add_argument("--null-minimum-frequency-hz", type=float, default=2.0e-2)
    parser.add_argument("--null-continuum-width", type=int, default=1001)
    parser.add_argument("--null-dilation-pixels", type=int, default=16)
    parser.add_argument("--holdout-stride", type=int, default=5)
    args = parser.parse_args()
    print_table(run(
        args.data, args.output_dir, channel=args.channel,
        knot_counts=tuple(args.knot_counts), knots_time=args.knots_time,
        strategies=tuple(args.strategies), null_threshold=args.null_threshold,
        null_minimum_frequency_hz=args.null_minimum_frequency_hz,
        null_continuum_width=args.null_continuum_width,
        null_dilation_pixels=args.null_dilation_pixels,
        holdout_stride=args.holdout_stride,
    ))
