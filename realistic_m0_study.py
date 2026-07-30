"""Null-tolerant M0 experiments for the realistic LISA PSD surface.

This study is deliberately about the estimand of M0: the total, time-varying
coefficient variance.  It does not attempt to separate instrumental and
Galactic power.

The realistic response has narrow TDI transfer-function nulls that a smooth
log-P-spline cannot reproduce exactly.  For controlled simulation studies we
may exclude frequency corridors selected from the *known injected instrument
response*.  The resulting mask is an oracle diagnostic, not a production
data-quality mask.  It is saved with every result.

The script can also hold out regularly spaced WDM time rows.  Posterior
surfaces are reconstructed on the complete time/frequency grid, allowing a
direct comparison with both the injected surface and an oracle stationary
surface on time rows that did not enter the likelihood.

With ``--response-normalize`` (the default) the spline is not asked to describe
the surface itself.  The coefficient powers are divided by the known geometric
response ``T_c(t, f)`` of ``response_template.py``, the spline describes the
smooth remainder, and the fitted surface is multiplied back before any metric is
computed -- so every number below is still a statement about the physical
surface.  The response is the only part of the surface with cusps in it, and it
is known from the orbit file, so this removes six orders of magnitude of
log-log curvature above ``20 mHz`` from what the basis has to represent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, median_filter


TIME_KEEP = slice(2, -2)
FREQUENCY_KEEP = slice(4, -1)


def response_null_frequency_mask(
    noise_target: np.ndarray,
    frequency_hz: np.ndarray,
    *,
    relative_threshold: float,
    minimum_frequency_hz: float = 2.0e-2,
    continuum_width: int = 1001,
    dilation_pixels: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a union-over-time mask of deep response-null frequencies.

    ``noise_target`` is a positive ``(time, frequency)`` injected TDI-noise
    surface.  Each time row is divided by a broad running-median continuum in
    log variance.  A frequency is excluded when any time row falls below
    ``relative_threshold``.  The union follows null drift; binary dilation
    protects against WDM leakage and interpolation error.

    Returns ``(mask, minimum_response_ratio)``.  Setting the threshold to zero
    disables masking while retaining a well-defined response-ratio diagnostic.
    """

    noise = np.asarray(noise_target, dtype=float)
    frequency = np.asarray(frequency_hz, dtype=float)
    if noise.ndim != 2 or frequency.ndim != 1 or noise.shape[1] != frequency.size:
        raise ValueError("noise_target must be (time, frequency) on frequency_hz")
    if np.any(~np.isfinite(noise)) or np.any(noise <= 0):
        raise ValueError("noise_target must be finite and strictly positive")
    if not 0.0 <= relative_threshold < 1.0:
        raise ValueError("relative_threshold must lie in [0, 1)")
    if continuum_width < 3 or continuum_width % 2 == 0:
        raise ValueError("continuum_width must be an odd integer >= 3")
    if dilation_pixels < 0:
        raise ValueError("dilation_pixels must be non-negative")

    width = min(continuum_width, frequency.size if frequency.size % 2 else frequency.size - 1)
    # Process rows independently. A 2-D rank-filter call materializes a large
    # temporary buffer for year-long WDM grids and can exceed laptop memory.
    minimum_ratio = np.full(frequency.size, np.inf)
    for row in noise:
        continuum = np.exp(
            median_filter(np.log(row), size=width, mode="nearest")
        )
        minimum_ratio = np.minimum(minimum_ratio, row / continuum)
    mask = (frequency >= minimum_frequency_hz) & (minimum_ratio < relative_threshold)
    if dilation_pixels and np.any(mask):
        mask = binary_dilation(mask, iterations=dilation_pixels)
    return np.asarray(mask, dtype=bool), minimum_ratio


def regular_time_holdout(n_time: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Return complementary train/evaluation masks for a regular time holdout."""

    if n_time < 4:
        raise ValueError("at least four time rows are required")
    if stride < 0 or stride == 1:
        raise ValueError("holdout stride must be zero or >= 2")
    evaluation = np.zeros(n_time, dtype=bool)
    if stride:
        evaluation[np.arange(1, n_time - 1, stride)] = True
    training = ~evaluation
    # Preserve the coordinate endpoints so the spline never extrapolates.
    training[0] = training[-1] = True
    evaluation[0] = evaluation[-1] = False
    if not np.any(evaluation):
        evaluation = training.copy()
    return training, evaluation


def hybrid_frequency_knots(
    frequency_hz: np.ndarray,
    n_knots: int,
    *,
    transition_hz: float = 1.0e-2,
    low_fraction: float = 0.5,
) -> np.ndarray:
    """Allocate explicit log-low/linear-high interior frequency knots."""

    frequency = np.asarray(frequency_hz, dtype=float)
    if frequency.ndim != 1 or np.any(np.diff(frequency) <= 0):
        raise ValueError("frequency_hz must be a strictly increasing vector")
    if n_knots < 2:
        raise ValueError("hybrid allocation requires at least two knots")
    if not frequency[0] < transition_hz < frequency[-1]:
        raise ValueError("transition_hz must lie inside the frequency band")
    if not 0.0 < low_fraction < 1.0:
        raise ValueError("low_fraction must lie in (0, 1)")

    n_low = min(n_knots - 1, max(1, int(round(n_knots * low_fraction))))
    n_high = n_knots - n_low
    low = np.geomspace(frequency[0], transition_hz, n_low + 2)[1:-1]
    high = np.linspace(transition_hz, frequency[-1], n_high + 2)[1:-1]
    knots = np.concatenate((low, high))
    if knots.size != n_knots or np.any(np.diff(knots) <= 0):
        raise RuntimeError("hybrid knot construction failed")
    return knots


def response_normalizer(data, channel: int, data_path: Path | None = None) -> np.ndarray:
    """Known response template for one channel, on the study's trimmed grid.

    ``realistic_data.py`` archives it.  Archives generated before it did are
    upgraded with ``response_template.py --data ... --orbits ...``, which writes
    a ``response_template.npz`` sidecar beside the archive rather than rewriting
    it; that sidecar is picked up here, after checking that it was built on the
    same frequency grid.
    """

    source = data
    if "response_template" not in data:
        sidecar = None if data_path is None else data_path.with_name("response_template.npz")
        if sidecar is None or not sidecar.exists():
            raise ValueError(
                "archive has no 'response_template' and no response_template.npz "
                "sidecar beside it; regenerate with realistic_data.py, build a "
                "sidecar with response_template.py, or pass "
                "--no-response-normalize to fit the surface directly"
            )
        source = np.load(sidecar)
        if not np.allclose(np.asarray(source["frequency_hz"], dtype=float),
                           np.asarray(data["frequency_hz"], dtype=float)):
            raise ValueError(f"{sidecar} was built on a different frequency grid")
    template = np.asarray(source["response_template"], dtype=float)[
        channel, TIME_KEEP, FREQUENCY_KEEP
    ]
    if np.any(~np.isfinite(template)) or np.any(template <= 0):
        raise ValueError("response template must be finite and strictly positive")
    return template


def reconstruct_log_surface(
    fit: dict[str, object],
    time_coordinate: np.ndarray,
    frequency_hz: np.ndarray,
) -> np.ndarray:
    """Evaluate the posterior geometric-mean log surface on a requested grid."""

    from tv_pspline_psd.splines import evaluate_bspline_basis

    config = fit["config"]
    time_basis = evaluate_bspline_basis(
        time_coordinate, fit["knots_time"], degree=config.degree_time
    )
    frequency_basis = evaluate_bspline_basis(
        frequency_hz / np.max(fit["freq_grid"]),
        fit["knots_freq_unit"],
        degree=config.degree_freq,
    )
    return time_basis @ np.asarray(fit["W_mean"]) @ frequency_basis.T


def log_surface_quantiles(
    fit: dict[str, object],
    time_coordinate: np.ndarray,
    frequency_hz: np.ndarray,
    *,
    quantiles: tuple[float, float] = (0.05, 0.95),
    max_draws: int = 120,
    frequency_chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise posterior quantiles of ``log S`` on a requested grid.

    The mean surface says how close the estimate is; the interval says whether
    that closeness is what the posterior claimed.  Draws are evaluated in
    frequency chunks because the full ``(draw, time, frequency)`` array does not
    fit in memory on a year-long WDM grid, and thinned to ``max_draws`` because
    the quantiles of a smooth surface are stable long before the chains are.
    """

    from tv_pspline_psd.inference import reconstruct_eig_coeff_samples
    from tv_pspline_psd.splines import evaluate_bspline_basis

    config = fit["config"]
    eig = reconstruct_eig_coeff_samples(fit["samples"], fit["whitened"], config)
    stride = max(1, eig.shape[0] // max_draws)
    eig = eig[::stride]
    u_time = np.asarray(fit["whitened"]["U_time"])
    u_freq = np.asarray(fit["whitened"]["U_freq"])
    weights = np.einsum("ab,dbc,ec->dae", u_time, eig, u_freq)

    time_basis = evaluate_bspline_basis(
        time_coordinate, fit["knots_time"], degree=config.degree_time
    )
    scale = np.max(fit["freq_grid"])
    lower = np.empty((time_coordinate.size, frequency_hz.size), dtype=float)
    upper = np.empty_like(lower)
    for start in range(0, frequency_hz.size, frequency_chunk):
        block = slice(start, start + frequency_chunk)
        frequency_basis = evaluate_bspline_basis(
            frequency_hz[block] / scale, fit["knots_freq_unit"], degree=config.degree_freq
        )
        # Contract the frequency basis first: the naive single einsum over
        # (draw, time, frequency, knot, knot) is three orders of magnitude more
        # work than these two matmuls.
        partial = weights @ frequency_basis.T
        draws = np.einsum("ta,daf->dtf", time_basis, partial)
        lower[:, block], upper[:, block] = np.quantile(draws, quantiles, axis=0)
    return lower, upper


def truth_comparison_metrics(
    fitted_surface: np.ndarray,
    log_lower: np.ndarray,
    log_upper: np.ndarray,
    target_surface: np.ndarray,
    *,
    evaluation_time: np.ndarray,
    retained_frequency: np.ndarray,
    frequency_hz: np.ndarray,
) -> dict[str, float]:
    """Score the posterior surface against the exact injected surface.

    ``log_rmse_*`` already reports distance.  These add the two things distance
    alone cannot say: whether the error is a bias or scatter, and whether the
    posterior interval is wide enough to contain the truth as often as it claims.
    """

    log_fit = np.log(np.maximum(fitted_surface, np.finfo(float).tiny))
    log_target = np.log(np.maximum(target_surface, np.finfo(float).tiny))
    evaluation = np.asarray(evaluation_time, dtype=bool)
    retained = np.asarray(retained_frequency, dtype=bool)
    frequency = np.asarray(frequency_hz, dtype=float)
    bands = {
        "low_frequency": retained & (frequency <= 3.0e-3),
        "retained": retained,
        "high_frequency_non_null": retained & (frequency >= 2.0e-2),
    }

    metrics: dict[str, float] = {}
    for name, band in bands.items():
        use = evaluation[:, None] & band[None, :]
        if not np.any(use):
            continue
        error = (log_fit - log_target)[use]
        inside = (log_target >= log_lower) & (log_target <= log_upper)
        metrics[f"truth_log_bias_{name}"] = float(np.mean(error))
        metrics[f"truth_log_scatter_{name}"] = float(np.std(error))
        metrics[f"truth_coverage_90_{name}"] = float(np.mean(inside[use]))
        metrics[f"credible_width_90_{name}"] = float(np.mean((log_upper - log_lower)[use]))
    return metrics


def surface_metrics(
    fitted_surface: np.ndarray,
    target_surface: np.ndarray,
    observed_power: np.ndarray,
    *,
    training_time: np.ndarray,
    evaluation_time: np.ndarray,
    retained_frequency: np.ndarray,
    frequency_hz: np.ndarray,
) -> dict[str, float | int]:
    """Score recovery against truth and a stationary training-data baseline."""

    fitted = np.asarray(fitted_surface, dtype=float)
    target = np.asarray(target_surface, dtype=float)
    power = np.asarray(observed_power, dtype=float)
    if fitted.shape != target.shape or power.shape != target.shape:
        raise ValueError("fitted_surface, target_surface, and observed_power must match")

    evaluation = np.asarray(evaluation_time, dtype=bool)
    retained = np.asarray(retained_frequency, dtype=bool)
    frequency = np.asarray(frequency_hz, dtype=float)
    selection = evaluation[:, None] & retained[None, :]
    low_frequency = retained & (frequency <= 3.0e-3)
    high_frequency = retained & (frequency >= 2.0e-2)

    log_fit = np.log(np.maximum(fitted, np.finfo(float).tiny))
    log_target = np.log(np.maximum(target, np.finfo(float).tiny))

    def _log_rmse(freq_mask: np.ndarray) -> float:
        use = evaluation[:, None] & freq_mask[None, :]
        if not np.any(use):
            return float("nan")
        return float(np.sqrt(np.mean((log_fit[use] - log_target[use]) ** 2)))

    def _time_structure(freq_mask: np.ndarray) -> tuple[float, float, float]:
        if not np.any(freq_mask):
            return float("nan"), float("nan"), float("nan")
        truth = log_target[evaluation][:, freq_mask]
        estimate = log_fit[evaluation][:, freq_mask]
        truth = truth - np.mean(truth, axis=0, keepdims=True)
        estimate = estimate - np.mean(estimate, axis=0, keepdims=True)
        truth_flat = truth.ravel()
        estimate_flat = estimate.ravel()
        correlation = float(np.corrcoef(truth_flat, estimate_flat)[0, 1])
        rmse = float(np.sqrt(np.mean((estimate_flat - truth_flat) ** 2)))
        amplitude_ratio = float(
            np.sqrt(np.mean(estimate_flat**2)) / np.sqrt(np.mean(truth_flat**2))
        )
        return correlation, rmse, amplitude_ratio

    correlation, centered_rmse, amplitude_ratio = _time_structure(low_frequency)

    # Best stationary Gaussian variance estimated only from training powers.
    stationary = np.mean(power[training_time], axis=0)
    stationary_surface = np.broadcast_to(stationary[None, :], target.shape)
    log_stationary = np.log(np.maximum(stationary_surface, np.finfo(float).tiny))
    stationary_log_rmse = float(
        np.sqrt(np.mean((log_stationary[selection] - log_target[selection]) ** 2))
    )

    # Held-out Gaussian negative log likelihood, omitting the common 1/2 factor.
    # Report per retained cell so experiments with different masks compare.
    def _nll(surface: np.ndarray) -> float:
        values = np.log(surface) + power / surface
        return float(np.mean(values[selection]))

    fitted_nll = _nll(fitted)
    stationary_nll = _nll(stationary_surface)

    def _nll_improvement(freq_mask: np.ndarray) -> float:
        use = evaluation[:, None] & freq_mask[None, :]
        if not np.any(use):
            return float("nan")
        fitted_values = np.log(fitted) + power / fitted
        stationary_values = np.log(stationary_surface) + power / stationary_surface
        return float(np.mean(stationary_values[use]) - np.mean(fitted_values[use]))

    # Held-out whitening. A global fit consumes S as the weight on unseen
    # residuals, so mean(P/S) on withheld rows is the directly relevant check:
    # it must sit at 1 for the residuals to be correctly scaled. Reported
    # alongside the stationary baseline, which is biased wherever the
    # foreground actually varies.
    def _mean_z2(surface: np.ndarray, freq_mask: np.ndarray) -> float:
        use = evaluation[:, None] & freq_mask[None, :]
        if not np.any(use):
            return float("nan")
        return float(np.mean((power / surface)[use]))

    return {
        "n_training_time": int(np.sum(training_time)),
        "n_evaluation_time": int(np.sum(evaluation)),
        "n_retained_frequency": int(np.sum(retained)),
        "heldout_mean_z2_retained": _mean_z2(fitted, retained),
        "heldout_mean_z2_low_frequency": _mean_z2(fitted, low_frequency),
        "stationary_heldout_mean_z2_low_frequency": _mean_z2(
            stationary_surface, low_frequency),
        "log_rmse_retained": _log_rmse(retained),
        "log_rmse_low_frequency": _log_rmse(low_frequency),
        "log_rmse_high_frequency_non_null": _log_rmse(high_frequency),
        "stationary_training_log_rmse_retained": stationary_log_rmse,
        "low_frequency_centered_log_correlation": correlation,
        "low_frequency_centered_log_rmse": centered_rmse,
        "low_frequency_variation_amplitude_ratio": amplitude_ratio,
        "heldout_nll_per_cell": fitted_nll,
        "stationary_heldout_nll_per_cell": stationary_nll,
        "heldout_nll_improvement_per_cell": stationary_nll - fitted_nll,
        "heldout_nll_improvement_low_frequency": _nll_improvement(low_frequency),
        "heldout_nll_improvement_high_frequency_non_null": _nll_improvement(
            high_frequency
        ),
    }


def run(
    data_path: Path,
    output_dir: Path,
    *,
    channel: int = 0,
    seed: int = 20260729,
    n_warmup: int = 250,
    n_samples: int = 300,
    knots_time: int = 16,
    knots_frequency: int = 30,
    frequency_knot_strategy: str = "log",
    hybrid_transition_hz: float = 1.0e-2,
    hybrid_low_fraction: float = 0.5,
    null_threshold: float = 0.1,
    null_minimum_frequency_hz: float = 2.0e-2,
    null_continuum_width: int = 1001,
    null_dilation_pixels: int = 8,
    holdout_stride: int = 5,
    adaptive_max_log_range: float = 0.08,
    adaptive_max_bin: int = 128,
    response_normalize: bool = True,
) -> dict[str, object]:
    """Fit one controlled M0 experiment and persist predictions and metrics."""

    import jax

    jax.config.update("jax_enable_x64", True)

    from tv_pspline_psd.config import PSplineConfig
    from tv_pspline_psd.diagnostics import summarize_mcmc_diagnostics
    from tv_pspline_psd.inference import (
        adaptive_frequency_bin_starts,
        fit_log_pspline_surface,
    )

    data = np.load(data_path)
    frequency = np.asarray(data["frequency_hz"], dtype=float)[FREQUENCY_KEEP]
    time_seconds = np.asarray(data["time_grid"], dtype=float)[TIME_KEEP]
    power = np.asarray(data["power"], dtype=float)[channel, TIME_KEEP, FREQUENCY_KEEP]
    noise_target = np.asarray(data["noise_target"], dtype=float)[
        channel, TIME_KEEP, FREQUENCY_KEEP
    ]
    galactic_target = np.asarray(data["galactic_target"], dtype=float)[
        channel, TIME_KEEP, FREQUENCY_KEEP
    ]
    target = noise_target + galactic_target
    template = (
        response_normalizer(data, channel, data_path) if response_normalize else None
    )

    excluded_frequency, minimum_response_ratio = response_null_frequency_mask(
        noise_target,
        frequency,
        relative_threshold=null_threshold,
        minimum_frequency_hz=null_minimum_frequency_hz,
        continuum_width=null_continuum_width,
        dilation_pixels=null_dilation_pixels,
    )
    retained_frequency = ~excluded_frequency
    if np.sum(retained_frequency) < 16:
        raise ValueError("null mask leaves too few frequency channels")

    training_time, evaluation_time = regular_time_holdout(power.shape[0], holdout_stride)
    time_coordinate = (time_seconds - time_seconds.min()) / (
        time_seconds.max() - time_seconds.min()
    )

    # Everything the sampler sees is in units of the known response.  Both the
    # data and the surface that selects the frequency bins are divided by it, so
    # a bin's constant-variance assumption holds where the response varies fast;
    # the fitted surface is multiplied back below.
    fit_scale = 1.0 if template is None else template[training_time][:, retained_frequency]
    fit_power = power[training_time][:, retained_frequency] / fit_scale
    fit_target = target[training_time][:, retained_frequency] / fit_scale
    fit_frequency = frequency[retained_frequency]
    bin_starts = adaptive_frequency_bin_starts(
        np.log(np.maximum(fit_target, np.finfo(float).tiny)),
        max_log_range=adaptive_max_log_range,
        max_bin=adaptive_max_bin,
    )

    config = PSplineConfig(
        n_interior_knots_time=knots_time,
        n_interior_knots_freq=knots_frequency,
        freq_knot_strategy=(
            "linear" if frequency_knot_strategy == "hybrid"
            else frequency_knot_strategy
        ),
        centered=True,
        trim_time_bins=0,
        trim_low_freq_channels=0,
        trim_high_freq_channels=0,
        null_precision=2.5e-3,
        ridge_eps=2.5e-3,
    )
    explicit_frequency_knots = (
        hybrid_frequency_knots(
            fit_frequency,
            knots_frequency,
            transition_hz=hybrid_transition_hz,
            low_fraction=hybrid_low_fraction,
        )
        if frequency_knot_strategy == "hybrid"
        else None
    )
    fit = fit_log_pspline_surface(
        np.sqrt(fit_power)[None, :, :],
        time_coordinate[training_time],
        fit_frequency,
        config=config,
        interior_knots_freq=explicit_frequency_knots,
        n_warmup=n_warmup,
        n_samples=n_samples,
        num_chains=2,
        random_seed=seed,
        target_accept_prob=0.95,
        max_tree_depth=12,
        progress_bar=False,
        freq_bin_starts=bin_starts,
        binning_metadata={
            "selector": "injected_total_surface",
            "max_log_range": adaptive_max_log_range,
            "max_bin": adaptive_max_bin,
        },
    )
    # Undo the normalization: log T is a fixed offset on the log surface, so it
    # shifts the posterior mean and both quantiles by the same known amount.
    # Every metric below therefore scores the physical surface.
    log_offset = 0.0 if template is None else np.log(template)
    log_surface = reconstruct_log_surface(fit, time_coordinate, frequency) + log_offset
    fitted_surface = np.exp(log_surface)
    log_lower, log_upper = log_surface_quantiles(fit, time_coordinate, frequency)
    log_lower = log_lower + log_offset
    log_upper = log_upper + log_offset
    metrics = surface_metrics(
        fitted_surface,
        target,
        power,
        training_time=training_time,
        evaluation_time=evaluation_time,
        retained_frequency=retained_frequency,
        frequency_hz=frequency,
    )
    metrics.update(
        truth_comparison_metrics(
            fitted_surface,
            log_lower,
            log_upper,
            target,
            evaluation_time=evaluation_time,
            retained_frequency=retained_frequency,
            frequency_hz=frequency,
        )
    )
    diagnostics = summarize_mcmc_diagnostics(fit)
    metrics.update(
        {
            "channel": "AET"[channel],
            "seed": seed,
            "n_warmup": n_warmup,
            "n_samples": n_samples,
            "knots_time": knots_time,
            "knots_frequency": knots_frequency,
            "frequency_knot_strategy": frequency_knot_strategy,
            "hybrid_transition_hz": hybrid_transition_hz,
            "hybrid_low_fraction": hybrid_low_fraction,
            "null_threshold": null_threshold,
            "null_minimum_frequency_hz": null_minimum_frequency_hz,
            "null_continuum_width": null_continuum_width,
            "null_dilation_pixels": null_dilation_pixels,
            "excluded_frequency_count": int(np.sum(excluded_frequency)),
            "excluded_frequency_fraction": float(np.mean(excluded_frequency)),
            "holdout_stride": holdout_stride,
            "response_normalize": bool(response_normalize),
            "adaptive_frequency_bins": int(bin_starts.size),
            "nuts_runtime_seconds": float(fit["nuts_runtime_s"]),
            "divergences": diagnostics["divergences"],
            "phi_time_rhat": diagnostics["phi_time"]["r_hat"],
            "phi_frequency_rhat": diagnostics["phi_freq"]["r_hat"],
            "phi_time_ess": diagnostics["phi_time"]["n_eff"],
            "phi_frequency_ess": diagnostics["phi_freq"]["n_eff"],
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "surface_arrays.npz",
        frequency_hz=frequency,
        time_seconds=time_seconds,
        fitted_surface=fitted_surface,
        fitted_log_lower=log_lower,
        fitted_log_upper=log_upper,
        target_surface=target,
        power=power,
        noise_target=noise_target,
        galactic_target=galactic_target,
        excluded_frequency=excluded_frequency,
        minimum_response_ratio=minimum_response_ratio,
        training_time=training_time,
        evaluation_time=evaluation_time,
        retained_frequency=retained_frequency,
        response_template=np.ones_like(power) if template is None else template,
        bin_starts=bin_starts,
        knots_time_physical=fit["knots_time_physical"],
        knots_frequency_physical=fit["knots_freq_physical"],
    )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--channel", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--n-warmup", type=int, default=250)
    parser.add_argument("--n-samples", type=int, default=300)
    parser.add_argument("--knots-time", type=int, default=16)
    parser.add_argument("--knots-frequency", type=int, default=30)
    parser.add_argument(
        "--frequency-knot-strategy",
        choices=("log", "linear", "adaptive", "hybrid"),
        default="log",
    )
    parser.add_argument("--hybrid-transition-hz", type=float, default=1.0e-2)
    parser.add_argument("--hybrid-low-fraction", type=float, default=0.5)
    parser.add_argument("--null-threshold", type=float, default=0.1)
    parser.add_argument("--null-minimum-frequency-hz", type=float, default=2.0e-2)
    parser.add_argument("--null-continuum-width", type=int, default=1001)
    parser.add_argument("--null-dilation-pixels", type=int, default=8)
    parser.add_argument("--holdout-stride", type=int, default=5)
    parser.add_argument("--adaptive-max-log-range", type=float, default=0.08)
    parser.add_argument("--adaptive-max-bin", type=int, default=128)
    parser.add_argument("--response-normalize", dest="response_normalize",
                        action="store_true", default=True,
                        help="fit the surface in units of the known TDI response (default)")
    parser.add_argument("--no-response-normalize", dest="response_normalize",
                        action="store_false",
                        help="fit the surface directly, as before")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.data,
                args.output_dir,
                channel=args.channel,
                seed=args.seed,
                n_warmup=args.n_warmup,
                n_samples=args.n_samples,
                knots_time=args.knots_time,
                knots_frequency=args.knots_frequency,
                frequency_knot_strategy=args.frequency_knot_strategy,
                hybrid_transition_hz=args.hybrid_transition_hz,
                hybrid_low_fraction=args.hybrid_low_fraction,
                null_threshold=args.null_threshold,
                null_minimum_frequency_hz=args.null_minimum_frequency_hz,
                null_continuum_width=args.null_continuum_width,
                null_dilation_pixels=args.null_dilation_pixels,
                holdout_stride=args.holdout_stride,
                adaptive_max_log_range=args.adaptive_max_log_range,
                adaptive_max_bin=args.adaptive_max_bin,
                response_normalize=args.response_normalize,
            ),
            indent=2,
        )
    )
