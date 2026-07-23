"""Standalone M1 demonstration: P-spline instrument + parametric Galaxy.

The demo imports the spline basis/penalty and published LISA spectral and
modulation curves from the main ``tv_pspline_psd`` package, but performs a
small coefficient-domain maximum-penalized-likelihood fit locally.  This is an
identifiability pilot, not posterior inference.

Run from the workspace root with the project environment::

    PYTHONPATH=wdm_psd wdm_psd/.venv/bin/python sgal_fit/demo_m1.py

Outputs are written to ``sgal_fit/results/m1_demo`` by default.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from tv_pspline_psd.datasets.lisa_tdi import (
    digman_cornish_power_modulation,
    lisa_galactic_confusion_psd,
    lisa_instrument_psd,
)
from tv_pspline_psd.splines import (
    create_bspline_basis,
    create_difference_penalty_matrix,
)


@dataclass(frozen=True)
class FitResult:
    theta: np.ndarray
    log_galactic_scale: float
    objective: float
    success: bool
    message: str


@dataclass(frozen=True)
class M0FitResult:
    """Agnostic tensor-product log-P-spline fit to the total variance only."""

    weights: np.ndarray
    objective: float
    success: bool
    message: str


def _objective_and_gradient(
    params: np.ndarray,
    power: np.ndarray,
    basis: np.ndarray,
    penalty: np.ndarray,
    galactic_shape: np.ndarray,
    modulation: np.ndarray,
    smoothing: float,
) -> tuple[float, np.ndarray]:
    theta = params[:-1]
    log_scale = params[-1]
    instrument = np.exp(basis @ theta)
    galactic = np.exp(log_scale) * modulation[:, None] * galactic_shape[None, :]
    total = instrument[None, :] + galactic

    objective = 0.5 * np.sum(np.log(total) + power / total)
    objective += 0.5 * smoothing * theta @ penalty @ theta

    d_obj_d_total = 0.5 * (1.0 / total - power / total**2)
    grad_theta = basis.T @ np.sum(d_obj_d_total * instrument[None, :], axis=0)
    grad_theta += smoothing * penalty @ theta
    grad_log_scale = np.sum(d_obj_d_total * galactic)
    return float(objective), np.r_[grad_theta, grad_log_scale]


def fit_m1(
    power: np.ndarray,
    basis: np.ndarray,
    penalty: np.ndarray,
    galactic_shape: np.ndarray,
    modulation: np.ndarray,
    *,
    smoothing: float,
    initial_log_scales: tuple[float, ...] = (-2.0, 0.0, 1.0),
) -> FitResult:
    """Fit the stationary instrument spline and one Galactic scale."""

    mean_power = np.maximum(np.mean(power, axis=0), np.finfo(float).tiny)
    theta0, *_ = np.linalg.lstsq(basis, np.log(mean_power), rcond=None)
    best = None
    for log_scale0 in initial_log_scales:
        x0 = np.r_[theta0, log_scale0]
        result = minimize(
            _objective_and_gradient,
            x0,
            args=(power, basis, penalty, galactic_shape, modulation, smoothing),
            method="L-BFGS-B",
            jac=True,
            bounds=[(None, None)] * basis.shape[1] + [(-8.0, 4.0)],
            options={"maxiter": 2500, "ftol": 1e-10, "gtol": 1e-6},
        )
        if best is None or result.fun < best.fun:
            best = result
    assert best is not None
    return FitResult(
        theta=np.asarray(best.x[:-1]),
        log_galactic_scale=float(best.x[-1]),
        objective=float(best.fun),
        success=bool(best.success),
        message=str(best.message),
    )


def _m0_objective_and_gradient(
    flat_weights: np.ndarray,
    power: np.ndarray,
    basis_time: np.ndarray,
    basis_freq: np.ndarray,
    penalty_time: np.ndarray,
    penalty_freq: np.ndarray,
    smoothing_time: float,
    smoothing_freq: float,
) -> tuple[float, np.ndarray]:
    """Penalized Whittle objective for the agnostic M0 total surface."""
    weights = flat_weights.reshape(basis_time.shape[1], basis_freq.shape[1])
    log_total = basis_time @ weights @ basis_freq.T
    total = np.exp(log_total)
    objective = 0.5 * np.sum(log_total + power / total)
    objective += 0.5 * smoothing_time * np.sum(weights * (penalty_time @ weights))
    objective += 0.5 * smoothing_freq * np.sum(weights * (weights @ penalty_freq))
    d_obj_d_log_total = 0.5 * (1.0 - power / total)
    gradient = basis_time.T @ d_obj_d_log_total @ basis_freq
    gradient += smoothing_time * penalty_time @ weights
    gradient += smoothing_freq * weights @ penalty_freq
    return float(objective), gradient.ravel()


def fit_m0(
    power: np.ndarray,
    basis_time: np.ndarray,
    basis_freq: np.ndarray,
    penalty_time: np.ndarray,
    penalty_freq: np.ndarray,
    *,
    smoothing_time: float = 2.0,
    smoothing_freq: float = 2.0,
) -> M0FitResult:
    """Fit the current agnostic tensor-product P-spline total-surface model."""
    mean_power = np.maximum(np.mean(power, axis=0), np.finfo(float).tiny)
    theta_freq, *_ = np.linalg.lstsq(basis_freq, np.log(mean_power), rcond=None)
    initial = np.repeat(theta_freq[None, :], basis_time.shape[1], axis=0).ravel()
    result = minimize(
        _m0_objective_and_gradient,
        initial,
        args=(
            power, basis_time, basis_freq, penalty_time, penalty_freq,
            smoothing_time, smoothing_freq,
        ),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 3000, "ftol": 1e-10, "gtol": 1e-6},
    )
    return M0FitResult(
        weights=np.asarray(result.x).reshape(basis_time.shape[1], basis_freq.shape[1]),
        objective=float(result.fun), success=bool(result.success), message=str(result.message),
    )


def _m0_surface(fit: M0FitResult, basis_time: np.ndarray, basis_freq: np.ndarray) -> np.ndarray:
    return np.exp(basis_time @ fit.weights @ basis_freq.T)


def profile_galactic_scale(
    power: np.ndarray,
    basis: np.ndarray,
    penalty: np.ndarray,
    galactic_shape: np.ndarray,
    modulation: np.ndarray,
    scales: np.ndarray,
    *,
    smoothing: float,
) -> np.ndarray:
    """Profile the penalized objective over Galactic amplitude."""

    theta, *_ = np.linalg.lstsq(
        basis, np.log(np.maximum(np.mean(power, axis=0), np.finfo(float).tiny)), rcond=None
    )
    values = []
    for scale in scales:
        log_scale = float(np.log(scale))

        def objective_theta(candidate):
            value, gradient = _objective_and_gradient(
                np.r_[candidate, log_scale], power, basis, penalty,
                galactic_shape, modulation, smoothing,
            )
            return value, gradient[:-1]

        result = minimize(
            objective_theta,
            theta,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 600, "ftol": 1e-10, "gtol": 1e-7},
        )
        theta = np.asarray(result.x)
        values.append(float(result.fun))
    values = np.asarray(values)
    return values - np.min(values)


def _surface_from_fit(
    fit: FitResult,
    basis: np.ndarray,
    galactic_shape: np.ndarray,
    modulation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    instrument = np.exp(basis @ fit.theta)
    galactic = np.exp(fit.log_galactic_scale) * modulation[:, None] * galactic_shape[None, :]
    return instrument, galactic, instrument[None, :] + galactic


def run_demo(
    output_dir: Path,
    *,
    seed: int = 20260723,
    n_ensemble: int = 16,
) -> dict[str, float | bool | str]:
    rng = np.random.default_rng(seed)
    nt, nf = 96, 96
    time_cycles = (np.arange(nt) + 0.5) / nt
    freq_hz = np.geomspace(1.0e-4, 1.0e-1, nf)
    x_freq = (np.log(freq_hz) - np.log(freq_hz[0])) / np.log(freq_hz[-1] / freq_hz[0])

    basis, _ = create_bspline_basis(x_freq, n_interior_knots=18, degree=3)
    penalty = create_difference_penalty_matrix(basis.shape[1], diff_order=2)
    basis_time, _ = create_bspline_basis(time_cycles, n_interior_knots=14, degree=3)
    penalty_time = create_difference_penalty_matrix(basis_time.shape[1], diff_order=2)

    # Use the main package's physical curves, then move both into a shared,
    # dimensionless coefficient-variance scale.  Projecting the instrument
    # truth into the same spline basis keeps this first experiment matched.
    inst_physical = lisa_instrument_psd(freq_hz)
    gal_physical = lisa_galactic_confusion_psd(freq_hz, tobs_key="1yr")
    normalization = float(np.median(inst_physical + gal_physical))
    theta_truth, *_ = np.linalg.lstsq(basis, np.log(inst_physical / normalization), rcond=None)
    instrument_truth = np.exp(basis @ theta_truth)
    galactic_shape = gal_physical / normalization
    # The orbital modulation is treated as known and shared by all A/E/T
    # channels in this deliberately simplified working model.
    modulation_truth = digman_cornish_power_modulation(
        time_cycles, channel="A", tobs_key="1yr", n_year_cycles=1.0
    )
    modulation_truth /= np.mean(modulation_truth)

    total_truth = instrument_truth[None, :] + modulation_truth[:, None] * galactic_shape[None, :]
    standard_normal = rng.standard_normal((nt, nf))
    coefficients = np.sqrt(total_truth) * standard_normal
    power = coefficients**2

    smoothing = 2.0
    fit_modulated = fit_m1(
        power, basis, penalty, galactic_shape, modulation_truth, smoothing=smoothing
    )
    fit_stationary = fit_m1(
        power, basis, penalty, galactic_shape, np.ones(nt), smoothing=smoothing
    )
    inst_fit, gal_fit, total_fit = _surface_from_fit(
        fit_modulated, basis, galactic_shape, modulation_truth
    )
    _, _, stationary_total = _surface_from_fit(
        fit_stationary, basis, galactic_shape, np.ones(nt)
    )
    fit_m0_result = fit_m0(
        power, basis_time, basis, penalty_time, penalty,
        smoothing_time=40.0, smoothing_freq=40.0,
    )
    m0_total = _m0_surface(fit_m0_result, basis_time, basis)

    # Identifiability control: reuse the same Gaussian draw, but remove the
    # annual modulation.  A flexible frequency spline can then trade stationary
    # Galactic power against stationary instrument power much more freely.
    unmodulated_truth = instrument_truth[None, :] + galactic_shape[None, :]
    unmodulated_power = (np.sqrt(unmodulated_truth) * standard_normal) ** 2
    profile_scales = np.geomspace(0.08, 2.5, 35)
    profile_modulated = profile_galactic_scale(
        power, basis, penalty, galactic_shape, modulation_truth,
        profile_scales, smoothing=smoothing,
    )
    profile_unmodulated = profile_galactic_scale(
        unmodulated_power, basis, penalty, galactic_shape, np.ones(nt),
        profile_scales, smoothing=smoothing,
    )

    gal_scale = float(np.exp(fit_modulated.log_galactic_scale))
    stationary_gal_scale = float(np.exp(fit_stationary.log_galactic_scale))
    z2 = power / total_fit
    instrument_fraction = instrument_truth / np.mean(total_truth, axis=0)
    instrument_visible = instrument_fraction >= 0.1
    metrics: dict[str, float | bool | str] = {
        "seed": seed,
        "nt": nt,
        "nf": nf,
        "true_galactic_scale": 1.0,
        "recovered_galactic_scale": gal_scale,
        "stationary_model_galactic_scale": stationary_gal_scale,
        "instrument_log_rmse": float(np.sqrt(np.mean((np.log(inst_fit) - np.log(instrument_truth)) ** 2))),
        "instrument_log_rmse_where_fraction_ge_0.1": float(
            np.sqrt(np.mean((np.log(inst_fit[instrument_visible]) - np.log(instrument_truth[instrument_visible])) ** 2))
        ),
        "total_log_rmse": float(np.sqrt(np.mean((np.log(total_fit) - np.log(total_truth)) ** 2))),
        "m0_total_log_rmse": float(np.sqrt(np.mean((np.log(m0_total) - np.log(total_truth)) ** 2))),
        "whitened_mean_square": float(np.mean(z2)),
        "m0_whitened_mean_square": float(np.mean(power / m0_total)),
        "modulated_objective": fit_modulated.objective,
        "stationary_objective": fit_stationary.objective,
        "delta_objective_stationary_minus_modulated": fit_stationary.objective - fit_modulated.objective,
        "modulated_fit_success": fit_modulated.success,
        "stationary_fit_success": fit_stationary.success,
        "modulated_fit_message": fit_modulated.message,
        "stationary_fit_message": fit_stationary.message,
        "m0_fit_success": fit_m0_result.success,
        "m0_fit_message": fit_m0_result.message,
    }

    ensemble_scale = []
    ensemble_stationary_scale = []
    ensemble_delta_objective = []
    ensemble_instrument_rmse = []
    ensemble_total_rmse = []
    ensemble_m0_total_rmse = []
    for index in range(n_ensemble):
        draw = np.random.default_rng(seed + 1000 + index).standard_normal((nt, nf))
        draw_power = (np.sqrt(total_truth) * draw) ** 2
        draw_modulated = fit_m1(
            draw_power, basis, penalty, galactic_shape, modulation_truth, smoothing=smoothing
        )
        draw_stationary = fit_m1(
            draw_power, basis, penalty, galactic_shape, np.ones(nt), smoothing=smoothing
        )
        draw_m0 = fit_m0(
            draw_power, basis_time, basis, penalty_time, penalty,
            smoothing_time=40.0, smoothing_freq=40.0,
        )
        draw_inst, _, draw_total = _surface_from_fit(
            draw_modulated, basis, galactic_shape, modulation_truth
        )
        ensemble_scale.append(np.exp(draw_modulated.log_galactic_scale))
        ensemble_stationary_scale.append(np.exp(draw_stationary.log_galactic_scale))
        ensemble_delta_objective.append(draw_stationary.objective - draw_modulated.objective)
        ensemble_instrument_rmse.append(
            np.sqrt(np.mean((np.log(draw_inst) - np.log(instrument_truth)) ** 2))
        )
        ensemble_total_rmse.append(
            np.sqrt(np.mean((np.log(draw_total) - np.log(total_truth)) ** 2))
        )
        ensemble_m0_total_rmse.append(
            np.sqrt(np.mean((np.log(_m0_surface(draw_m0, basis_time, basis)) - np.log(total_truth)) ** 2))
        )
    ensemble_scale = np.asarray(ensemble_scale)
    ensemble_stationary_scale = np.asarray(ensemble_stationary_scale)
    ensemble_delta_objective = np.asarray(ensemble_delta_objective)
    ensemble_instrument_rmse = np.asarray(ensemble_instrument_rmse)
    ensemble_total_rmse = np.asarray(ensemble_total_rmse)
    ensemble_m0_total_rmse = np.asarray(ensemble_m0_total_rmse)
    metrics.update(
        {
            "ensemble_size": n_ensemble,
            "ensemble_galactic_scale_mean": float(np.mean(ensemble_scale)),
            "ensemble_galactic_scale_sd": float(np.std(ensemble_scale, ddof=1)),
            "ensemble_galactic_scale_min": float(np.min(ensemble_scale)),
            "ensemble_galactic_scale_max": float(np.max(ensemble_scale)),
            "ensemble_stationary_scale_mean": float(np.mean(ensemble_stationary_scale)),
            "ensemble_delta_objective_mean": float(np.mean(ensemble_delta_objective)),
            "ensemble_instrument_log_rmse_mean": float(np.mean(ensemble_instrument_rmse)),
            "ensemble_total_log_rmse_mean": float(np.mean(ensemble_total_rmse)),
            "ensemble_m0_total_log_rmse_mean": float(np.mean(ensemble_m0_total_rmse)),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(
        output_dir / "demo_arrays.npz",
        time_cycles=time_cycles,
        freq_hz=freq_hz,
        coefficients=coefficients,
        power=power,
        instrument_truth=instrument_truth,
        galactic_truth=modulation_truth[:, None] * galactic_shape[None, :],
        total_truth=total_truth,
        instrument_fit=inst_fit,
        galactic_fit=gal_fit,
        total_fit=total_fit,
        m0_total=m0_total,
        stationary_total=stationary_total,
        profile_scales=profile_scales,
        profile_modulated=profile_modulated,
        profile_unmodulated=profile_unmodulated,
        ensemble_scale=ensemble_scale,
        ensemble_stationary_scale=ensemble_stationary_scale,
        ensemble_delta_objective=ensemble_delta_objective,
        ensemble_instrument_rmse=ensemble_instrument_rmse,
        ensemble_total_rmse=ensemble_total_rmse,
        ensemble_m0_total_rmse=ensemble_m0_total_rmse,
    )

    ref_index = int(np.argmax(np.mean(gal_fit, axis=0) / instrument_truth))
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2), constrained_layout=True)
    ax = axes[0, 0]
    ax.loglog(freq_hz, instrument_truth, color="black", ls="--", label="instrument truth")
    ax.loglog(freq_hz, inst_fit, color="tab:blue", label="instrument fit")
    ax.loglog(freq_hz, np.mean(modulation_truth[:, None] * galactic_shape[None, :], axis=0),
              color="tab:orange", ls="--", label="Galaxy truth (mean)")
    ax.loglog(freq_hz, np.mean(gal_fit, axis=0), color="tab:red", label="Galaxy fit (mean)")
    ax.set(xlabel="frequency [Hz]", ylabel="coefficient variance", title="Recovered components")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(time_cycles, total_truth[:, ref_index], color="black", lw=2, label="total truth")
    ax.plot(time_cycles, total_fit[:, ref_index], color="tab:blue", label="M1 fit")
    ax.plot(time_cycles, m0_total[:, ref_index], color="tab:green", label="M0 total fit")
    ax.plot(time_cycles, stationary_total[:, ref_index], color="tab:red", label="stationary Galaxy model")
    ax.set(xlabel="time [yr]", ylabel="coefficient variance",
           title=f"Annual structure at {1e3 * freq_hz[ref_index]:.2f} mHz")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.semilogx(profile_scales, profile_modulated, color="tab:blue", label="annual modulation present")
    ax.semilogx(profile_scales, profile_unmodulated, color="tab:gray", label="stationary control")
    ax.axvline(1.0, color="black", ls="--", label="injected scale")
    ax.axhline(0.5, color="0.7", ls=":")
    ax.set(xlabel="fixed Galactic scale", ylabel=r"profile $\Delta$ objective",
           title="Amplitude identifiability")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    time_z2 = np.mean(z2, axis=1)
    ax.plot(time_cycles, time_z2, color="tab:blue", label=r"mean $w^2/S_{\rm M1}$")
    ax.axhline(1.0, color="black", ls="--")
    ax.set(xlabel="time [yr]", ylabel="mean whitened power", title="Predictive calibration")
    ax.legend(fontsize=8)

    fig.suptitle("M1 Galactic foreground separation: coefficient-domain pilot")
    fig.savefig(output_dir / "m1_demo.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)
    axes[0].hist(ensemble_scale, bins=min(10, n_ensemble), color="tab:blue", alpha=0.75,
                 label="modulated M1")
    axes[0].hist(ensemble_stationary_scale, bins=min(10, n_ensemble), color="tab:red",
                 alpha=0.55, label="stationary alternative")
    axes[0].axvline(1.0, color="black", ls="--", label="injected")
    axes[0].set(xlabel="recovered Galactic scale", ylabel="realizations",
                title=f"Amplitude recovery (n={n_ensemble})")
    axes[0].legend(fontsize=7)
    axes[1].scatter(ensemble_scale, ensemble_instrument_rmse, color="tab:purple")
    axes[1].set(xlabel="recovered Galactic scale", ylabel="instrument log-RMSE",
                title="Component trade-off")
    axes[2].scatter(ensemble_total_rmse, ensemble_instrument_rmse,
                    c=ensemble_delta_objective, cmap="viridis")
    axes[2].set(xlabel="total log-RMSE", ylabel="instrument log-RMSE",
                title="Prediction vs separation")
    fig.savefig(output_dir / "m1_ensemble.png", dpi=180)
    plt.close(fig)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "results" / "m1_demo",
    )
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--n-ensemble", type=int, default=16)
    args = parser.parse_args()
    metrics = run_demo(args.output_dir, seed=args.seed, n_ensemble=args.n_ensemble)
    print(json.dumps(metrics, indent=2))
    print(f"wrote {args.output_dir / 'm1_demo.png'}")


if __name__ == "__main__":
    main()
