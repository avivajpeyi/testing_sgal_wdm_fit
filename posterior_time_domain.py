"""Pilot posterior inference for the time-domain M0/M1 data product."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from scipy.ndimage import median_filter

from demo_m1 import _m0_surface, fit_m0
from tv_pspline_psd.inference import adaptive_frequency_bin_starts, fit_log_pspline_surface
from tv_pspline_psd.diagnostics import summarize_mcmc_diagnostics
from tv_pspline_psd.splines import create_bspline_basis, create_difference_penalty_matrix
from tv_pspline_psd.config import PSplineConfig


def _bin_power(power: np.ndarray, frequency: np.ndarray, groups):
    groups = list(groups)
    binned_power = np.stack([np.sum(power[:, :, group], axis=2) for group in groups], axis=2)
    counts = np.asarray([group.size for group in groups], dtype=float)
    binned_frequency = np.asarray([np.mean(frequency[group]) for group in groups])
    starts = np.asarray([group[0] for group in groups], dtype=int)
    stops = np.asarray([group[-1] + 1 for group in groups], dtype=int)
    return binned_power, counts, binned_frequency, starts, stops


def _m1_model(power, counts, basis, galactic_shape, modulation, penalty, smoothing):
    theta = numpyro.sample("theta", dist.Normal(0.0, 8.0).expand((3, basis.shape[1])).to_event(2))
    log_amplitude = numpyro.sample("log_amplitude", dist.Normal(0.0, 2.0))
    instrument = jnp.exp(theta @ basis.T)
    galactic = jnp.exp(log_amplitude) * modulation[:, None] * galactic_shape[None, :]
    total = instrument[:, None, :] + galactic[None, :, :]
    numpyro.factor("whittle", -0.5 * jnp.sum(counts[None, None, :] * jnp.log(total) + power / total))
    numpyro.factor("roughness", -0.5 * smoothing * jnp.sum(theta * (theta @ penalty)))


def _m1_known_instrument_model(power, counts, instrument, galactic_shape, modulation):
    """Diagnostic M1 likelihood with the stationary instrument spectrum fixed."""
    log_amplitude = numpyro.sample("log_amplitude", dist.Normal(0.0, 2.0))
    galactic = jnp.exp(log_amplitude) * modulation[:, None] * galactic_shape[None, :]
    total = instrument[:, None, :] + galactic[None, :, :]
    numpyro.factor("whittle", -0.5 * jnp.sum(counts[None, None, :] * jnp.log(total) + power / total))


def _m1_known_instrument_surface_model(power, counts, instrument, galactic_surface):
    """Diagnostic likelihood using a fixed two-dimensional Galactic template."""
    log_amplitude = numpyro.sample("log_amplitude", dist.Normal(0.0, 2.0))
    total = instrument[:, None, :] + jnp.exp(log_amplitude) * galactic_surface[None, :, :]
    numpyro.factor("whittle", -0.5 * jnp.sum(counts[None, None, :] * jnp.log(total) + power / total))


def _m1_surface_model(power, counts, basis, galactic_surface, penalty, smoothing):
    """M1 with a fixed calibrated WDM Galactic variance surface."""
    theta = numpyro.sample("theta", dist.Normal(0.0, 8.0).expand((3, basis.shape[1])).to_event(2))
    log_amplitude = numpyro.sample("log_amplitude", dist.Normal(0.0, 2.0))
    instrument = jnp.exp(theta @ basis.T)
    total = instrument[:, None, :] + jnp.exp(log_amplitude) * galactic_surface[None, :, :]
    numpyro.factor("whittle", -0.5 * jnp.sum(counts[None, None, :] * jnp.log(total) + power / total))
    numpyro.factor("roughness", -0.5 * smoothing * jnp.sum(theta * (theta @ penalty)))


def _posterior_quantiles(draws: np.ndarray, q=(0.05, 0.5, 0.95)):
    return np.quantile(draws, q, axis=0)


def run(data_path: Path, output_dir: Path, *, seed: int = 20260723, n_warmup: int = 250,
        n_samples: int = 300, model: str = "both", m0_frequency_stride: int = 1,
        template: str = "injection_calibrated", template_file: Path | None = None,
        fixed_instrument_file: Path | None = None,
        galactic_surface_template: bool = False,
        m1_smoothing: float = 2.0):
    data = np.load(data_path)
    coefficients = np.asarray(data["coefficients"], dtype=float)
    power = np.asarray(data["power"], dtype=float)
    frequency = np.asarray(data["frequency_hz"], dtype=float)
    time = np.asarray(data["time_grid"], dtype=float)
    calibration = np.asarray(data["calibration"], dtype=float)
    galactic_psd = np.asarray(data["galactic_psd"], dtype=float)
    instrument_psd = np.asarray(data["instrument_psd"], dtype=float)
    galactic_power = np.asarray(data["galactic_power"], dtype=float)
    # Match the main WDM path: remove transform-edge rows/channels and use
    # coefficient variances in the calibrated convention.
    time_keep = slice(2, -2)
    frequency_keep = slice(4, -1)
    coefficients = coefficients[:, time_keep, frequency_keep] / np.sqrt(
        calibration[frequency_keep][None, None, :]
    )
    power = power[:, time_keep, frequency_keep]
    frequency = frequency[frequency_keep]
    galactic_psd = galactic_psd[frequency_keep]
    instrument_psd = instrument_psd[frequency_keep]
    galactic_power = galactic_power[:, time_keep, frequency_keep]
    time = time[time_keep]
    time = (time - time.min()) / (time.max() - time.min())
    modulation = np.interp(time, np.linspace(0.0, 1.0, data["modulation"].size), data["modulation"])

    # M0: use the main package's stable centered configuration on A only.
    m0_config = PSplineConfig(
        n_interior_knots_time=8, n_interior_knots_freq=10,
        freq_knot_strategy="log", centered=True, trim_time_bins=0,
        trim_low_freq_channels=0, trim_high_freq_channels=0,
    )
    m0 = None
    if model in {"both", "m0"}:
        coefficients_m0 = coefficients[0:1, :, ::m0_frequency_stride]
        frequency_m0 = frequency[::m0_frequency_stride]
        m0 = fit_log_pspline_surface(
            coefficients_m0, time, frequency_m0, config=m0_config,
            n_warmup=n_warmup, n_samples=n_samples, num_chains=2,
            random_seed=seed, target_accept_prob=0.95, max_tree_depth=12,
            progress_bar=False, freq_bin=1,
        )

    # Build the foreground template before binning so the partition is based
    # on the same calibrated WDM-domain variance that enters the likelihood.
    independent_component_mean = None
    if template == "injection_calibrated":
        # In a simulation-recovery experiment the correct foreground template
        # is its WDM-calibrated component variance, not the pre-transform
        # analytic PSD. Divide out the known modulation, average independent
        # A/E/T realizations, and smooth only the Monte-Carlo fluctuations.
        component_mean = np.mean(galactic_power, axis=0)
        # Map the orbit-induced time modulation into WDM-bin variance space.
        # The low-frequency foreground-dominated part has the highest SNR.
        low_band = frequency <= 3.0e-3
        normalized_rows = component_mean[:, low_band] / np.mean(component_mean[:, low_band], axis=0)[None, :]
        modulation = np.median(normalized_rows, axis=1)
        modulation /= np.mean(modulation)
        reference = np.mean(component_mean / modulation[:, None], axis=0)
        galactic_shape_full = np.exp(median_filter(np.log(np.maximum(reference, 1.0e-30)), size=101, mode="nearest"))
    elif template == "analytic":
        galactic_shape_full = galactic_psd
    elif template == "independent_calibrated":
        if template_file is None:
            raise ValueError("template_file is required for template='independent_calibrated'")
        calibration_data = np.load(template_file)
        template_frequency = np.asarray(calibration_data["frequency_hz"], dtype=float)
        if not np.allclose(template_frequency, data["frequency_hz"]):
            raise ValueError("independent template frequency grid does not match inference data")
        component_mean = np.asarray(calibration_data["galactic_power_mean"], dtype=float)[
            time_keep, frequency_keep
        ]
        independent_component_mean = component_mean
        low_band = frequency <= 3.0e-3
        normalized_rows = component_mean[:, low_band] / np.mean(component_mean[:, low_band], axis=0)[None, :]
        modulation = np.median(normalized_rows, axis=1)
        modulation /= np.mean(modulation)
        reference = np.mean(component_mean / modulation[:, None], axis=0)
        galactic_shape_full = np.exp(median_filter(np.log(np.maximum(reference, 1.0e-30)), size=101, mode="nearest"))
    else:
        raise ValueError("unknown Galactic template selection")
    pilot_log_psd = np.log(
        np.maximum(instrument_psd[None, :] + modulation[:, None] * galactic_shape_full[None, :], 1.0e-30)
    )
    bin_starts = adaptive_frequency_bin_starts(
        pilot_log_psd, max_log_range=0.08, max_bin=128
    )
    groups = [np.arange(start, stop) for start, stop in zip(
        bin_starts, np.r_[bin_starts[1:], frequency.size]
    )]
    binned_power, counts, binned_frequency, bin_starts, bin_stops = _bin_power(power, frequency, groups)
    galactic_shape = np.asarray([np.mean(galactic_shape_full[group]) for group in groups])
    galactic_surface = None
    if galactic_surface_template:
        if independent_component_mean is None:
            raise ValueError("galactic_surface_template requires an independent calibrated template")
        galactic_surface = np.stack(
            [np.mean(independent_component_mean[:, group], axis=1) for group in groups], axis=1
        )
    coordinate = (np.log(binned_frequency) - np.log(frequency[0])) / np.log(frequency[-1] / frequency[0])
    basis, _ = create_bspline_basis(coordinate, n_interior_knots=10, degree=3)
    penalty = create_difference_penalty_matrix(basis.shape[1], diff_order=2)
    modulation_bins = modulation[:, None]
    fixed_instrument = None
    if fixed_instrument_file is not None:
        instrument_data = np.load(fixed_instrument_file)
        if not np.allclose(np.asarray(instrument_data["frequency_hz"], dtype=float), data["frequency_hz"]):
            raise ValueError("fixed instrument template frequency grid does not match inference data")
        base_power = np.asarray(instrument_data["instrument_power_mean"], dtype=float)[time_keep, frequency_keep]
        base_shape = np.mean(base_power, axis=0)
        base_binned = np.asarray([np.mean(base_shape[group]) for group in groups])
        channel_scales = np.asarray(data["noise_scales"], dtype=float) if "noise_scales" in data.files else np.array((1.0, 1.25, 0.75))
        fixed_instrument = channel_scales[:, None] * base_binned[None, :]
    m1_mcmc = None
    m1_samples = None
    if model in {"both", "m1"}:
        m1_kernel = NUTS(
            _m1_known_instrument_surface_model if galactic_surface is not None and fixed_instrument is not None else (
                _m1_surface_model if galactic_surface is not None else (
                    _m1_known_instrument_model if fixed_instrument is not None else _m1_model
                )
            ), target_accept_prob=0.95, max_tree_depth=12,
        )
        m1_mcmc = MCMC(m1_kernel, num_warmup=n_warmup, num_samples=n_samples, num_chains=2,
                       progress_bar=False, chain_method="sequential")
        if galactic_surface is not None and fixed_instrument is not None:
            m1_mcmc.run(
                jax.random.PRNGKey(seed + 1), jnp.asarray(binned_power), jnp.asarray(counts),
                jnp.asarray(fixed_instrument), jnp.asarray(galactic_surface),
            )
        elif galactic_surface is not None:
            m1_mcmc.run(
                jax.random.PRNGKey(seed + 1), jnp.asarray(binned_power), jnp.asarray(counts),
                jnp.asarray(basis), jnp.asarray(galactic_surface), jnp.asarray(penalty), m1_smoothing,
            )
        elif fixed_instrument is None:
            m1_mcmc.run(
                jax.random.PRNGKey(seed + 1), jnp.asarray(binned_power), jnp.asarray(counts),
                jnp.asarray(basis), jnp.asarray(galactic_shape), jnp.asarray(modulation_bins[:, 0]),
                jnp.asarray(penalty), m1_smoothing,
            )
        else:
            m1_mcmc.run(
                jax.random.PRNGKey(seed + 1), jnp.asarray(binned_power), jnp.asarray(counts),
                jnp.asarray(fixed_instrument), jnp.asarray(galactic_shape), jnp.asarray(modulation_bins[:, 0]),
            )
        m1_samples = {key: np.asarray(value) for key, value in m1_mcmc.get_samples().items()}
    if m1_samples is None:
        assert m0 is not None
        output_dir.mkdir(parents=True, exist_ok=True)
        diagnostics = summarize_mcmc_diagnostics(m0)
        metrics = {
            "m0_divergences": int(m0["divergences"]), "m0_n_samples": n_samples,
            "m0_likelihood_grid_shape": list(m0["likelihood_grid_shape"]),
            "m0_frequency_stride": m0_frequency_stride,
            "m0_phi_time_rhat": diagnostics["phi_time"]["r_hat"],
            "m0_phi_freq_rhat": diagnostics["phi_freq"]["r_hat"],
        }
        np.savez_compressed(
            output_dir / "m0_posterior_arrays.npz", time=time,
            frequency=frequency_m0, lower=m0["psd_lower"],
            median=m0["psd_geometric_mean"], upper=m0["psd_upper"],
        )
        (output_dir / "m0_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        return metrics
    amplitude = np.exp(m1_samples["log_amplitude"])
    instrument_draws = (
        np.broadcast_to(fixed_instrument[None, :, :], (amplitude.size,) + fixed_instrument.shape).copy()
        if fixed_instrument is not None else np.exp(np.einsum("sct,ft->scf", m1_samples["theta"], basis))
    )
    galactic_draws = (
        amplitude[:, None, None] * galactic_surface[None, :, :]
        if galactic_surface is not None else amplitude[:, None, None] * modulation[None, :, None] * galactic_shape[None, None, :]
    )
    total_draws = instrument_draws[:, :, None, :] + galactic_draws[:, None, :, :]
    # M1 posterior diagnostic in parameter space.
    chain_draws = m1_mcmc.get_samples(group_by_chain=True)
    rhat_values = []
    for values in chain_draws.values():
        values = np.asarray(values)
        n_chain, n_draw = values.shape[:2]
        chain_means = np.mean(values, axis=1)
        chain_vars = np.var(values, axis=1, ddof=1)
        within = np.mean(chain_vars, axis=0)
        between = n_draw * np.var(chain_means, axis=0, ddof=1)
        rhat_values.append(np.sqrt(((n_draw - 1) * within + between) / (n_draw * within)))
    m1_rhat = float(np.nanmax(np.concatenate([np.ravel(value) for value in rhat_values])))
    m1_divergences = int(np.sum(np.asarray(m1_mcmc.get_extra_fields()["diverging"])))
    m0_divergences = None if m0 is None else int(m0["divergences"])

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "posterior_arrays.npz",
        time=time, frequency=frequency, m1_frequency=binned_frequency,
        m1_bin_starts=bin_starts, m1_bin_stops=bin_stops,
        m0_lower=None if m0 is None else m0["psd_lower"],
        m0_median=None if m0 is None else m0["psd_geometric_mean"],
        m0_upper=None if m0 is None else m0["psd_upper"], m1_instrument_q=_posterior_quantiles(instrument_draws),
        m1_galactic_q=_posterior_quantiles(galactic_draws), m1_total_q=_posterior_quantiles(total_draws),
        amplitude=amplitude,
    )
    metrics = {
        "m0_divergences": m0_divergences, "m1_divergences": m1_divergences,
        "m1_max_rhat": m1_rhat, "m0_n_samples": n_samples, "m1_n_samples": n_samples,
        "m1_amplitude_median": float(np.median(amplitude)),
        "m1_amplitude_q05": float(np.quantile(amplitude, .05)),
        "m1_amplitude_q95": float(np.quantile(amplitude, .95)),
        "template": template,
        "template_file": None if template_file is None else str(template_file),
        "fixed_instrument_file": None if fixed_instrument_file is None else str(fixed_instrument_file),
        "galactic_surface_template": galactic_surface_template,
        "m1_smoothing": m1_smoothing,
        "m1_n_frequency_bins": int(len(groups)),
        "m1_adaptive_max_log_range": 0.08,
        "m1_adaptive_max_bin": 128,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "results" / "time_domain_demo" / "time_domain_arrays.npz")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results" / "posterior_time_domain")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--n-warmup", type=int, default=100)
    parser.add_argument("--n-samples", type=int, default=150)
    parser.add_argument("--model", choices=("both", "m0", "m1"), default="both")
    parser.add_argument("--m0-frequency-stride", type=int, default=1)
    parser.add_argument("--template", choices=("injection_calibrated", "independent_calibrated", "analytic"), default="injection_calibrated")
    parser.add_argument("--template-file", type=Path)
    parser.add_argument("--fixed-instrument-file", type=Path)
    parser.add_argument("--galactic-surface-template", action="store_true")
    parser.add_argument("--m1-smoothing", type=float, default=2.0)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output_dir, seed=args.seed, n_warmup=args.n_warmup,
                         n_samples=args.n_samples, model=args.model,
                         m0_frequency_stride=args.m0_frequency_stride,
                         template=args.template, template_file=args.template_file,
                         fixed_instrument_file=args.fixed_instrument_file,
                         galactic_surface_template=args.galactic_surface_template,
                         m1_smoothing=args.m1_smoothing), indent=2))
