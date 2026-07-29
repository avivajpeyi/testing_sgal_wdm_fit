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
from numpyro.infer import MCMC, NUTS, init_to_uniform, init_to_value
from scipy.ndimage import median_filter

from time_domain_demo import SECONDS_PER_YEAR
from tv_pspline_psd.datasets.lisa_tdi import (
    _DC_MODULATION_HARMONICS,
    _GALACTIC_FIT_PARAMS,
)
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


def _proper_roughness_prior(theta, penalty, smoothing):
    """Normalize the Gaussian roughness update relative to ``Normal(0, 8)``.

    The previous ``roughness`` factor had no effect on posterior ratios beyond
    the intended quadratic penalty, but omitted a model-dependent constant.
    That constant is required when the model is used for marginal likelihoods.
    """
    n_coefficients = penalty.shape[0]
    precision_update = jnp.eye(n_coefficients) + 64.0 * smoothing * penalty
    log_normalizer = 0.5 * theta.shape[0] * jnp.linalg.slogdet(precision_update)[1]
    numpyro.factor(
        "roughness",
        -0.5 * smoothing * jnp.sum(theta * (theta @ penalty)) + log_normalizer,
    )


def _m1_model(power, counts, basis, galactic_shape, modulation, penalty, smoothing,
              likelihood_beta=1.0):
    theta = numpyro.sample("theta", dist.Normal(0.0, 8.0).expand((power.shape[0], basis.shape[1])).to_event(2))
    log_amplitude = numpyro.sample("log_amplitude", dist.Normal(0.0, 2.0))
    instrument = jnp.exp(theta @ basis.T)
    galactic = jnp.exp(log_amplitude) * modulation[:, None] * galactic_shape[None, :]
    total = instrument[:, None, :] + galactic[None, :, :]
    log_likelihood = -0.5 * jnp.sum(counts[None, None, :] * jnp.log(total) + power / total)
    numpyro.deterministic("log_likelihood", log_likelihood)
    numpyro.factor("whittle", likelihood_beta * log_likelihood)
    _proper_roughness_prior(theta, penalty, smoothing)


def _m1_known_instrument_model(power, counts, instrument, galactic_shape, modulation,
                               likelihood_beta=1.0):
    """Diagnostic M1 likelihood with the stationary instrument spectrum fixed."""
    log_amplitude = numpyro.sample("log_amplitude", dist.Normal(0.0, 2.0))
    galactic = jnp.exp(log_amplitude) * modulation[:, None] * galactic_shape[None, :]
    total = instrument[:, None, :] + galactic[None, :, :]
    log_likelihood = -0.5 * jnp.sum(counts[None, None, :] * jnp.log(total) + power / total)
    numpyro.deterministic("log_likelihood", log_likelihood)
    numpyro.factor("whittle", likelihood_beta * log_likelihood)


def _m1_known_instrument_surface_model(power, counts, instrument, galactic_surface,
                                       likelihood_beta=1.0):
    """Diagnostic likelihood using a fixed two-dimensional Galactic template."""
    log_amplitude = numpyro.sample("log_amplitude", dist.Normal(0.0, 2.0))
    total = instrument[:, None, :] + jnp.exp(log_amplitude) * galactic_surface[None, :, :]
    log_likelihood = -0.5 * jnp.sum(counts[None, None, :] * jnp.log(total) + power / total)
    numpyro.deterministic("log_likelihood", log_likelihood)
    numpyro.factor("whittle", likelihood_beta * log_likelihood)


def _m1_surface_model(power, counts, basis, galactic_surface, penalty, smoothing,
                      likelihood_beta=1.0):
    """M1 with a fixed calibrated WDM Galactic variance surface."""
    theta = numpyro.sample("theta", dist.Normal(0.0, 8.0).expand((power.shape[0], basis.shape[1])).to_event(2))
    log_amplitude = numpyro.sample("log_amplitude", dist.Normal(0.0, 2.0))
    instrument = jnp.exp(theta @ basis.T)
    total = instrument[:, None, :] + jnp.exp(log_amplitude) * galactic_surface[None, :, :]
    log_likelihood = -0.5 * jnp.sum(counts[None, None, :] * jnp.log(total) + power / total)
    numpyro.deterministic("log_likelihood", log_likelihood)
    numpyro.factor("whittle", likelihood_beta * log_likelihood)
    _proper_roughness_prior(theta, penalty, smoothing)


def _rcl_galactic_shape(frequency, f_knee, shape_params, amplitude):
    """Differentiable ``lisa_galactic_confusion_psd`` with a free knee frequency."""
    alpha, beta, kappa, gamma = shape_params
    return (
        amplitude
        * frequency ** (-7.0 / 3.0)
        * jnp.exp(-(frequency**alpha) + beta * frequency * jnp.sin(kappa * frequency))
        * (1.0 + jnp.tanh(gamma * (f_knee - frequency)))
    )


def _m1_parametric_model(power, counts, basis, frequency, segment, modulation,
                         shape_params, amplitude, f_knee_reference, penalty, smoothing,
                         likelihood_beta=1.0):
    """M1 with stationary noise splines and the analytic RCL Galactic spectrum.

    Free parameters are the Galactic amplitude and knee frequency; the remaining
    RCL shape parameters and the Digman & Cornish annual harmonics are held at
    their tabulated values.
    """
    theta = numpyro.sample("theta", dist.Normal(0.0, 8.0).expand((power.shape[0], basis.shape[1])).to_event(2))
    log_amplitude = numpyro.sample("log_amplitude", dist.Normal(0.0, 2.0))
    f_knee = numpyro.sample("f_knee", dist.LogNormal(jnp.log(f_knee_reference), 0.5))
    shape = _rcl_galactic_shape(frequency, f_knee, shape_params, amplitude)
    # Average the analytic PSD over the channels in each frequency bin: the
    # binned likelihood compares it against a mean per-channel variance, and the
    # spectrum is steep across the wide low-frequency bins.
    binned_shape = jnp.zeros(counts.size).at[segment].add(shape) / counts
    instrument = jnp.exp(theta @ basis.T)
    galactic = jnp.exp(log_amplitude) * modulation[:, None] * binned_shape[None, :]
    total = instrument[:, None, :] + galactic[None, :, :]
    log_likelihood = -0.5 * jnp.sum(counts[None, None, :] * jnp.log(total) + power / total)
    numpyro.deterministic("log_likelihood", log_likelihood)
    numpyro.factor("whittle", likelihood_beta * log_likelihood)
    _proper_roughness_prior(theta, penalty, smoothing)


def _posterior_quantiles(draws: np.ndarray, q=(0.05, 0.5, 0.95)):
    return np.quantile(draws, q, axis=0)


def run(data_path: Path, output_dir: Path, *, seed: int = 20260723, n_warmup: int = 250,
        n_samples: int = 300, model: str = "both", m0_frequency_stride: int = 1,
        template: str = "injection_calibrated", template_file: Path | None = None,
        fixed_instrument_file: Path | None = None,
        galactic_surface_template: bool = False,
        parametric_galactic: bool = False,
        m0_channel: int = 0,
        # Ten log-spaced frequency knots cannot follow the confusion knee and
        # miss the total spectrum by a factor of two there; thirty bring it to
        # a few percent at the same likelihood-grid cost.
        m0_knots_time: int = 16,
        m0_knots_freq: int = 30,
        # Prior standard deviation 1/sqrt(.) = 20 on log S, replacing the
        # package's 100-1000. See the m0_config comment below.
        m0_null_precision: float = 2.5e-3,
        m0_ridge_eps: float = 2.5e-3,
        m1_channels: tuple[int, ...] = (0, 1, 2),
        m1_smoothing: float = 2.0,
        fmin: float | None = None,
        fmax: float | None = None,
        likelihood_beta: float = 1.0):
    if not 0.0 <= likelihood_beta <= 1.0:
        raise ValueError("likelihood_beta must lie in [0, 1].")
    if likelihood_beta != 1.0 and model == "both":
        raise ValueError(
            "tempered evidence runs must select exactly one model so their "
            "log_likelihood_samples.npz archive is unambiguous"
        )
    data = np.load(data_path)
    power = np.asarray(data["power"], dtype=float)
    frequency = np.asarray(data["frequency_hz"], dtype=float)
    time = np.asarray(data["time_grid"], dtype=float)
    galactic_psd = np.asarray(data["galactic_psd"], dtype=float)
    instrument_psd = np.asarray(data["instrument_psd"], dtype=float)
    galactic_power = np.asarray(data["galactic_power"], dtype=float)
    # Match the main WDM path: remove transform-edge rows/channels and use
    # coefficient variances in the calibrated convention.
    time_keep = slice(2, -2)
    frequency_keep = slice(4, -1)
    power = power[:, time_keep, frequency_keep]
    # Only squared coefficients enter the likelihood, so the sign is irrelevant.
    coefficients = np.sqrt(power)
    frequency = frequency[frequency_keep]
    galactic_psd = galactic_psd[frequency_keep]
    instrument_psd = instrument_psd[frequency_keep]
    galactic_power = galactic_power[:, time_keep, frequency_keep]
    # Optional extra band restriction, applied after the WDM edge trims.  The
    # anisotropic-response data carries deep TDI transfer nulls above about
    # 2e-2 Hz that a smooth log-spline cannot represent; restricting the band
    # keeps them out of the likelihood rather than letting them dominate it.
    if fmin is not None or fmax is not None:
        band = np.ones(frequency.size, dtype=bool)
        if fmin is not None:
            band &= frequency >= fmin
        if fmax is not None:
            band &= frequency <= fmax
        if band.sum() < 16:
            raise ValueError("frequency band leaves too few channels")
        power = power[:, :, band]
        coefficients = coefficients[:, :, band]
        frequency = frequency[band]
        galactic_psd = galactic_psd[band]
        instrument_psd = instrument_psd[band]
        galactic_power = galactic_power[:, :, band]

    time_seconds = time[time_keep]
    time = (time_seconds - time_seconds.min()) / (time_seconds.max() - time_seconds.min())
    modulation = np.interp(time, np.linspace(0.0, 1.0, data["modulation"].size), data["modulation"])
    # Physical annual phase of each WDM pixel, kept in years so the tabulated
    # harmonics are never stretched by the edge-row trim.
    time_cycles = time_seconds / SECONDS_PER_YEAR

    # Build the foreground template before binning so the partition is based
    # on the same calibrated WDM-domain variance that enters the likelihood.
    # M0 is fitted after the partition exists so both models can share it.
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
    # M1 shares ``log_amplitude`` (and ``f_knee``) across channels, so every
    # extra channel tightens the Galactic component. M0 has nothing to share.
    # Restricting M1 to ``--m1-channels <m0-channel>`` is therefore the matched
    # control: both models then see exactly the same coefficients.
    m1_channels = tuple(int(c) for c in m1_channels)
    binned_power, counts, binned_frequency, bin_starts, bin_stops = _bin_power(
        power[list(m1_channels)], frequency, groups)

    # M0: the main package's stable centered configuration, on one channel.
    # With a stride the fit sees only every n-th channel; with the adaptive
    # partition it sees every channel, on the same bins M1 uses, so the two
    # models differ by their spectral model rather than by their data volume.
    # ``null_precision`` and ``ridge_eps`` read as numerical hygiene but are
    # prior variances: ``eigen_prior_scale`` turns them into standard deviations
    # of 1/sqrt(.) on log S. The package defaults (1e-4, 1e-6) allow sd 100-1000,
    # so the prior spans S ~ exp(+-1000). That is invisible to a posterior the
    # data pins immediately, but it *is* the marginal likelihood, and it makes
    # stepping stone from the prior numerically impossible. The calibrated data
    # spans log S over about 17 nats, so sd 20 covers it at under one sigma.
    m0_config = PSplineConfig(
        n_interior_knots_time=m0_knots_time, n_interior_knots_freq=m0_knots_freq,
        freq_knot_strategy="log", centered=True, trim_time_bins=0,
        trim_low_freq_channels=0, trim_high_freq_channels=0,
        null_precision=m0_null_precision, ridge_eps=m0_ridge_eps,
    )
    m0 = None
    if model in {"both", "m0"}:
        strided = m0_frequency_stride > 1
        coefficients_m0 = coefficients[m0_channel:m0_channel + 1, :, ::m0_frequency_stride]
        frequency_m0 = frequency[::m0_frequency_stride]
        m0 = fit_log_pspline_surface(
            coefficients_m0, time, frequency_m0, config=m0_config,
            n_warmup=n_warmup, n_samples=n_samples, num_chains=2,
            random_seed=seed, target_accept_prob=0.95, max_tree_depth=12,
            progress_bar=False, freq_bin=1,
            freq_bin_starts=None if strided else bin_starts,
            likelihood_beta=likelihood_beta,
        )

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

    parametric_args = None
    parametric_init = None
    if parametric_galactic:
        key = str(data["tobs_key"])
        alpha, beta, kappa, gamma, f_knee_reference = _GALACTIC_FIT_PARAMS[key]
        # Calibrated WDM powers are PSDs in units of 2 dt; the analytic model
        # must be converted before it can be added to the instrument spline.
        galactic_amplitude = 9.0e-45 / float(data["psd_scale"]) * float(data["psd_to_power"])
        # The tabulated Digman & Cornish envelope has unit mean over whole
        # years, so no further renormalization is needed here.
        analytic_modulation = 1.0 + sum(
            amp * np.cos(2.0 * np.pi * k * time_cycles - phase)
            for k, (amp, phase) in enumerate(_DC_MODULATION_HARMONICS[("A", key)], start=1)
        )
        # ``segment`` maps every WDM channel to its frequency bin, so the model
        # can bin-average the analytic PSD exactly as the data were binned.
        segment = np.repeat(np.arange(len(groups)), counts.astype(int))
        parametric_args = (
            jnp.asarray(basis), jnp.asarray(frequency), jnp.asarray(segment),
            jnp.asarray(analytic_modulation), (alpha, beta, kappa, gamma),
            galactic_amplitude, f_knee_reference,
            jnp.asarray(penalty), m1_smoothing,
        )
        # The free knee frequency spans a tanh cliff of width 1/gamma, so NUTS
        # started from the prior collapses its step size before finding the
        # mode. Start each chain from the tabulated knee and a least-squares
        # spline through the observed mean log power.
        mean_log_power = np.log(np.maximum(np.mean(binned_power / counts, axis=1), 1.0e-30))
        parametric_init = {
            "theta": jnp.asarray(np.linalg.lstsq(basis, mean_log_power.T, rcond=None)[0].T),
            "log_amplitude": jnp.asarray(0.0),
            "f_knee": jnp.asarray(f_knee_reference),
        }

    fixed_instrument = None
    if fixed_instrument_file is not None:
        instrument_data = np.load(fixed_instrument_file)
        if not np.allclose(np.asarray(instrument_data["frequency_hz"], dtype=float), data["frequency_hz"]):
            raise ValueError("fixed instrument template frequency grid does not match inference data")
        base_power = np.asarray(instrument_data["instrument_power_mean"], dtype=float)[time_keep, frequency_keep]
        base_shape = np.mean(base_power, axis=0)
        base_binned = np.asarray([np.mean(base_shape[group]) for group in groups])
        channel_scales = np.asarray(data["noise_scales"], dtype=float) if "noise_scales" in data.files else np.array((1.0, 1.25, 0.75))
        fixed_instrument = channel_scales[list(m1_channels), None] * base_binned[None, :]
    m1_mcmc = None
    m1_samples = None
    if model in {"both", "m1"}:
        if parametric_args is not None:
            m1_model, m1_args = _m1_parametric_model, parametric_args
        elif galactic_surface is not None and fixed_instrument is not None:
            m1_model = _m1_known_instrument_surface_model
            m1_args = (jnp.asarray(fixed_instrument), jnp.asarray(galactic_surface))
        elif galactic_surface is not None:
            m1_model = _m1_surface_model
            m1_args = (jnp.asarray(basis), jnp.asarray(galactic_surface),
                       jnp.asarray(penalty), m1_smoothing)
        elif fixed_instrument is not None:
            m1_model = _m1_known_instrument_model
            m1_args = (jnp.asarray(fixed_instrument), jnp.asarray(galactic_shape),
                       jnp.asarray(modulation_bins[:, 0]))
        else:
            m1_model = _m1_model
            m1_args = (jnp.asarray(basis), jnp.asarray(galactic_shape),
                       jnp.asarray(modulation_bins[:, 0]), jnp.asarray(penalty), m1_smoothing)
        m1_kernel = NUTS(
            m1_model, target_accept_prob=0.95, max_tree_depth=12,
            init_strategy=init_to_uniform if parametric_init is None
            else init_to_value(values=parametric_init),
        )
        m1_mcmc = MCMC(m1_kernel, num_warmup=n_warmup, num_samples=n_samples, num_chains=2,
                       progress_bar=False, chain_method="sequential")
        m1_mcmc.run(jax.random.PRNGKey(seed + 1), jnp.asarray(binned_power),
                    jnp.asarray(counts), *m1_args, likelihood_beta)
        m1_samples = {key: np.asarray(value) for key, value in m1_mcmc.get_samples().items()}
    if m1_samples is None:
        assert m0 is not None
        output_dir.mkdir(parents=True, exist_ok=True)
        diagnostics = summarize_mcmc_diagnostics(m0)
        metrics = {
            "m0_divergences": int(m0["divergences"]), "m0_n_samples": n_samples,
            "m0_likelihood_grid_shape": list(m0["likelihood_grid_shape"]),
            "m0_frequency_stride": m0_frequency_stride,
            "m0_channel": m0_channel,
            "m0_adaptive_frequency_bins": bool(m0["freq_bin_starts"] is not None),
            "m0_knots_time": m0_knots_time,
            "m0_knots_freq": m0_knots_freq,
            "fmin": fmin, "fmax": fmax,
            "n_frequency_channels": int(frequency.size),
            "m0_null_precision": m0_null_precision,
            "m0_ridge_eps": m0_ridge_eps,
            "likelihood_beta": likelihood_beta,
            "m0_phi_time_rhat": diagnostics["phi_time"]["r_hat"],
            "m0_phi_freq_rhat": diagnostics["phi_freq"]["r_hat"],
        }
        # Tempered rungs exist only to supply log_likelihood draws; their
        # posterior surface is meaningless and would cost ~150 MB per rung.
        if likelihood_beta == 1.0:
            np.savez_compressed(
                output_dir / "m0_posterior_arrays.npz", time=time,
                frequency=frequency_m0, lower=m0["psd_lower"],
                median=m0["psd_geometric_mean"], upper=m0["psd_upper"],
            )
        np.savez_compressed(
            output_dir / "log_likelihood_samples.npz",
            beta=likelihood_beta,
            log_likelihood=np.asarray(
                m0["mcmc"].get_samples(group_by_chain=True)["log_likelihood"]
            ),
        )
        (output_dir / "m0_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        return metrics
    amplitude = np.exp(m1_samples["log_amplitude"])
    instrument_draws = (
        np.broadcast_to(fixed_instrument[None, :, :], (amplitude.size,) + fixed_instrument.shape).copy()
        if fixed_instrument is not None else np.exp(np.einsum("sct,ft->scf", m1_samples["theta"], basis))
    )
    if parametric_args is not None:
        shape_draws = np.stack([
            np.add.reduceat(
                np.asarray(_rcl_galactic_shape(
                    frequency, knee, (alpha, beta, kappa, gamma), galactic_amplitude,
                )), bin_starts
            ) / counts
            for knee in m1_samples["f_knee"]
        ])
        galactic_draws = amplitude[:, None, None] * analytic_modulation[None, :, None] * shape_draws[:, None, :]
    elif galactic_surface is not None:
        galactic_draws = amplitude[:, None, None] * galactic_surface[None, :, :]
    else:
        galactic_draws = amplitude[:, None, None] * modulation[None, :, None] * galactic_shape[None, None, :]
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
    # Same reasoning as the M0 branch: a tempered rung's posterior is not a
    # posterior, and only its log_likelihood draws are consumed downstream.
    if likelihood_beta == 1.0:
        np.savez_compressed(
            output_dir / "posterior_arrays.npz",
            time=time, frequency=frequency, m1_frequency=binned_frequency,
            m1_bin_starts=bin_starts, m1_bin_stops=bin_stops,
            m0_lower=None if m0 is None else m0["psd_lower"],
            m0_median=None if m0 is None else m0["psd_geometric_mean"],
            m0_upper=None if m0 is None else m0["psd_upper"],
            m1_instrument_q=_posterior_quantiles(instrument_draws),
            m1_galactic_q=_posterior_quantiles(galactic_draws),
            m1_total_q=_posterior_quantiles(total_draws),
            amplitude=amplitude,
            f_knee=m1_samples.get("f_knee", np.zeros(0)),
            m1_channels=np.asarray(m1_channels, dtype=int),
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
        "parametric_galactic": parametric_galactic,
        "m1_channels": list(m1_channels),
        "m0_channel": m0_channel,
        "m1_smoothing": m1_smoothing,
        "m1_n_frequency_bins": int(len(groups)),
        "m1_adaptive_max_log_range": 0.08,
        "m1_adaptive_max_bin": 128,
        "likelihood_beta": likelihood_beta,
    }
    if "f_knee" in m1_samples:
        knee = m1_samples["f_knee"]
        metrics.update({
            "m1_f_knee_median": float(np.median(knee)),
            "m1_f_knee_q05": float(np.quantile(knee, .05)),
            "m1_f_knee_q95": float(np.quantile(knee, .95)),
            "m1_f_knee_reference": float(f_knee_reference),
        })
    np.savez_compressed(
        output_dir / "log_likelihood_samples.npz",
        beta=likelihood_beta,
        log_likelihood=np.asarray(
            m1_mcmc.get_samples(group_by_chain=True)["log_likelihood"]
        ),
    )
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
    parser.add_argument("--parametric-galactic", action="store_true",
                        help="fit the analytic RCL spectrum with free amplitude and knee frequency")
    parser.add_argument("--m0-channel", type=int, default=0, choices=(0, 1, 2),
                        help="channel index (A/E/T) fitted by M0")
    parser.add_argument("--m0-knots-time", type=int, default=16)
    parser.add_argument("--m0-knots-freq", type=int, default=30)
    parser.add_argument("--m0-null-precision", type=float, default=2.5e-3,
                        help="prior precision on the log-S penalty null space; sd = 1/sqrt(this)")
    parser.add_argument("--m0-ridge-eps", type=float, default=2.5e-3,
                        help="caps the prior sd of weakly penalised log-S directions at 1/sqrt(this)")
    parser.add_argument("--m1-channels", type=int, nargs="+", default=(0, 1, 2), choices=(0, 1, 2),
                        help="channels entering the M1 likelihood; pass a single index "
                             "matching --m0-channel for a like-for-like M0/M1 comparison")
    parser.add_argument("--m1-smoothing", type=float, default=2.0)
    parser.add_argument("--fmin", type=float,
                        help="restrict the analysis band below this frequency")
    parser.add_argument("--fmax", type=float,
                        help="restrict the analysis band above this frequency; use to exclude TDI transfer nulls")
    parser.add_argument("--likelihood-beta", type=float, default=1.0,
                        help="inverse temperature for stepping-stone evidence runs")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output_dir, seed=args.seed, n_warmup=args.n_warmup,
                         n_samples=args.n_samples, model=args.model,
                         m0_frequency_stride=args.m0_frequency_stride,
                         template=args.template, template_file=args.template_file,
                         fixed_instrument_file=args.fixed_instrument_file,
                         galactic_surface_template=args.galactic_surface_template,
                         parametric_galactic=args.parametric_galactic,
                         m0_channel=args.m0_channel,
                         m0_knots_time=args.m0_knots_time,
                         m0_knots_freq=args.m0_knots_freq,
                         m0_null_precision=args.m0_null_precision,
                         m0_ridge_eps=args.m0_ridge_eps,
                         m1_channels=tuple(args.m1_channels),
                         m1_smoothing=args.m1_smoothing,
                         fmin=args.fmin, fmax=args.fmax,
                         likelihood_beta=args.likelihood_beta), indent=2))
