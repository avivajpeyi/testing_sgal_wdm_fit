import numpy as np

from stepping_stone import (
    aggregate_rungs,
    beta_ladder,
    combine_independent_log_evidences,
    log_bayes_factor,
    stepping_stone_log_evidence,
)


def test_beta_ladder_has_required_endpoints_and_ordering():
    beta = beta_ladder(8, 0.3)
    assert beta[0] == 0.0
    assert beta[-1] == 1.0
    assert np.all(np.diff(beta) > 0.0)


def test_stepping_stone_constant_log_likelihood_is_exact():
    beta = np.array([0.0, 0.2, 0.7, 1.0])
    log_likelihood = [np.full(20, -7.5) for _ in beta]
    log_z, forward, reverse = stepping_stone_log_evidence(beta, log_likelihood)
    np.testing.assert_allclose(log_z, -7.5)
    np.testing.assert_allclose(np.sum(reverse), -7.5)
    np.testing.assert_allclose(forward, np.diff(beta) * -7.5)


def test_aggregate_reads_saved_rungs_and_flattens_chains(tmp_path):
    beta = np.array([0.0, 0.5, 1.0])
    paths = []
    for index, rung in enumerate(beta):
        path = tmp_path / f"rung_{index}.npz"
        np.savez_compressed(path, beta=rung, log_likelihood=np.full((2, 10), -3.0))
        paths.append(path)
    result = aggregate_rungs(paths, bootstrap_draws=5)
    np.testing.assert_allclose(result["log_evidence_forward"], -3.0)
    assert result["n_samples_per_rung"] == [20, 20, 20]


def test_independent_channel_evidences_sum_with_quadrature_error():
    result = combine_independent_log_evidences([
        {"log_evidence_forward": -2.0, "bootstrap_standard_error": 0.3},
        {"log_evidence_forward": -4.0, "bootstrap_standard_error": 0.4},
    ])
    np.testing.assert_allclose(result["log_evidence"], -6.0)
    np.testing.assert_allclose(result["bootstrap_standard_error"], 0.5)


def test_log_bayes_factor_combines_m0_and_m1_uncertainty():
    result = log_bayes_factor(
        {"log_evidence_forward": -5.0, "bootstrap_standard_error": 0.3},
        {"log_evidence": -7.0, "bootstrap_standard_error": 0.4},
    )
    np.testing.assert_allclose(result["log_bayes_factor_m1_over_m0"], 2.0)
    np.testing.assert_allclose(result["bootstrap_standard_error"], 0.5)


def test_m1_prior_is_a_properly_normalized_gaussian():
    """The beta=0 density must be an exactly normalized prior.

    Stepping stone estimates ``int L^beta p(theta) dtheta`` against the *normalized*
    prior. A bare roughness ``factor`` leaves the prior short by a model-dependent
    constant -- here about 34 nats over three channels -- which is invisible to the
    posterior but corrupts any Bayes factor against M0's normalized prior.
    """
    import jax.numpy as jnp
    import numpyro.distributions as dist
    from numpyro.infer.util import log_density

    from posterior_time_domain import _m1_parametric_model

    n_channels, n_bins, n_basis = 3, 6, 5
    rng = np.random.default_rng(0)
    power = jnp.asarray(rng.gamma(1.0, size=(n_channels, 4, n_bins)))
    counts = jnp.asarray(np.full(n_bins, 2.0))
    basis = jnp.asarray(rng.normal(size=(n_bins, n_basis)))
    frequency = jnp.asarray(np.geomspace(1e-4, 1e-2, 12))
    segment = jnp.asarray(np.repeat(np.arange(n_bins), 2))
    modulation = jnp.asarray(np.ones(4))
    penalty = jnp.asarray(np.eye(n_basis) * 2.0 - np.eye(n_basis, k=1) - np.eye(n_basis, k=-1))
    smoothing = 2.0
    params = {
        "theta": jnp.asarray(rng.normal(size=(n_channels, n_basis))),
        "log_amplitude": jnp.asarray(0.3),
        "f_knee": jnp.asarray(2.15e-3),
    }
    args = (power, counts, basis, frequency, segment, modulation,
            (0.171, 292.0, 1020.0, 1680.0), 1.0, 2.15e-3, penalty, smoothing)
    # beta = 0 removes the likelihood, leaving the prior alone.
    actual, _ = log_density(_m1_parametric_model, args, {"likelihood_beta": 0.0}, params)

    precision = np.eye(n_basis) / 64.0 + smoothing * np.asarray(penalty)
    expected = (
        dist.MultivariateNormal(jnp.zeros(n_basis), precision_matrix=jnp.asarray(precision))
        .log_prob(params["theta"]).sum()
        + dist.Normal(0.0, 2.0).log_prob(params["log_amplitude"])
        + dist.LogNormal(jnp.log(2.15e-3), 0.5).log_prob(params["f_knee"])
    )
    np.testing.assert_allclose(float(actual), float(expected), rtol=0, atol=1e-8)
