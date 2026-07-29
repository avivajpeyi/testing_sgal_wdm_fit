import numpy as np
import pytest

from realistic_m0_study import (
    hybrid_frequency_knots,
    regular_time_holdout,
    response_null_frequency_mask,
    surface_metrics,
    truth_comparison_metrics,
)


def test_response_null_mask_follows_drifting_notch_and_dilates():
    frequency = np.linspace(0.01, 0.09, 401)
    noise = np.ones((3, frequency.size))
    centres = (0.0496, 0.05, 0.0504)
    for row, centre in zip(noise, centres):
        row *= 1.0 - 0.9999 * np.exp(-0.5 * ((frequency - centre) / 3.0e-4) ** 2)

    mask, minimum_ratio = response_null_frequency_mask(
        noise,
        frequency,
        relative_threshold=0.1,
        continuum_width=101,
        dilation_pixels=2,
    )

    assert np.all(mask[np.abs(frequency - 0.05) < 4.0e-4])
    assert np.sum(mask) > np.sum(minimum_ratio < 0.1)
    assert not mask[0] and not mask[-1]


def test_regular_time_holdout_preserves_endpoints():
    training, evaluation = regular_time_holdout(12, 3)
    assert training[0] and training[-1]
    assert not evaluation[0] and not evaluation[-1]
    assert np.all(training ^ evaluation)


def test_no_holdout_evaluates_training_rows():
    training, evaluation = regular_time_holdout(8, 0)
    assert np.all(training)
    assert np.all(evaluation)


def test_hybrid_frequency_knots_cover_both_regimes():
    frequency = np.geomspace(1.0e-4, 1.0e-1, 1000)
    knots = hybrid_frequency_knots(
        frequency, 20, transition_hz=1.0e-2, low_fraction=0.6
    )
    assert knots.size == 20
    assert np.all(np.diff(knots) > 0)
    assert np.sum(knots < 1.0e-2) == 12
    assert np.sum(knots > 1.0e-2) == 8


def test_surface_metrics_rewards_recovered_time_variation():
    time = np.linspace(0.0, 1.0, 20, endpoint=False)
    frequency = np.geomspace(1.0e-4, 1.0e-2, 30)
    modulation = np.exp(0.4 * np.sin(2.0 * np.pi * time))
    shape = frequency ** -0.2
    target = modulation[:, None] * shape[None, :]
    fitted = target * np.exp(0.01 * np.cos(4.0 * np.pi * time))[:, None]
    power = target.copy()
    training, evaluation = regular_time_holdout(time.size, 4)

    metrics = surface_metrics(
        fitted,
        target,
        power,
        training_time=training,
        evaluation_time=evaluation,
        retained_frequency=np.ones(frequency.size, dtype=bool),
        frequency_hz=frequency,
    )

    assert metrics["low_frequency_centered_log_correlation"] > 0.99
    assert metrics["log_rmse_retained"] < metrics["stationary_training_log_rmse_retained"]
    assert metrics["heldout_nll_improvement_per_cell"] > 0.0


def test_truth_comparison_separates_bias_from_interval_coverage():
    frequency = np.geomspace(1.0e-4, 1.0e-1, 64)
    target = np.ones((6, frequency.size))
    # A known multiplicative offset with an interval that covers it only in the
    # low band: coverage must follow the interval, bias must follow the offset.
    fitted = target * np.exp(0.05)
    half_width = np.where(frequency <= 3.0e-3, 0.2, 0.01)
    log_lower = np.log(fitted) - half_width[None, :]
    log_upper = np.log(fitted) + half_width[None, :]
    evaluation = np.array([False, True, True, True, False, False])

    metrics = truth_comparison_metrics(
        fitted, log_lower, log_upper, target,
        evaluation_time=evaluation,
        retained_frequency=np.ones(frequency.size, dtype=bool),
        frequency_hz=frequency,
    )
    assert metrics["truth_log_bias_low_frequency"] == pytest.approx(0.05)
    assert metrics["truth_log_scatter_low_frequency"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["truth_coverage_90_low_frequency"] == pytest.approx(1.0)
    assert metrics["credible_width_90_low_frequency"] == pytest.approx(0.4)
    assert metrics["truth_coverage_90_high_frequency_non_null"] == pytest.approx(0.0)
