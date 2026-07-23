# Galactic-confusion (`sgal_fit`) study

This directory investigates whether an A/E/T time-domain simulation with

\[
S_c(t,f)=S_{{\rm noise},c}(t,f)+S_{\rm gal}(t,f)
\]

can be fitted with separate posterior predictions for the total, instrumental,
and Galactic variances.

The long-term target is one A/E/T time-domain realization with both components
time varying. The current posterior pilot is narrower: instrumental spectra are
stationary in each channel, while the Galactic component is a shared,
independently calibrated WDM surface. This distinction matters when extending
the code.

## Model ladder

The WDM working likelihood is

```text
w[c, n, m] ~ Normal(0, S_total[c, n, m])
S_total = S_noise + S_gal
```

`M0` fits an agnostic total log-P-spline separately for A/E/T. It is the
baseline for total-spectrum recovery, whitening, and posterior-predictive
checks.

`M1` fits

```text
S_total[c, n, m] = exp(q_noise[c, m]) + A_gal * T_gal[n, m]
```

in the active pilot. `T_gal[n, m]` is a fixed, positive WDM-domain Galactic
surface calibrated from independent foreground-only simulations. The same
Galactic surface is used for A/E/T; the stochastic realizations are independent.
The older rank-one approximation `G(f) * r(t)` remains a diagnostic only.

If both components are allowed to be arbitrary time-frequency surfaces, their
split is not identifiable: the likelihood only observes their sum. A future
time-varying-noise model must therefore keep the Galactic orbital structure
constrained and document the noise-spline regularization.

## Repository and environment

The package used by these scripts is the nested `wdm_psd/` checkout. From the
workspace root:

```bash
cd wdm_psd
uv sync --group dev
cd ..
```

All commands below assume the workspace root is the current directory and use
the nested environment explicitly:

```bash
export SGAL_PYTHON="wdm_psd/.venv/bin/python"
export SGAL_PATH="wdm_psd:sgal_fit"
```

The package source is in `wdm_psd/tv_pspline_psd/`; do not install a second
local copy of `tv_pspline_psd` for this study.

## First checks

Run the focused tests before changing the inference code:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" -m pytest -q \
  sgal_fit/test_model.py sgal_fit/test_demo_m0.py
```

Compile-check the study scripts:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" -m py_compile \
  sgal_fit/time_domain_demo.py \
  sgal_fit/calibrate_foreground_template.py \
  sgal_fit/smooth_wdm_template.py \
  sgal_fit/posterior_time_domain.py \
  sgal_fit/make_posterior_ci_figure.py
```

## Reproduce the current time-domain pilot

Generate one A/E/T realization. The simulator currently uses stationary
instrumental input plus an orbit-modulated Galactic input; it is not yet the
final time-varying-instrument simulation.

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/time_domain_demo.py \
  --seed 20260725 \
  --output-dir sgal_fit/results/time_domain_demo_seed20260725
```

The saved archive contains WDM coefficients and calibrated powers over
`1e-4 <= f <= 1e-1 Hz`, including the per-frequency WDM calibration used by
that realization.

## Build matched independent calibration templates

Calibration templates must be generated from the **same data archive** used
for inference. Mixing templates made from `time_domain_demo_v2` with a fresh
seed gives coherent amplitude offsets because the pilot archives carry a
different finite-simulation calibration array.

Generate independent Galactic and instrumental calibration means:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/calibrate_foreground_template.py \
  --data sgal_fit/results/time_domain_demo_seed20260725/time_domain_arrays.npz \
  --output sgal_fit/results/foreground_template_calibration/seed20260725_template_64.npz \
  --component galactic --n-realizations 64 --seed 20260730

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/calibrate_foreground_template.py \
  --data sgal_fit/results/time_domain_demo_seed20260725/time_domain_arrays.npz \
  --output sgal_fit/results/instrument_template_calibration/seed20260725_template_64.npz \
  --component instrument --n-realizations 64 --seed 20260731
```

Smooth each calibration mean in log variance while preserving its linear
mean. This reduces Monte-Carlo pixel noise without imposing a separable
Galactic model:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/smooth_wdm_template.py \
  --input sgal_fit/results/foreground_template_calibration/seed20260725_template_64.npz \
  --output sgal_fit/results/foreground_template_calibration/seed20260725_template_64_smooth.npz \
  --component galactic

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/smooth_wdm_template.py \
  --input sgal_fit/results/instrument_template_calibration/seed20260725_template_64.npz \
  --output sgal_fit/results/instrument_template_calibration/seed20260725_template_64_smooth.npz \
  --component instrument
```

## Run posterior fits

Run `M0` on the same realization:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/time_domain_demo_seed20260725/time_domain_arrays.npz \
  --output-dir sgal_fit/results/posterior_time_domain_seed20260725_m0 \
  --model m0 --m0-frequency-stride 64 \
  --n-warmup 500 --n-samples 500
```

Run `M1` with the full calibrated Galactic surface:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/time_domain_demo_seed20260725/time_domain_arrays.npz \
  --output-dir sgal_fit/results/posterior_time_domain_seed20260725_surface_template_aligned \
  --model m1 --n-warmup 300 --n-samples 300 \
  --template independent_calibrated \
  --template-file sgal_fit/results/foreground_template_calibration/seed20260725_template_64_smooth.npz \
  --galactic-surface-template
```

The posterior archive stores pointwise 5%, 50%, and 95% bands for the total,
instrumental, and Galactic surfaces, along with the realized adaptive
frequency-bin boundaries.

## Regenerate the comparison figure and PDF note

Use truth and calibration references from the same data realization:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/make_posterior_ci_figure.py \
  --m0-dir sgal_fit/results/posterior_time_domain_seed20260725_m0 \
  --m1-dir sgal_fit/results/posterior_time_domain_seed20260725_surface_template_aligned \
  --truth-data sgal_fit/results/time_domain_demo_seed20260725/time_domain_arrays.npz \
  --galactic-template sgal_fit/results/foreground_template_calibration/seed20260725_template_64_smooth.npz \
  --instrument-template sgal_fit/results/instrument_template_calibration/seed20260725_template_64_smooth.npz \
  --output sgal_fit/results/posterior_time_domain_m0_m1_surface_template_ci.png

mkdir -p sgal_fit/build
tectonic --outdir sgal_fit/build sgal_fit/docs/sgal_method.tex
```

## Important interpretation notes

* A posterior with zero divergences can still be scientifically wrong if the
  calibration surface, binning, or data provenance is mismatched.
* The current M1 intervals are conditional on a fixed calibration template;
  they do not yet include template Monte-Carlo uncertainty.
* Low frequencies are intrinsically difficult for the instrumental component
  when Galactic power dominates. A good total fit does not imply a good
  component split.
* Do not compare a posterior to one noisy coefficient-power realization as if
  it were the true variance. Use an independent expected WDM variance surface.
* The current time-domain simulator is a controlled pilot, not a full physical
  LISA-year model. The next model-development step is time-varying
  instrumental noise with posterior-predictive validation over multiple seeds.

## Where to read next

* [`docs/sgal_method.tex`](docs/sgal_method.tex): equations, model definitions, and the
  current validation narrative.
* [`docs/POSTERIOR_CI_PLAN.md`](docs/POSTERIOR_CI_PLAN.md): posterior-band study plan
  and current diagnostic results.
* [`docs/CURRENT_FINDINGS.md`](docs/CURRENT_FINDINGS.md): evidence-backed findings and
  unresolved issues.
* [`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md): provenance from the
  pinned TVPsplinePSD history and units/calibration conventions.
* [`docs/INVESTIGATION_PLAN.md`](docs/INVESTIGATION_PLAN.md): broader study ladder and
  original design context.

## Results and provenance

`results/` is generated output, not source code. Large archives and figures are
ignored by Git; regenerate them with the commands above. Never combine a data
archive, calibration template, and posterior directory from different seeds:
the archive records the WDM grid and calibration array used by all three.

`demo_m1.py` and `robustness_study.py` are retained coefficient-domain studies
used by tests and by the historical robustness notes. The active time-domain
inference entry point is `posterior_time_domain.py`.
# testing_sgal_wdm_fit
