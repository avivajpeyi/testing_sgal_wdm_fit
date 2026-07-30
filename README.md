# Galactic-confusion (`sgal_fit`) study

Code: [github.com/avivajpeyi/testing_sgal_wdm_fit](https://github.com/avivajpeyi/testing_sgal_wdm_fit).
This directory mirrors that repository's root, so a bare filename below
(`model.py`, `posterior_time_domain.py`, ...) is a path from the repo root.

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

`M1` comes in two flavours. The **calibrated-surface** form fits

```text
S_total[c, n, m] = exp(q_noise[c, m]) + A_gal * T_gal[n, m]
```

where `T_gal[n, m]` is a fixed, positive WDM-domain Galactic surface calibrated
from independent foreground-only simulations. The same Galactic surface is used
for A/E/T; the stochastic realizations are independent.

The **parametric** form (`--parametric-galactic`) replaces the calibrated
surface with the analytic model itself:

```text
S_total[c, n, m] = exp(q_noise[c, m]) + A_gal * r(t_n) * S_RCL(f_m; f_knee)
```

`S_RCL` is the Robson--Cornish--Liu confusion spectrum and `r(t)` the Digman &
Cornish annual power envelope. Free parameters are `A_gal` and the knee
frequency `f_knee`; the remaining RCL shape parameters and the annual harmonics
are held at their tabulated values. The older rank-one approximation
`G(f) * r(t)` with an empirical `G` remains a diagnostic only.

If both components are allowed to be arbitrary time-frequency surfaces, their
split is not identifiable: the likelihood only observes their sum. A future
time-varying-noise model must therefore keep the Galactic orbital structure
constrained and document the noise-spline regularization.

## Codebase walkthrough

The scripts form one pipeline; run them in this order (each stage's README
section below has the exact command):

```
time_domain_demo.py                  analytic separable foreground  ---.
realistic_data.py                    anisotropic LISA response       ---+--> archive
        |                                                               |
        v                                                       (same schema)
calibrate_foreground_template.py     average N foreground-only realizations -> T_gal(t,f)
        |
        v
smooth_wdm_template.py               smooth T_gal in log-variance, preserve its linear mean
        |
        v
posterior_time_domain.py             fit M0 (agnostic total) and M1 (template or parametric)
        |
        +--> make_posterior_ci_figure.py   component decomposition figure
        +--> diagnose_fit.py               whitening + modulation + joint-posterior panels
        +--> plot_data_generation.py       intermediate stages of realistic_data.py
        +--> plot_realistic.py             anisotropic dataset + M0 null failure
        +--> realistic_m0_study.py         null-tolerant M0 + held-out-time validation
                |
                +--> plot_realistic_m0_study.py    per-run surface recovery
                +--> plot_realistic_m0_truth.py    posterior vs injected truth + coverage
                +--> plot_realistic_m0_seeds.py    across-realization robustness
        +--> response_spline_study.py      raw vs response-normalized basis, no sampler
                |
                +--> plot_response_spline_study.py comparison figure
        +--> run_evidence_ladder.py  -->   stepping_stone.py   (marginal likelihood, log BF)

response_template.py                 known TDI response T_c(t,f) from the orbit file
                                     (archived by realistic_data.py; divided out by
                                      realistic_m0_study.py --response-normalize)
```

File by file, with links to the current implementation:

* [`model.py`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/model.py) —
  framework-agnostic NumPy building blocks:
  [`rcl_galactic_psd`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/model.py#L51-L75)
  (the Robson--Cornish--Liu spectrum),
  [`harmonic_power_envelope`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/model.py#L78-L92)
  (a general Fourier annual envelope, more flexible than the tabulated Digman &
  Cornish harmonics used elsewhere),
  [`m1_total_variance`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/model.py#L95-L129),
  and
  [`power_whittle_log_likelihood`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/model.py#L132-L146).
  **Dead-code candidate**: `demo_m1.py` reimplements the same physics directly
  from `tv_pspline_psd` rather than importing this module, so `model.py`'s only
  consumer is `tests/test_model.py`. Nothing else in the repository imports
  it. Kept for now because it is small, fully tested, and cross-referenced by
  the manuscript's Eq.~1--4 implementation notes; say the word if you want it
  removed.

* [`time_domain_demo.py`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/time_domain_demo.py) —
  the simulator.
  [`tobs_key`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/time_domain_demo.py#L35-L37)
  snaps a duration to the nearest tabulated RCL/Digman-Cornish entry;
  [`sample_count`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/time_domain_demo.py#L40-L51)
  finds the largest WDM-valid sample count for it;
  [`injection`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/time_domain_demo.py#L54-L70)
  builds the normalized instrument/Galactic PSDs and the annual envelope,
  shared with the template calibrator so they can never drift apart;
  [`_colored_series`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/time_domain_demo.py#L73-L86)
  draws a Gaussian series with a target one-sided PSD (see the injection-bug
  note below);
  [`run_demo`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/time_domain_demo.py#L93-L174)
  wires it together, applies the WDM transform, and persists calibrated
  powers, `psd_to_power`, and the measured end-to-end check.

* [`calibrate_foreground_template.py`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/calibrate_foreground_template.py) —
  averages `n_realizations` independent foreground-only (or instrument-only)
  draws through the same WDM transform to build `T_gal(t,f)`. Reuses
  `time_domain_demo.injection` rather than re-deriving the PSD/modulation, so
  the template can never see a different normalization than the data it will
  calibrate.

* [`smooth_wdm_template.py`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/smooth_wdm_template.py) —
  a Gaussian smoother in log-variance
  ([`run`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/smooth_wdm_template.py#L18-L58))
  that renormalizes to preserve the *linear* mean (Jensen's inequality would
  otherwise shift power into the fitted amplitude).

* [`posterior_time_domain.py`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py) —
  the inference entry point and the largest file. The NumPyro models, in the
  order a reader should follow them:
  [`_proper_roughness_prior`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L41-L54)
  (the normalization every `theta` model below calls),
  [`_m1_model`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L57-L67)
  (free spline shape),
  [`_m1_known_instrument_model`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L70-L78)
  and
  [`_m1_known_instrument_surface_model`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L81-L88)
  (diagnostics with the instrument fixed),
  [`_m1_surface_model`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L91-L101)
  (the calibrated-template M1),
  [`_rcl_galactic_shape`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L104-L112)
  and
  [`_m1_parametric_model`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L115-L138)
  (the parametric M1). Then
  [`run`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L145)
  loads and trims the data, builds the Galactic template or the parametric
  arguments, constructs the shared adaptive bin partition
  ([`adaptive_frequency_bin_starts`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L239-L241)
  call), fits
  [`M0`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/posterior_time_domain.py#L264-L282)
  on that partition, dispatches to the selected M1 model, and writes both
  posterior archives.

* [`make_posterior_ci_figure.py`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/make_posterior_ci_figure.py) —
  the component decomposition figure
  ([`make_figure`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/make_posterior_ci_figure.py#L41)),
  scored against the analytic injection rather than a noisy realization or
  Monte-Carlo template.

* [`diagnose_fit.py`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/diagnose_fit.py) —
  the six-panel whitening/modulation/joint-posterior figure
  ([`make_figure`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/diagnose_fit.py#L46)),
  using `z^2 = w^2/\hat S` (see the whitening note below for why not `z`).

* [`stepping_stone.py`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/stepping_stone.py) —
  the evidence estimator:
  [`geometric_beta_ladder`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/stepping_stone.py#L30-L48)
  (why the ladder must be log-spaced in beta),
  [`stepping_stone_log_evidence`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/stepping_stone.py#L59-L82)
  (forward/reverse estimates from one ladder),
  [`aggregate_rungs`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/stepping_stone.py#L94-L118)
  (bootstrap Monte-Carlo error),
  [`combine_independent_log_evidences`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/stepping_stone.py#L121-L131)
  (sums M0's independent A/E/T channel evidences), and
  [`log_bayes_factor`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/stepping_stone.py#L134-L143).

* [`run_evidence_ladder.py`](https://github.com/avivajpeyi/testing_sgal_wdm_fit/blob/37c167b/run_evidence_ladder.py) —
  a resumable parallel driver: launches one `posterior_time_domain.py --likelihood-beta`
  job per rung, skips rungs whose archive already exists, and calls
  `aggregate_rungs` on the result.

* `response_template.py` — the known geometric TDI response `T_c(t, f)`:
  `tdi_response_power` sums `|M_cj|^2` over the six single links in frequency
  chunks, `normalized_template` clips its zeros and sets its geometric mean to
  one, `log_log_curvature`/`flattening_metrics` quantify what dividing by it
  buys, and the CLI writes a template sidecar for archives generated before it
  existed. Consumed by `realistic_data.py` (which archives it) and by
  `realistic_m0_study.py --response-normalize`.

* `response_spline_study.py`, `plot_response_spline_study.py` — the
  raw-vs-normalized A/B. Maximum likelihood on the same tensor-product basis with
  no penalty, so the comparison is a property of the basis and needs no sampler;
  scores with `surface_metrics` from `realistic_m0_study.py` so the numbers are
  comparable with the posterior study.

* `demo_m1.py`, `robustness_study.py` — retained coefficient-domain studies;
  not part of the active time-domain path, but not dead: `demo_m1.py` supplies
  `_m0_surface`/`fit_m0` to `tests/test_demo_m0.py` and
  `_surface_from_fit`/`fit_m1` to `robustness_study.py`, whose own output feeds
  `docs/ROBUSTNESS_STUDY.md` and the tracked `results/robustness/` summary.

* Tests live in `tests/`, one file per module exercised:
  `test_model.py`, `test_demo_m0.py`, `test_time_domain_demo.py`,
  `test_stepping_stone.py`, `test_realistic_m0_study.py`,
  `test_response_template.py`, `test_response_spline_study.py`,
  `test_response_template_physics.py`. The last four need no inference package
  (the physics one skips itself without `backgrounds` and `lisaorbits`); the
  others import `tv_pspline_psd`.

## Realistic anisotropic-response data

`time_domain_demo.py` uses an analytic *separable* foreground: a tabulated
scalar annual envelope applied identically to A/E/T. `realistic_data.py`
replaces it with the real thing,

```text
S_c(t, f) = N_c(t, f) + R_c(t, f) * S_h(f)
```

where `R_c` is the AET response kernel obtained by integrating a Milky Way
density skymap against the true anisotropic single-link response on Keplerian
orbits, and `N_c` comes from the analytic OMS and test-mass models through the
matching TDI transfer functions. The annual modulation is now a *consequence*
of the orbit and the sky distribution.

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/realistic_data.py \
  --years 1.0 --nt 256 --map-nside 16 \
  --output-dir sgal_fit/results/realistic_1yr
```

Needs the `backgrounds` package (`uv pip install backgrounds`); `healpy`,
`lisaorbits` and `lisagwresponse` come with it. One year takes about 35 s.

The five stages, and where each one lives:

| Stage | What it produces | Code |
| --- | --- | --- |
| 1. sky | amplitude map `A = sqrt(P / sum P)`, `nside 32 -> 16` | `build_skymap` |
| 2. orbits | Keplerian orbit file covering the *padded* window | `write_orbits` |
| 3. galactic response | `R_c(f, t)` on 128 log freqs x 65 times, sky-integrated | `response_grids` |
| 4. instrument | `N_c(f, t)` analytically on every grid it is asked for | `analytic_noise_diagonal` |
| 5. response | known geometric factor `T_c(t, f)` on the WDM grid | `response_template.py` |
| 6. synthesis | overlap-add with a sqrt-Hann window, hop = 4 WDM pixels | `synthesize` |

Stage 4 used to log-interpolate the instrument diagonal from 1024 frequencies.
Near `0.06 Hz` those are `4e-4 Hz` apart and a TDI null is an order of magnitude
narrower, so interpolation displaced every null by up to half a grid step;
`--noise-frequency-mode exact` (the default) evaluates it analytically instead,
at each segment's own time, and `interp` restores the old behaviour.
`response_grids` still builds the 1024-frequency grid, which `interp` mode and
`plot_data_generation.py` use. Note the
matching limitation of stage 6: a segment is only `2 * segment_pixels` WDM time
pixels long, so the synthesis cannot realize a notch six decades deep and a few
channels wide. Inside a null core the data are a synthesis floor rather than the
injected spectrum, which is why `synthesis_noise_ratio` is measured only where
the known response is within a factor of two of its own median.

`plot_data_generation.py` draws the intermediate product of each stage — the
skymap, `R_c(f)`, the time-normalized `R_A(f, t)` that the modulation actually
comes from, `N_c(f)` with its nulls, the local target spectrum, and the COLA
window. The response is cached in an `npz` beside the figures.

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/plot_data_generation.py \
  --output-dir sgal_fit/results/diagnostics
```

The archive uses the same schema as `time_domain_demo.py`, so
`posterior_time_domain.py` reads it unchanged, and it additionally stores
`galactic_target` and `noise_target`: the exact injected surfaces, which make
the truth comparison unambiguous.

| Property | analytic | anisotropic response |
| --- | --- | --- |
| annual modulation range | `7.0` (tabulated) | `3.30` (from the orbit) |
| A/E modulation phase | identical | slightly offset |
| T-channel foreground | same as A | `5.9e-6` of A (near-null) |
| instrument TDI nulls | none | deep, above `2e-2 Hz` |
| foreground / instrument peak | ~`60` | `13.2` |

### Things that will bite you

* **`lmin` must be positive.** The density-map line-of-sight integral divides
  by distance; `lmin=0` returns an all-NaN map that then propagates silently
  through `np.sqrt`.
* **Score the synthesis with a mean, not a median.** A single realization's
  coefficient power is `chi^2_1` about its target and the median of `chi^2_1`
  is `0.4549` of its mean, so a median reads as a spurious factor of two.
* **The WDM calibration enters as `1/K`.** Estimating it from one white channel
  gives only `nt` samples per frequency, and Jensen biases the reciprocal high
  by about `2/nt` — 6% at `nt=32`. The generator accumulates >=1024 samples.
  The same bias sits at the `0.8%` level in `time_domain_demo.py` at `nt=256`.
* **Physical scaling versus the `1e-30` log floor.** Real TDI spectra are
  ~`1e-40`, and the inference guards its logs with an absolute `1e-30` floor.
  Unnormalized, that clamps the binning pilot flat (log range `17.6` -> `0.5`).
  The generator divides by a recorded `psd_scale`; the floor itself is still
  scale dependent and is a trap for any future physically-scaled archive.

### M0 on it: fine below the nulls, blind above

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/realistic_1yr/time_domain_arrays.npz \
  --output-dir sgal_fit/results/posterior_realistic_1yr_m0_A \
  --model m0 --m0-channel 0 --n-warmup 500 --n-samples 500

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/plot_realistic.py \
  --data sgal_fit/results/realistic_1yr/time_domain_arrays.npz \
  --m0-dir sgal_fit/results/posterior_realistic_1yr_m0_A \
  --output sgal_fit/results/diagnostics/realistic_1yr.png
```

M0 converges (0 divergences, R-hat `0.999`) on a 252-by-894 grid — the adaptive
partition grew from 356 bins because the confusion knee needs finer resolution.

| Band [Hz] | rms log ratio | max \|log\| |
| --- | --- | --- |
| `1e-4` – `1e-2` | 0.10–0.11 | 0.38 |
| `1e-2` – `2e-2` | 0.149 | 0.515 |
| `2e-2` – `4e-2` | 1.1–1.3 | 7.90 |
| `5.5e-2` – `6.5e-2` | 4.67 | 11.85 |
| `8e-2` – `1e-1` | 1.269 | 4.25 |

Below `2e-2 Hz` M0 is excellent across the whole confusion region. Above it the
fit misses by up to `1e5`: at `6.02e-2 Hz` it returns `4.28` where the data is
`4.3e-5`. Those are the **TDI transfer nulls** — near-zeros several orders deep
and narrow in log-frequency, which a smooth log-P-spline cannot represent. The
old analytic instrument spectrum has structure but no zeros, so this was
invisible until the response was computed properly.

**Aggregate whitening does not catch it.** Mean `z^2 = 1.00003` because the null
channels are 0.4% of cells; the frequency-resolved deviation is `319 sigma`.

Use `--fmax` to keep the nulls out of the likelihood:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/realistic_1yr/time_domain_arrays.npz \
  --output-dir sgal_fit/results/posterior_realistic_1yr_m0_A_band \
  --model m0 --m0-channel 0 --fmax 2e-2 --n-warmup 500 --n-samples 500
```

| M0 run | rms log, all | rms log, `<2e-2` | max \|log\| | ratio at the null |
| --- | --- | --- | --- | --- |
| 30 knots, full band | 1.694 | 0.1285 | 11.85 | `98978x` |
| 120 knots, full band | 0.664 | 0.1053 | 5.76 | `223x` |
| 30 knots, `--fmax 2e-2` | **0.1008** | **0.1008** | **0.358** | n/a |

Restricting the band improves the fit inside the confusion region and restores
exact tail calibration (`frac z^2>3.84` goes `0.0592 -> 0.0500`), because the
nulls no longer pull on the shared spline.

**More knots help but do not solve it.** Quadrupling the frequency knots buys
2.4 orders of magnitude at the null and halves the overall rms, yet still
leaves the null `223x` wrong, and `phi_freq` R-hat drifts to `1.044`. This is
the opposite of the earlier knot result on analytic data, where `10 -> 30`
knots took the confusion-knee misfit from `0.657` to `0.075` and essentially
solved it. The difference is that a confusion knee is steep but finite, while a
TDI null is a near-*zero*: no smooth basis in `log S` with log-spaced knots
represents it without knots placed deliberately at the null. Band restriction
is the cheap and effective answer; an explicit parametric null in the noise
model would be the principled one.

### Null-tolerant M0 surface demonstration

The full-band failure above asks the spline to reproduce near-zero null cores.
That is stricter than the M0 demonstration needs. `realistic_m0_study.py`
retains the `1e-4`--`1e-1 Hz` data product, excludes response-derived null
corridors in the controlled simulation, holds out every fifth WDM time row,
and reconstructs the posterior surface on the complete grid. Its hybrid
frequency basis places knots logarithmically below `0.01 Hz` and linearly above
it.

The preferred 8-time-knot, 60-frequency-knot run excludes `6.6%` of frequency
channels. On 50 held-out time rows it obtains non-null full-band log-RMSE
`0.105`, low-frequency log-RMSE `0.047`, centered temporal correlation `0.988`,
and recovered variation amplitude `0.997` of the injection. The low-frequency
held-out likelihood improves over a stationary training-data baseline by
`0.0342` per WDM cell. An independent E-channel repetition gives corresponding
values `0.107`, `0.050`, `0.985`, `1.027`, and `0.0351`, with zero divergences
in both channels. See
[`docs/REALISTIC_M0_STUDY.md`](docs/REALISTIC_M0_STUDY.md) for the experiment
matrix, mask sensitivity, commands, and interpretation.

### Splining in units of the known response

The residual above `0.02 Hz` in that study is the spline bending into TDI nulls.
Those nulls are determined by the orbit file, so `response_template.py` builds
the geometric factor `T_c(t, f)` they come from, and
`realistic_m0_study.py --response-normalize` (the default) divides the
coefficient powers by it, fits the smooth remainder, and multiplies it back
before scoring. Unlike the null mask this uses no injected truth: only the
orbits.

Measured on the A-channel one-year surface, the median log-log curvature the
basis must represent above `20 mHz` falls from `230` to `2.3e-4`, and the
dynamic range over the band from `3.1e13` to `7.5e6`. Below `3 mHz` nothing
changes — there are no nulls there. In a sampler-free maximum-likelihood A/B on
the same basis (`response_spline_study.py`), held-out log-RMSE over the retained
band improves from `0.0295` for the best raw configuration (`hybrid x 160`
knots) to `0.0160` for the normalized fit on plain `log x 40` knots, and raw
log-knot fits below `160` knots are worse than assuming stationarity while every
normalized fit beats it by `3.3--7.8x`. The posterior path has not yet been
run, because the sampler package is not in this workspace. See
[`docs/RESPONSE_NORMALIZED_SPLINE.md`](docs/RESPONSE_NORMALIZED_SPLINE.md).

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" sgal_fit/response_spline_study.py \
  --data sgal_fit/results/realistic_1yr/time_domain_arrays.npz \
  --output-dir sgal_fit/results/response_spline_study/a_1yr \
  --knot-counts 20 40 80 160 --strategies log hybrid --knots-time 8

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" sgal_fit/plot_response_spline_study.py \
  --run-dir sgal_fit/results/response_spline_study/a_1yr \
  --output sgal_fit/results/response_spline_study/response_spline_comparison.png
```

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

Run the full test suite before changing the inference code:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" -m pytest -q sgal_fit/tests/
```

Compile-check the study scripts:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" -m py_compile \
  sgal_fit/time_domain_demo.py \
  sgal_fit/calibrate_foreground_template.py \
  sgal_fit/smooth_wdm_template.py \
  sgal_fit/posterior_time_domain.py \
  sgal_fit/make_posterior_ci_figure.py \
  sgal_fit/diagnose_fit.py \
  sgal_fit/stepping_stone.py \
  sgal_fit/run_evidence_ladder.py
```

## Generate a one- or two-year realization

The simulator uses stationary instrumental input plus an orbit-modulated
Galactic input on a real multi-year time axis; it is not yet the final
time-varying-instrument simulation.

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/time_domain_demo.py \
  --years 1.0 --dt 5 --nt 256 --seed 20260728 \
  --output-dir sgal_fit/results/time_domain_1yr
```

For two years use `--years 2.0 --nt 512`, which keeps the same 1.43-day time
pixels and the same ~24.6k frequency channels.

### Choosing `dt` and `nt`

WDM gives `df = nt / (2 T)`, so the number of channels in the analysis band is
`2 T (f_max - f_min) / nt` and the total in-band cell count is `~0.2 T`
*regardless of* `dt` and `nt`. Two consequences:

* `dt = 5 s` puts Nyquist exactly at the `0.1 Hz` band edge, so it costs five
  times fewer samples than `dt = 1 s` and discards nothing.
* `nt` trades time resolution against channel count. `nt = 256` over one year
  (or `512` over two) gives 1.43-day pixels, which resolves the `k = 1..5`
  Digman & Cornish annual harmonics comfortably.

The saved archive contains calibrated WDM powers over `1e-4 <= f <= 1e-1 Hz`,
the per-frequency WDM calibration, and the `psd_to_power = 1/(2 dt)` constant
that converts an analytic PSD into the calibrated power convention. Signed
coefficients are not archived: only their squares ever enter the likelihood.
`metrics.json` reports `psd_to_power_measured_ratio`, which must stay close to
`1.0` — it is the end-to-end check that injection and calibration agree.

## Build matched independent calibration templates

Only needed for the **calibrated-surface** M1; the parametric M1 needs no
template. Calibration templates must be generated from the **same data
archive** used for inference: mixing a template built from one archive with
inference on a different one gives coherent amplitude offsets, because each
archive carries its own finite-simulation calibration array.

Generate independent Galactic and instrumental calibration means:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/calibrate_foreground_template.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --output sgal_fit/results/foreground_template_calibration/yr1_template_64.npz \
  --component galactic --n-realizations 64 --seed 20260801

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/calibrate_foreground_template.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --output sgal_fit/results/instrument_template_calibration/yr1_template_64.npz \
  --component instrument --n-realizations 64 --seed 20260802
```

Smooth each calibration mean in log variance while preserving its linear
mean. This reduces Monte-Carlo pixel noise without imposing a separable
Galactic model:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/smooth_wdm_template.py \
  --input sgal_fit/results/foreground_template_calibration/yr1_template_64.npz \
  --output sgal_fit/results/foreground_template_calibration/yr1_template_64_smooth.npz \
  --component galactic

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/smooth_wdm_template.py \
  --input sgal_fit/results/instrument_template_calibration/yr1_template_64.npz \
  --output sgal_fit/results/instrument_template_calibration/yr1_template_64_smooth.npz \
  --component instrument
```

## Run posterior fits

Run `M0` on the same realization. `--m0-channel` selects A/E/T (0/1/2); run it
three times for a per-channel comparison.

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --output-dir sgal_fit/results/posterior_1yr_m0 \
  --model m0 --m0-channel 0 \
  --n-warmup 500 --n-samples 500
```

`M0` uses the same adaptive frequency partition as `M1`, so both models see
every frequency channel and differ by their spectral model rather than by their
data volume. Passing `--m0-frequency-stride n` with `n > 1` restores the old
subsampling for comparison; the posterior surface is returned on the full
frequency grid either way, because the partition only reduces the likelihood
grid.

### Matching M0 and M1

Four things have to agree before an `M0`/`M1` comparison means anything. Three
are shared by construction: both models read the same trimmed `power` array
(`[2:-2, 4:-1]`), the same coefficient-variance calibration (`M0` receives
`sqrt(power)` and squares it internally; `M1` sums the same `power` per bin),
and the same adaptive bin partition.

The fourth is **not** automatic. `M0` fits one channel, while `M1` defaults to
all of A/E/T — and because `M1` shares `log_amplitude` and `f_knee` across
channels, its A-channel Galactic component borrows strength from E and T.
`M0` has nothing to share. Use `--m1-channels` to run the matched control:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --output-dir sgal_fit/results/posterior_1yr_m1_parametric_chanA \
  --model m1 --parametric-galactic --m1-channels 0 \
  --n-warmup 300 --n-samples 300
```

| One year, channel A | `M1` on A only | `M1` on A/E/T |
| --- | --- | --- |
| `A_gal` | `1.011 [0.999, 1.023]` | `1.002 [0.994, 1.010]` |
| `A_gal` interval width | `0.0234` | `0.0152` |
| `f_knee` interval width | `0.0111 mHz` | `0.0069 mHz` |
| Galactic max \|log ratio\| | `0.026` | `0.017` |
| total max \|log ratio\| | `0.034` | `0.035` |

Sharing the two Galactic parameters across three channels narrows their
intervals by about `1.5x`, close to the `sqrt(3)` an independent-data argument
predicts; it falls short because the instrument splines stay per-channel. The
**total**-spectrum recovery is unchanged (`0.034` against `0.035`), because the
A-channel total is dominated by A's own instrument spline either way.

So the `M0` versus `M1` total comparison below is *not* an artifact of the
channel asymmetry: matched on a single channel, `M1` still recovers the total
to `0.034` against `M0`'s `0.075`. The extra channels buy Galactic *parameter*
precision, which is exactly where `M0` has no counterpart at all. The default
stays A/E/T because that is the physically correct analysis; the single-channel
run is the control, not the headline.

Run the **parametric** `M1`. It needs no calibration template: the Galactic
component is the analytic RCL spectrum with a free amplitude and knee
frequency.

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --output-dir sgal_fit/results/posterior_1yr_m1_parametric \
  --model m1 --parametric-galactic --n-warmup 300 --n-samples 300
```

Run the **calibrated-surface** `M1` as the reference comparison:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --output-dir sgal_fit/results/posterior_1yr_m1_surface \
  --model m1 --n-warmup 300 --n-samples 300 \
  --template independent_calibrated \
  --template-file sgal_fit/results/foreground_template_calibration/yr1_template_64_smooth.npz \
  --galactic-surface-template
```

The posterior archive stores pointwise 5%, 50%, and 95% bands for the total,
instrumental, and Galactic surfaces, along with the realized adaptive
frequency-bin boundaries.

### Stepping-stone evidence (M0 A/E/T versus joint M1)

`stepping_stone.py` makes temperature rungs independent jobs.  It writes and
consumes only the untempered Whittle log likelihood; priors, including M1's
normalized spline-roughness prior, are not tempered.  Start with a pilot
ladder, then refine it after inspecting adjacent-rung agreement:

The reported values omit the common data-only Gaussian normalisation already
omitted by the Whittle models.  They are therefore suitable for the matched
M0-versus-M1 log Bayes factor, not for quoting an absolute log evidence.

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" sgal_fit/stepping_stone.py ladder \
  --n-steps 30 --alpha 0.3
```

For every listed `BETA`, run four jobs with separate output directories: three
independent M0 channel fits and one joint M1 fit.  The M1 command below uses
the parametric foreground; replace its template arguments with the exact M1
variant being compared.

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --model m0 --m0-channel 0 --likelihood-beta "$BETA" \
  --output-dir "sgal_fit/results/evidence/m0_a/beta_$INDEX"

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" sgal_fit/posterior_time_domain.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --model m1 --m1-channels 0 1 2 --parametric-galactic \
  --likelihood-beta "$BETA" \
  --output-dir "sgal_fit/results/evidence/m1/beta_$INDEX"
```

Repeat the M0 job with `--m0-channel 1` and `2`.  Each job writes
`log_likelihood_samples.npz` containing the beta and chain-by-draw untempered
log likelihood.  Aggregate each model, combine M0's independent A/E/T
evidences, then compare it with M1:

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" sgal_fit/stepping_stone.py aggregate \
  sgal_fit/results/evidence/m1/beta_*/log_likelihood_samples.npz \
  --output sgal_fit/results/evidence/m1.json

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" sgal_fit/stepping_stone.py aggregate \
  sgal_fit/results/evidence/m0_a/beta_*/log_likelihood_samples.npz \
  --output sgal_fit/results/evidence/m0_a.json

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" sgal_fit/stepping_stone.py combine \
  sgal_fit/results/evidence/m0_{a,e,t}.json \
  --output sgal_fit/results/evidence/m0_joint.json

PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" sgal_fit/stepping_stone.py compare \
  --m1 sgal_fit/results/evidence/m1.json \
  --m0 sgal_fit/results/evidence/m0_joint.json
```

Do not interpret the Bayes factor unless all rungs pass sampler diagnostics,
the forward/reverse stepping-stone estimates agree within their Monte-Carlo
uncertainty, and a refined or shifted ladder gives a compatible result.

### Results

Injected `A_gal = 1.0`; the injected knee is the tabulated RCL value for the
run duration, so it differs between the one- and two-year rows. Intervals are
5--95%.

| Fit | `A_gal` | `f_knee` / Hz (truth) | div. | max R-hat |
| --- | --- | --- | --- | --- |
| 1 yr, M1 parametric | `1.002 [0.994, 1.009]` | `2.148e-3 [2.144, 2.151]e-3` (`2.15e-3`) | 0 | 1.014 |
| 1 yr, M1 calibrated surface | `0.996 [0.991, 1.001]` | fixed | 0 | 1.018 |
| 2 yr, M1 parametric | `1.005 [0.997, 1.012]` | `1.734e-3 [1.731, 1.737]e-3` (`1.73e-3`) | 0 | 1.021 |

M0 on channel A converged with zero divergences on a 252-by-385 grid at one
year and 508-by-385 at two years.

## Fit diagnostics

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/diagnose_fit.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --m1-dir sgal_fit/results/posterior_1yr_m1_parametric \
  --m0-dir sgal_fit/results/posterior_1yr_m0 \
  --output sgal_fit/results/diagnostics/1yr_m1_parametric.png
```

Six panels, plus a JSON summary of the same numbers:

* **Whitening histogram.** `z^2 = w^2 / S_median` against `chi^2_1`. Squared
  coefficients are used because the archive stores no signs; for a zero-mean
  Gaussian the sign carries no calibration information.
* **Whitening vs time.** The panel that matters for a year-long run: a
  mis-phased, mis-scaled, or absent annual envelope shows up as a ramp or an
  oscillation instead of a flat line at one. Each model gets its **own**
  sampling band, because M0 is fitted on a strided grid and averages 64 times
  fewer cells per row; against a single band its extra scatter reads as a model
  defect when it is only a count difference.
* **Whitening vs frequency**, **Galactic power vs time** (posterior against the
  realized foreground, channel-count weighted so both sides are the same
  quantity), **the `(A_gal, f_knee)` joint posterior**, and **the realized
  foreground share**, which bounds the band where any component split is
  identifiable at all.

Deviations are reported in units of each model's own sampling sigma. The
expected maximum over `n_time` rows is about 3 sigma.

| Quantity | 1 yr | 2 yr | expected |
| --- | --- | --- | --- |
| M1 mean `z^2` | `1.00000` | `1.00002` | `1` |
| M0 mean `z^2` | `0.99986` | `0.99986` | `1` |
| M1 fraction `z^2 > 3.84` | `0.0502` | `0.0502` | `0.05` |
| M1 max time-row deviation | `3.2 sigma` | `2.8 sigma` | `~3 sigma` |
| M0 max time-row deviation | `2.8 sigma` | `3.1 sigma` | `~3 sigma` |
| M1 max frequency-bin deviation | `6.1 sigma` | `5.6 sigma` | `~3 sigma` |

M0 and M1 whiten equally well in time once each is compared against its own
sampling scatter. The one genuine misfit is spectral: a handful of M1 bins
below about `4e-4 Hz` sit at five to six sigma, at the low-frequency edge where
the adaptive binning is finest and the foreground is steepest.

## Component decomposition figure

```bash
PYTHONPATH="$SGAL_PATH" "$SGAL_PYTHON" \
  sgal_fit/make_posterior_ci_figure.py \
  --data sgal_fit/results/time_domain_1yr/time_domain_arrays.npz \
  --m1-dir sgal_fit/results/posterior_1yr_m1_parametric \
  --m0-dir sgal_fit/results/posterior_1yr_m0 \
  --output sgal_fit/results/diagnostics/1yr_components.png

mkdir -p sgal_fit/build
tectonic --outdir sgal_fit/build sgal_fit/docs/sgal_method.tex
```

All reference curves are the **analytic** injected spectra converted with the
archive's `psd_to_power`. That is exact and noise free, so it replaces the
older choice between a single noisy realization and a Monte-Carlo calibration
template; no `--galactic-template` or `--instrument-template` is needed any
more. `psd_to_power_measured_ratio` in the data metrics is the end-to-end check
that the conversion holds.

Four panels: the decomposition itself (data, `M0` total, `M1` total, and the
`M1` instrument and Galactic components, each with a 90% band against its
analytic truth); total-spectrum recovery; component recovery restricted to
where each component is at least 3% of the total; and the Galactic spectrum at
the annual-envelope maximum and minimum against the stationary instrument.

| Max \|log(posterior / truth)\| | 1 yr | 2 yr |
| --- | --- | --- |
| `M1` total | `0.035` | `0.022` |
| `M0` total | `0.075` | `0.045` |
| `M1` Galactic, where it is >= 3% of total | `0.017` | `0.022` |
| `M1` instrument, where it is >= 3% of total | `0.155` | `0.117` |

`M1` recovers the total to a few percent and the Galactic component to about
2% over `1.2e-4` to `4.4e-3 Hz`. The instrument is the weakest component, off
by up to 17% at low frequency where the foreground dominates — the same
conclusion the coefficient-domain study reached, now on a real annual baseline.

### M0: knots, not binning

`M0` originally missed the total spectrum by a factor of two between `1e-3`
and `4e-3 Hz`, right at the confusion knee. Two candidate causes were the
stride-64 subsample and the ten log-spaced frequency knots. Running both
changes separately on the same one-year realization settles it:

| `M0` configuration | max \|log(total / truth)\| | mean `z^2` |
| --- | --- | --- |
| stride 64, knots `(8, 10)` | `0.657` (`1.93x`) | `0.9986` |
| adaptive bins, knots `(8, 10)` | `0.649` (`1.91x`) | `0.9999` |
| adaptive bins, knots `(16, 30)` | `0.075` (`1.08x`) | `0.9999` |

**The knots were the whole story.** Adaptive binning alone changed the knee
misfit by under two percent; it is still worth having, because it removes the
64-fold data-volume gap against `M1` and does fix the pointwise calibration
(`mean z^2` from `0.9986` to `0.9999`). Raising the knots to `(16, 30)` cut the
misfit by a factor of nine at the same likelihood-grid cost, because the
confusion knee is a near-vertical `tanh` cliff (`gamma = 1680`) that ten
log-spaced knots simply cannot resolve.

So an agnostic spline **can** follow the confusion knee; the earlier failure
was resolution, not model class. `M1` is still better on the total (`0.035`
against `0.075`), but by a factor of two rather than a factor of twenty, and
`M1`'s real advantage is that it also returns a calibrated component split
while `M0` returns only the sum. The defaults are now `(16, 30)` with adaptive
binning; `--m0-knots-time` and `--m0-knots-freq` reproduce the old settings.

## Important interpretation notes

* **WDM sidelobe leakage is negligible at the production settings, but check
  it after changing `nt`.** The injected Galactic series has *exactly* zero
  power above roughly `1e-2 Hz`, because the RCL `tanh` factor underflows, so
  any Galactic power measured there is transform leakage from the `1e5` times
  larger low-frequency foreground.  With the two WDM edge rows trimmed it is
  about `1e-25` of the instrument level at one year with `nt = 256`, i.e.
  absent.  At the much coarser `nt = 32` used by the old pilot it reaches
  `3e-3`, and *without* trimming the edge rows it reaches a few percent.  The
  parametric model cannot represent leakage at all, so re-measure this whenever
  `nt` or the band changes.
* **The parametric M1 needs an explicit initialization.** The free knee
  frequency sits on a `tanh` cliff of width `1/gamma`, and NUTS started from
  the prior collapses its step size long before it finds the mode: an early
  run reported `A_gal = 1.1e-3`, `f_knee = 0.52 Hz`, and R-hat `750`, at a
  log-likelihood `2.6e7` *below* the value at truth.  The fit is initialized
  from the tabulated knee and a least-squares spline through the observed mean
  log power.  A collapsed amplitude with a runaway knee is this failure mode,
  not evidence against the model.
* A posterior with zero divergences can still be scientifically wrong if the
  calibration surface, binning, or data provenance is mismatched.
* The current M1 intervals are conditional on a fixed calibration template;
  they do not yet include template Monte-Carlo uncertainty.
* Low frequencies are intrinsically difficult for the instrumental component
  when Galactic power dominates. A good total fit does not imply a good
  component split.
* Do not compare a posterior to one noisy coefficient-power realization as if
  it were the true variance. Use an independent expected WDM variance surface.
* The instrumental noise is stationary in both the simulator and `M1`. The next
  model-development step is time-varying instrumental noise with
  posterior-predictive validation over multiple seeds.
* **Results from before 2026-07-28 used a mis-normalized injection.**
  `_colored_series` realized twice the requested one-sided PSD, because both
  the real and imaginary draws were given the full `n S / (2 dt)` variance
  instead of half of it each. Both components were scaled equally, so component
  *ratios*, `A_gal` against a calibrated template, and every whitening check
  remain valid; only comparisons against an absolute analytic PSD were wrong.
  The pilot's `dt = 1 s` hid the factor entirely.
  `test_time_domain_demo.py` now pins the injected PSD.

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
* [`docs/RESPONSE_NORMALIZED_SPLINE.md`](docs/RESPONSE_NORMALIZED_SPLINE.md): dividing
  by the known TDI response before splining — curvature and held-out error tables,
  and the generator fix it required.

## Results and provenance

`results/` is generated output, not source code. Large archives and figures are
ignored by Git; regenerate them with the commands above. Never combine a data
archive, calibration template, and posterior directory from different seeds:
the archive records the WDM grid and calibration array used by all three.

`demo_m1.py` and `robustness_study.py` are retained coefficient-domain studies
used by tests and by the historical robustness notes. The active time-domain
inference entry point is `posterior_time_domain.py`.
