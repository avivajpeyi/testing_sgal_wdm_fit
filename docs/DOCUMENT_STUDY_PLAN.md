# Results-led plan for the SGal note

## Aim

Turn `sgal_method.tex` into a short working note organized around one question:

\[
S_c(t,f)=S_{\mathrm{noise},c}(t,f)+S_{\mathrm{gal},c}(t,f),
\qquad
S_{\mathrm{gal},c}(t,f)=A_{\mathrm{gal}}G_c(f)r_c(t,f).
\]

The main text should contain only the model needed to read the figures, the
study design, the current result, and the limitations. Detailed likelihood,
prior, and covariance material can move to an appendix. Every result statement
must point to a plotted or tabulated diagnostic.

## Literature conventions to adopt

The figure sequence follows four useful patterns in the LISA literature.

* Robson, Cornish, and Liu plot instrumental, Galactic-confusion, and combined
  sensitivity curves together and emphasize that their confusion curve is a
  time average. We should likewise show the one-dimensional frequency
  components before introducing the time-dependent surface:
  [arXiv:1803.01944](https://arxiv.org/abs/1803.01944).
* Edlund et al. treat the Galactic foreground as a one-year cyclostationary
  process. This motivates showing both the annual envelope and time-resolved
  power rather than reporting only a stationary PSD:
  [arXiv:gr-qc/0504112](https://arxiv.org/abs/gr-qc/0504112).
* Digman and Cornish show the A/E annual envelopes, spectra at selected
  observing times, and whitened residual power for constant versus
  cyclostationary fits. We should adopt all three diagnostics:
  [arXiv:2206.14813](https://arxiv.org/abs/2206.14813).
* Baghi et al. separate a parametric stochastic signal from flexible spline
  noise and report component PSD posteriors, spline reconstruction error, and
  repeated-realization performance. This is the closest statistical precedent
  for our parametric-Galaxy/non-parametric-noise split:
  [arXiv:2302.12573](https://arxiv.org/abs/2302.12573).

The A/E/T extension should be presented as later work. Published spectral
separation studies use the different channel responses, including the
instrumental information in T, rather than assuming one identical scalar
foreground in every channel:
[arXiv:2105.06793](https://arxiv.org/abs/2105.06793).

## Proposed main-text structure

Target length: four to six pages plus an optional technical appendix.

1. **Question and model** — one short paragraph and the additive equation.
2. **Inputs** — define \(G_c(f)\), \(r_c(t,f)\), channel, observation duration,
   and coefficient-variance calibration.
3. **Oracle experiment** — explain the simulated coefficient grid, stationary
   noise spline, fixed Galactic shape/modulation, and fitted amplitude.
4. **Current result** — component plots and repeated-seed recovery, with a
   prominent statement that total recovery is stronger than instrumental
   component recovery.
5. **Robustness** — foreground strength, spline flexibility, and modulation
   mismatch.
6. **Next tests** — posterior coverage, end-to-end WDM simulation, then A+E.

The current detailed sections on full covariance, priors, and sampler criteria
should be retained in a compact appendix rather than interrupting the result.

## Core figure set

### Figure 1 — Model ingredients: \(G_c(f)\) and \(r_c(t,f)\)

Two panels:

* **Frequency panel:** log-log curves of \(S_{\mathrm{noise}}(f)\),
  \(G_c(f)\), and their time-averaged sum. State whether the y-axis is physical
  PSD or calibrated WDM coefficient variance. Mark the fitted frequency range.
* **Time panel:** normalized \(r_A(t)\) and \(r_E(t)\) over one year, with a
  horizontal line at one. If the first fit uses A only, make A visually primary
  and E a dashed reference.

This figure establishes the spectral overlap, annual leverage, channel
dependence, positivity, and unit-mean normalization before any fitted surface
is shown.

### Figure 2 — The observed total surface \(S(t,f)\)

Use a three-panel row on identical time/frequency axes:

1. injected \(\log_{10}S_{\mathrm{tot}}(t,f)\);
2. fitted \(\log_{10}\widehat S_{\mathrm{tot}}(t,f)\);
3. \(\log_{10}(\widehat S_{\mathrm{tot}}/S_{\mathrm{tot}})\).

Time should be in years and frequency in mHz. Use a log-frequency axis if the
rendering supports it; otherwise label the nonuniform frequency pixels
explicitly. Truth and fit must share one color scale. The ratio panel should
use a centered diverging scale with fixed limits across studies.

Do not use raw \(w_{nm}^2\) as the fitted-surface comparison: one coefficient
power is intrinsically noisy. If shown, place it in a small context panel or
supplement and label it as a realization.

### Figure 3 — Recovered components

Use a \(2\times3\) grid:

| Component | Truth | Fit | Log ratio |
|---|---|---|---|
| \(S_{\mathrm{gal}}(t,f)\) | injected | recovered | \(\log_{10}(\widehat S_{\mathrm{gal}}/S_{\mathrm{gal}})\) |
| \(S_{\mathrm{noise}}(t,f)\) | injected | recovered | \(\log_{10}(\widehat S_{\mathrm{noise}}/S_{\mathrm{noise}})\) |

Use one shared truth/fit color scale within each row, not across the two
components. If M1 assumes stationary instrumental noise, repeat the
frequency-only curve down time so the structural assumption is visually
obvious. The caption must report total, Galactic, and instrumental log-RMSE
separately.

Add contours of
\[
q_{\mathrm{gal}}(t,f)=
\frac{S_{\mathrm{gal}}(t,f)}{S_{\mathrm{tot}}(t,f)}
\]
at 0.1, 0.5, and 0.9, or put \(q_{\mathrm{gal}}\) in a companion panel.
This shows where a component error is scientifically meaningful and where the
subdominant component is weakly identified.

### Figure 4 — One-dimensional decomposition slices

This is the most readable component check and should accompany the heatmaps.

* At three frequencies spanning the confusion-dominated, crossover, and
  instrument-dominated regimes, plot total, Galactic, and instrumental power
  against time.
* At the epochs of minimum and maximum \(r_c(t)\), plot the same components
  against frequency.
* Show truth as thin/dashed curves and the fit as solid curves. In the Bayesian
  study, replace single fitted curves with posterior medians and 90% credible
  bands.

Select the frequencies and epochs algorithmically from \(q_{\mathrm{gal}}\)
and \(r_c\); do not hand-pick unusually favorable slices.

### Figure 5 — Robustness and failure boundary

Retain the existing repeated-seed robustness information, but condense it to
the three panels most relevant to the note:

1. recovered versus injected Galactic amplitude with repeated-seed intervals;
2. total and component log-RMSE versus Galactic fraction or spline
   flexibility;
3. bias/predictive penalty under correct, phase-shifted, wrong-channel, and
   stationary modulation templates.

The main message should be that amplitude recovery alone is insufficient:
wrong modulation can leave a plausible amplitude while producing a poor
Galactic surface.

### Figure 6 — Predictive check

Compare the constant-Galaxy and cyclostationary fits using:

* a heatmap of whitened power \(w_{nm}^2/\widehat S_{\mathrm{tot},nm}\);
* its distribution against the expected \(\chi^2_1\) law;
* time- and frequency-lag correlations of whitened coefficients.

This follows the whitened-residual comparison used by Digman and Cornish.
It validates the total covariance model, not the physical decomposition; the
caption should say so.

## Study ladder

| Study | Question | Main output | Decision gate |
|---|---|---|---|
| S0: forward model | Are \(G_c\), \(r_c\), calibration, and the additive sum correct? | Figures 1–2, algebraic tests | Positive components, unit-mean \(r_c\), exact additive sum |
| S1: matched M1 | Can annual modulation separate a fixed-shape Galaxy from a stationary frequency spline? | Figures 3–4, repeated seeds | Unbiased amplitude and acceptable component errors where each component contributes |
| S2: flexibility/strength | When does the spline absorb Galactic power? | Figure 5 | Report the failure boundary across knots, smoothing, and injected scale |
| S3: modulation mismatch | What happens with phase, channel, harmonic, or shape errors? | Figure 5 plus selected surfaces | Bias and surface error are detectable; no reliance on amplitude alone |
| S4: duration/resolution | Is the annual envelope identifiable for partial-year and different WDM grids? | Recovery versus duration/resolution | No promotion if partial-year drift is confounded with modulation |
| S5: end-to-end WDM | Does a time-domain foreground retain the assumed local diagonal variance after transformation? | Figures 2–6 | Calibrated whitening and acceptable neighboring-pixel correlations |
| S6: Bayesian M1 | Are uncertainties and coverage calibrated? | Credible bands and coverage table | Repeated-seed coverage, two-chain diagnostics, no unresolved divergences |
| S7: A+E | Does response-informed joint fitting improve separation? | Small multiples for A/E | Replicated contraction and residual covariance support |

The paper should stop at the highest completed gate. A successful S1/S2 result
is an oracle coefficient-domain result, not yet an end-to-end LISA component
measurement.

## Current material that can populate the note now

The existing `results/m1_demo/demo_arrays.npz` already contains the grids and
truth/fit arrays needed for Figures 2–4:

* `time_cycles`, `freq_hz`, and `power`;
* `instrument_truth`, `galactic_truth`, and `total_truth`;
* `instrument_fit`, `galactic_fit`, and `total_fit`.

The existing robustness CSV and figure provide the inputs for Figure 5. Figure
1 can be generated from the same main-package functions already called by
`demo_m1.py`. Figure 6 needs a small plotting addition plus saved whitened
coefficients or their signed Gaussian realization.

## Plot and result data contract

Each figure script should read a saved result file rather than refit the model.
One result bundle should contain:

```text
time, frequency, channel, units, observation_duration
S_total_truth, S_total_fit
S_gal_truth, S_gal_fit
S_noise_truth, S_noise_fit
G_c, r_c
coefficient_or_power_data
posterior_intervals_if_available
seed, model_name, spline_settings, modulation_settings
```

Save manuscript figures as PDF and review copies as PNG. Use the same colors
throughout: total in dark neutral, Galactic in orange, instrumental in blue.
Truth/fit distinction should use line style as well as color. Surface plots
must have explicit colorbar units and panel labels.

## Implementation order

1. Add one plotting script that reads `demo_arrays.npz` and produces Figures
   1–4 without rerunning inference.
2. Add the whitened-power diagnostics and save the signed coefficient
   realization needed for Figure 6.
3. Revise `sgal_method.tex` into the results-led structure and include only
   Figures 1–5 initially.
4. Run the duration/resolution and modulation-shape studies.
5. Add Bayesian bands and coverage only after the posterior implementation is
   validated.

