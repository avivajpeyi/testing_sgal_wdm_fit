# Robustness study design

> **Superseded.** This design and its results belong to the analytic separable
> foreground, which `sgal_method.tex` no longer reports. Kept for provenance;
> the live robustness result is the seed campaign in `REALISTIC_M0_STUDY.md`.

## Scientific question

Does annual Galactic modulation identify the Galactic amplitude when the
instrumental spectrum is a flexible P-spline, and how quickly does that result
degrade with foreground strength, spline flexibility, or a wrong modulation
template?

The intended takeaway is conditional: the matched annual template should
identify the Galactic scale, while component recovery may remain poor in
foreground-dominated bands. Template mismatch must be visible as bias or worse
predictive fit rather than hidden by the total spectrum.

## Design

The coefficient-domain experiment uses paired Gaussian draws for every model
comparison. It crosses three injected Galactic scales with three instrumental
spline settings and 12 seeds. At the baseline spline setting it also fits a
30-day phase error, the E-channel envelope against A-channel data, and a
stationary foreground. Every row records optimization status, Galactic scale
error, Galactic/instrument/total surface errors, whitening calibration, and
the objective difference from the paired matched fit.

This is a pre-posterior identifiability study. It deliberately does not turn
optimization curvature into Bayesian uncertainty or a detection claim.

## Figure contract

* Surface: reproducible static PNG suitable for the repository and manuscript
  discussion; row-level and summary CSV files remain the numerical source.
* Panel (a): uncertainty/benchmark view of recovered versus injected Galactic
  scale, with 10--90% repeated-seed intervals and a one-to-one reference.
* Panel (b): distribution/benchmark view of modulation-template mismatch at
  unit injected scale.
* Panel (c): heatmap of median absolute log-scale error across strength and
  spline flexibility.
* Panel (d): relationship view separating total-PSD prediction error from
  instrumental-component error.
* Palette: blue-root hierarchy for spline flexibility, restrained orange and
  neutrals for misspecification; marker shape and open fills supplement color.
* QA: inspect the exported PNG at full resolution; labels, reference lines,
  distributions, and sample size must remain explicit.

## Interpretation gates

Optimization success must be 100% for a condition to be interpreted. Median
absolute log Galactic-scale error below 0.15 is a useful matched-oracle result,
not a coverage statement. Total and component errors are always reported
separately. Misspecified fits are stress tests and are never pooled into the
matched recovery result.
