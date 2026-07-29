# Current findings and next analyses

> **Superseded.** Every number below comes from the analytic separable-foreground
> pilot (`time_domain_demo.py`), which `sgal_method.tex` no longer reports. It is
> kept for provenance only. The live results are in `REALISTIC_M0_STUDY.md`.

## Robustness study update

The expanded paired study now contains 216 converged fits: 12 seeds, three
foreground strengths, three instrument-spline flexibility settings, and four
modulation assumptions at the baseline spline setting. Under the matched
A-channel template, the baseline recovered injected Galactic scales
`0.1, 0.3, 1.0` as medians `0.098, 0.292, 0.973`; the corresponding 10--90%
ranges were `[0.093, 0.102]`, `[0.284, 0.302]`, and `[0.957, 1.015]`.

The modulation stress test is discriminating. At unit injected scale, a
30-day phase error recovered scale `0.542` with Galactic-surface log-RMSE
`0.820`; using the E envelope against A data recovered an apparently plausible
scale `0.994` but still had Galactic-surface log-RMSE `0.185` and a paired
objective penalty of `32.6`. The stationary alternative collapsed against the
lower amplitude bound in most seeds. This demonstrates why amplitude recovery
alone is not an adequate validation metric.

All row-level results, grouped summaries, optimizer messages, a reproducibility
manifest, and PNG/PDF summary figures are in `results/robustness/`.

## What the first demo says

The fixed-shape, fixed-modulation M1 model is viable as an oracle baseline.
For 16 coefficient-domain realizations, the fitted Galactic scale was
`0.977 +/- 0.032` for an injected scale of `1.0` (range `0.939--1.065`).  The
stationary-Galaxy alternative instead assigned a mean scale of `0.252`, while
its penalized objective was worse by about `308` on average.  Thus the annual
modulation supplies strong separation information in this matched experiment.

The result is deliberately narrower than “both components are recovered.”
The mean total-surface log-RMSE was `0.064`, but the mean instrumental
log-RMSE was `0.97`.  In the displayed realization, the instrumental log-RMSE
falls from `1.12` over the full band to `0.20` where the instrument contributes
at least 10% of the mean total power.  Where Galactic power dominates, the
instrument spectrum is still weakly constrained and develops realization-
specific structure.  Good whitening or total-PSD recovery is therefore not
evidence of successful component recovery.

These are maximum penalized-likelihood results with the Galactic frequency
shape and A-channel annual modulation fixed to their generating values.  They
do not yet establish posterior coverage or robustness to model mismatch.

## Analyses to run next

1. **Flexibility grid:** vary instrumental spline knots and roughness penalty.
   Record Galactic bias, component RMSE, total RMSE, and the width of the
   Galactic-amplitude profile.  This directly maps when the spline starts
   absorbing the foreground.
2. **Foreground-strength grid:** repeat from subdominant to dominant Galactic
   scales.  Report component errors by instrument/foreground fractional-power
   bands rather than one full-band number.
3. **Modulation mismatch:** generate with the published A/E modulation and fit
   successively (a) the correct fixed curve, (b) free Fourier coefficients,
   (c) too few harmonics, and (d) a shifted time origin.  This tests whether the
   separation is data-driven or inherited from a fixed template.
4. **Duration and WDM resolution:** test partial-year, one-year, and multi-year
   observations and multiple WDM time resolutions.  Partial-year data may
   make a periodic foreground indistinguishable from smooth instrument drift.
5. **End-to-end WDM simulation:** replace independent coefficient draws with
   time-domain instrument plus foreground draws passed through the actual WDM
   transform and per-frequency calibration.  Check local coefficient
   correlations and likelihood calibration.
6. **Bayesian M1 posterior:** port the model to NumPyro, use at least two chains,
   and measure coverage across seeds.  The spline modes and Galactic amplitude
   correlation are a primary diagnostic, not merely a sampler nuisance.
7. **A+E before A/E/T:** use channel-specific A/E modulation and response.  Add
   T only after specifying its foreground response and checking whether a
   diagonal channel likelihood is adequate.

## Missing physics/statistics before a production claim

* residual confusion depends on observation duration and the resolved-source
  subtraction/global-fit stage;
* the foreground need not be exactly Gaussian or diagonal in WDM pixels;
* instrumental non-stationarity can overlap the annual harmonic subspace;
* A/E/T foreground auto- and cross-spectra are response-dependent rather than
  one identical scalar PSD;
* uncertainty in the RCL frequency shape and modulation coefficients must be
  propagated;
* posterior predictive whitening validates the total covariance, not the
  physical decomposition by itself.
