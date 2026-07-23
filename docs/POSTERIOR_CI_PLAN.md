# Posterior bands and model comparison

The existing fits are penalized MAP fits. Their repeated-seed spread is useful
for a simulation study, but it is not a posterior credible interval. The next
figures should therefore be generated only after saving posterior draws.

The first two-chain smoke test confirmed this gate: with only 20 warmup and 30
draws, M1 had zero divergences but poor mixing, while M0 had divergences. Those
draws are retained only as a sampler diagnostic and are not valid CI input.

The corrected pilot uses the main package's conditioning path: calibration-
normalized coefficients, removal of two WDM edge rows and four low-frequency
plus one high-frequency edge channels, a centered 8-by-10 spline, and target
acceptance 0.95. On a 28-by-410 diagnostic grid, 300 warmup and 300 retained
draws in two chains gave M0 zero divergences with smoothing-precision R-hat
1.005 and 0.998. The corresponding M1 run had zero divergences and maximum
R-hat 1.007. These are the first valid pilot posterior draws; the raw 26k-
frequency-channel M0 invocation is a compilation/memory problem, not a knot
or model-identifiability result.

### Adaptive frequency-bin rerun

The M1 pilot now uses the package implementation
`tv_pspline_psd.inference.adaptive_frequency_bin_starts` with a pilot
log-variance range of 0.08 and a maximum width of 128 WDM channels. The
partition produces 369 contiguous bins rather than 128 equal-width linear
bins, with the realised starts/stops saved in the posterior archive.

For the time-domain realization, the rerun gives zero divergences, maximum
R-hat `1.010`, and Galactic amplitude `1.042 [1.022, 1.069]` (5--95%). The
previous equal-width run gave `1.199 [1.182, 1.215]`. The total-spectrum
median is close to the injected surface, while the component split remains
less precise where the Galactic foreground dominates. This strongly
implicates the previous coarse-bin approximation as a major source of bias;
the next validation is an independent WDM-template calibration and seed-level
coverage study.

### Independent-template check

`calibrate_foreground_template.py` generated 16 foreground-only time-domain
realizations with a separate seed, passed each through the WDM transform, and
saved their mean calibrated power surface. Fitting the original realization
with this fixed template gave zero divergences, maximum R-hat `1.007`, and
Galactic amplitude `1.050 [1.024, 1.069]` (5--95%). This agrees with the
adaptive fit using the realization-derived template (`1.042`), so template
reuse is not the dominant remaining source of the approximately 5% offset.
The remaining test is repeated fresh data realizations with this fixed
calibration template, to determine bias and credible-interval coverage.

### Separable versus WDM-surface foreground template

Two further diagnostics isolate the residual bias. With a separately
calibrated stationary instrument template held fixed, the separable
`G(f) r(t)` foreground form still gave amplitude `1.057 [1.044, 1.071]` for
a fresh realization. Replacing it with the independently calibrated full WDM
Galactic variance surface gave `1.021 [1.012, 1.030]`. Finally, the full WDM
surface combined with the three free stationary instrumental P-splines gave
`1.005 [0.992, 1.018]`, with zero divergences and maximum R-hat `1.010`.

Thus the current time-domain pilot supports the additive decomposition, but
does not support treating the WDM foreground as exactly separable in time and
frequency. The working M1 target should be
\(
S_c(t,f)=S_{\rm noise,c}(f)+A_{\rm gal}T_{\rm gal}(t,f),
\)
where the fixed orbital/template surface \(T_{\rm gal}\) is independently
calibrated in WDM space. A rank-one `G(f) r(t)` representation can remain a
diagnostic or an optional controlled approximation, but needs an explicit
approximation-error study before use in final inference.

## Models

\[
M_0:\quad \log S_{c}(t,f)=b_t(t)^T W_c b_f(f),
\]

independently for A/E/T, and

\[
M_1:\quad S_c(t,f)=\exp\{b_f(f)^T\theta_c\}
       +\exp(a)G(f)r(t).
\]

Both use the same calibrated WDM power likelihood. The Galactic shape and
orbital modulation are fixed; only `a` is inferred in `M_1`.

## Time-domain data path

`time_domain_demo.py` now synthesizes independent instrumental series and one
shared Galactic series, applies the package WDM transform, estimates the WDM
calibration from unit white noise, and saves powers over
`1e-4 <= f <= 1e-1 Hz`. This is the plumbing pilot; its compressed orbital
phase is not yet a full-year production simulation.

## Posterior implementation

1. Use the persisted powers and explicit WDM counts in the exact power/count
   likelihood.
2. Sample `M_1` with NUTS in spline coefficients and `a`; retain at least two
   chains and ArviZ diagnostics.
3. Sample `M_0` with the package tensor-product log-P-spline parameterization,
   keeping float64 and the same smoothing-prior convention.
4. Transform every retained draw to `S_total`, `S_noise`, and `S_gal` on the
   plotting grid. Plot the median and 90% credible interval, with truth shown
   separately for simulations.

## Figure contract

Every spectrum panel gets a posterior ribbon. Surface panels show a posterior
median plus a separate uncertainty panel (for example, pointwise 90% width or
truth coverage). Figure 3 is the M1 component diagnostic: its Galactic panels
show the fixed shape/modulation multiplied by posterior draws of `a`; its noise
panels show the three channel-specific posterior spectra.

Model comparison should report posterior predictive log score, held-out WDM
power calibration, total-surface error, Galactic-amplitude coverage, and
instrument-component error. A better total prediction does not by itself prove
that the physical split is correct.
