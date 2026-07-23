# Separating instrumental and Galactic confusion power

## Question and current boundary

We want to infer an additive coefficient-variance model

\[
 S_c(t_n,f_m) = S_{\mathrm{inst},c}(t_n,f_m)
                  + S_{\mathrm{gal},c}(t_n,f_m),
 \qquad
 w_{c,nm}\sim\mathcal N\{0,S_c(t_n,f_m)\},
\]

while retaining the existing total-PSD estimator as a valid product.  The
current tensor-product log-P-spline fit estimates only the total local
coefficient variance.  It is therefore appropriate for whitening and a
conditional likelihood, but it does not separately measure either physical
component.

This is a *separation/identifiability* investigation, not yet a claim that the
components can be measured in realistic data.

## Materials collected

### Existing repository support

* `tv_pspline_psd/model.py` implements the scalar WDM Whittle likelihood on
  `log S(t,f)` and hence has no additive component representation.
* `tv_pspline_psd/datasets/lisa_tdi.py` already generates independent
  instrumental and confusion time series and evaluates
  `S_inst(f) + r_c(t) S_gal(f)`.  The component truth is therefore available
  for controlled recovery tests.
* The same file contains the Robson--Cornish--Liu frequency fit and the
  Digman--Cornish annual power harmonics for **A and E**.  Its current
  `r_c(t)` is channel-specific; it is not a common A/E/T scalar envelope.
* `studies/paper_figures/scripts/make_lisa_ensemble.py` is the closest
  calibrated A+E WDM setup.  It has per-frequency WDM power calibration and
  an existing repeated-realisation/coverage workflow.
* `tv_pspline_psd/joint.py` has a multichannel likelihood only for a shared
  *coherent mean* (a resolved source).  It still assigns independent total
  PSD surfaces per channel, so it cannot identify a common stochastic
  foreground component or use cross-spectra.
* The Mojito validation work treats residual A/E/T correlations as a model
  check.  That is useful infrastructure, but its no-Galaxy data do not
  validate Galactic foreground covariance.

### Pinned predecessor and literature

The requested pinned TVPsplinePSD snapshot already framed the simulated data
as `S_inst(f) + m(u)^2 S_gal(f)` but only fitted the total surface.  The local
repository is its evolved descendant: the important new physical ingredient is
the Digman--Cornish A/E harmonic envelope rather than the predecessor's
synthetic raised cosine.

* Digman & Cornish (2022), [LISA Gravitational Wave Sources in a Time-Varying
  Galactic Stochastic Background](https://arxiv.org/abs/2206.14813), motivates
  annual, antenna-pattern-induced Galactic-background variation.
* Robson, Cornish & Liu's Galactic-binary work provides the basis for the
  time-averaged confusion spectral fit used by the simulator; see [Galactic
  binary science with the new LISA design](https://arxiv.org/abs/1703.09858).
* A recent foreground study independently emphasizes that a non-stationary
  Galactic model is needed for realistic data and describes the A/E
  low-frequency response approximation: [Pinto et al. (2025)](https://link.springer.com/article/10.1140/epjc/s10052-025-14616-w).

## Identifiability result to respect from the outset

For one channel, an unconstrained additive noise surface and an unconstrained
additive Galactic surface are non-identifiable: for any non-negative
`G(t,f) <= S_total(t,f)`, `S_inst = S_total - G` gives the same likelihood.
Making `G` parametric helps only to the extent that the instrumental model is
structurally excluded from reproducing that same shape.  A flexible
time-frequency P-spline can otherwise absorb the foreground exactly as
anticipated in the original notes.

Consequently, separation must be earned by testable structure:

1. Galactic power is annual/cyclostationary and positive, with a very
   low-dimensional harmonic representation.
2. Its frequency dependence has a restricted physical form or strongly
   regularised discrepancy from one.
3. Instrumental variation is constrained by a response/noise model and, when
   left non-parametric, is discouraged or explicitly projected away from the
   annual harmonic subspace.
4. Multiple channels add information only through a response/covariance model,
   not merely by declaring their foreground PSDs equal.

The last point changes the proposed A/E/T simplification: A and E already have
different tabulated modulation harmonics in this codebase.  T should initially
be used as an instrument-dominated/control channel only after checking its
foreground response and the full A/E/T covariance.  A model with independent
scalar likelihoods cannot exploit a stochastic foreground shared between
channels; that requires a positive-definite cross-channel covariance.

## Candidate model ladder

All quantities below are in **WDM coefficient-variance units**.  The existing
per-channel, per-frequency WDM calibration must be applied to each component;
physical PSD units must not be mixed directly with `w_nm**2`.

### M0: total PSD (benchmark, keep)

Fit the present `log S_c(t,f)` P-spline independently per channel.  It is the
predictive/whitening baseline and should not be portrayed as a component fit.

### M1: single-channel, stationary instrumental component

\[
 S(t,f)=\exp\{q_{\rm inst}(f)\}+S_{\rm gal,0}(f;\alpha)r(t;\beta).
\]

Use a frequency-only P-spline for `q_inst`, and begin with the published
frequency shape for `S_gal,0`: either fix all Robson--Cornish--Liu shape
parameters and fit a log amplitude, or fit amplitude plus one carefully chosen
shape parameter.  Parameterise modulation in log power,

\[
 r(t;\beta)=\exp\left[h(t;\beta)-\log\left\{T^{-1}\sum_n e^{h(t_n;\beta)}\right\}\right],
 \quad h(t)=\sum_{k=1}^{K}\{a_k\cos k\omega t+b_k\sin k\omega t\},
\]

so `r` is positive and has unit discrete mean.  Start with `K=5` and a prior
centred on the published A or E harmonics; do **not** introduce frequency-
dependent `a_k(f),b_k(f)` in the first fit.  This model establishes whether the
proposed decomposition can be recovered in the deliberately favourable case.

### M2: A+E response-informed diagonal model

Fit A and E jointly but retain their channel-specific published harmonic
centres and their own instrumental spectra.  Share only Galactic population
parameters where physics supports it (for example a common population
frequency shape before known response factors), and include known channel
response factors.  This is the first useful multichannel separation test.

### M3: covariance model (required before an A/E/T foreground claim)

For the channel vector `w_nm`, use

\[
 \mathbf w_{nm}\sim\mathcal N\{0,\;\mathbf C_{\rm inst}(t_n,f_m;\eta)
      + A_{\rm gal}(f_m;\alpha)\,\mathbf R_{\rm gal}(t_n,f_m;\beta)\}.
\]

`R_gal` is a Hermitian positive-semidefinite response/covariance matrix.  It
must reduce to the M2 channel auto-power laws when its off-diagonals are set to
zero.  First calibrate or simulate this matrix; do not infer an unrestricted
matrix in the same pilot.  The multivariate Whittle contribution is
`-1/2 [log|C| + w^T C^{-1} w]` per coefficient cell.  A Cholesky
parameterisation is the natural numerical implementation once the physical
response is fixed.

### M4: controlled instrumental non-stationarity

Only after M1--M3 pass: let `S_inst,c(t,f)` vary, but use a model based on
known transfer-function evolution and explicitly quantify its overlap with the
annual Galactic basis.  Candidate protections are an annual-harmonic
orthogonality constraint, a strongly informative prior on those instrumental
harmonic coefficients, or a physically predicted instrument surface plus a
small discrepancy spline.  A free tensor P-spline is not a component-separation
model.

## Investigation sequence and decision gates

| Phase | Deliverable | Gate to proceed |
|---|---|---|
| 0. Contracts | Write a model/data contract: channel convention, WDM calibration, observation duration, `T_obs` versus residual-foreground fit, and whether covariance is diagonal. | Component sum reproduces the simulator truth in coefficient units. |
| 1. Harmonic audit | Reproduce the A/E `r_c(t)` curves and compare free/log-harmonic and published-harmonic forms on the exact WDM time grid. | Positive, unit-mean power; no phase/time-origin ambiguity. |
| 2. M1 oracle ladder | Across multiple seeds: (a) known instrument, (b) unknown stationary instrument, (c) unknown instrument plus modest misspecification. | Galactic amplitude/modulation coverage and total-PSD whitening both calibrate; M1 beats M0 for components without degrading prediction. |
| 3. Flexibility stress test | Increase instrumental spline time freedom and allow wrong Galactic frequency shape/modulation. Run prior- and basis-sensitivity grids. | State the failure boundary rather than selecting a favourable prior. |
| 4. A+E pilot | Add response-informed A/E auto-power model; compare one-channel versus A+E posterior contraction and recovery. | Improvement is replicated over seeds and residual cross-channel diagnostics support the diagonal approximation. |
| 5. Covariance/T audit | Simulate or obtain A/E/T covariance, test positive-definite model, and assess T's foreground leverage. | Only then decide whether A/E/T belongs in the production model. |
| 6. Realistic data | Add resolvable-source subtraction/global-fit interface and non-Gaussianity/stationarity diagnostics. | No component claim without calibrated simulations matching these complications. |

## Required diagnostics and reporting

Each run should save the total, instrumental, and Galactic posterior surfaces;
the exact injected components; WDM calibration; priors; channel convention;
and sampler diagnostics.  Report, by frequency band and across seeds:

* component log-error, bias, credible-interval coverage, and posterior
  correlation between component amplitude and instrumental spline modes;
* total-surface whitening (`E[z^2]`, distribution, local time/frequency
  correlation) and held-out-time predictive score;
* harmonic amplitude/phase recovery and posterior predictive modulation;
* Bayes-factor or held-out predictive comparison **only** after prior
  sensitivity is documented;
* at least two chains, rank-normalised split R-hat, ESS, divergences, and
  finite covariance/Cholesky checks.  Divergences or missing finite R-hat
  block a scientific conclusion.

## First implementation slice (small and reversible)

1. Add an `sgal_fit` prototype that accepts already-calibrated single-channel
   WDM coefficients and implements M1 only.  Keep it separate from the public
   total-PSD API.
2. Reuse the existing simulator and create a deterministic, small-grid smoke
   test whose assertions are algebraic: positive components, exact total sum,
   unit-mean modulation, and finite likelihood/gradients.
3. Add a short multi-seed recovery script with fixed RCL shape and fixed
   Digman--Cornish modulation before freeing any parameter.
4. Make the first scientific pilot the M1 oracle ladder, not an A/E/T fit.

This order tests the estimand before introducing the substantially harder
covariance and realistic-foreground questions.

## Open decisions to resolve from materials, not assumptions

* Which definition of `S_gal,0` is appropriate after a particular resolved-
  source subtraction/global-fit stage?  The current RCL fit is a simulation
  baseline, not automatically a production prior.
* Is the local WDM diagonal approximation adequate at the chosen time/frequency
  resolution for a cyclostationary process?  Verify using coefficient
  covariance/Monte Carlo rather than relying on the slow-envelope statement.
* What physical A/E/T Galactic response and cross-spectral covariance should be
  used, and over which frequency range?  This must be supplied or calibrated
  before calling the Galactic contribution ``the same'' across channels.
* How much annual instrumental variation is expected from the TDI response in
  the intended data product?  This determines whether M4 is identifiable at
  all.
