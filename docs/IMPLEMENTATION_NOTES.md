# M1 implementation notes

This first slice is intentionally deterministic and NumPy-only.  It does not
pretend that the component posterior is solved; it makes the proposed
estimand executable and testable before adding NUTS.

## Code imported from the history, and what was adapted

The exact commit `e6de20eada057d13903c6c0f69a0598fc29b3b08` was inspected in a
temporary checkout.  Its `datasets/lisa.py` and later `datasets/lisa_tdi.py`
provide the RCL confusion fit and the decomposition
`S_inst + m(t)^2 S_gal`.  `sgal_fit/model.py` keeps the RCL shape but changes the
modulation interface to a normalized log-power Fourier envelope, matching the
proposed M1 inference parameterisation.  It accepts the instrumental component
as `log` variance so the eventual P-spline can be inserted without changing
the additive combination.

## Units contract

`rcl_galactic_psd` returns the physical PSD scale implied by its amplitude.
The WDM likelihood, however, consumes coefficient variance.  A future driver
must apply the existing per-frequency WDM calibration to *both* components,
then call `power_whittle_log_likelihood` on the calibrated sum.  The module
does not silently perform that conversion.

## What is covered now

The tests check positivity, discrete unit-mean modulation, additive surface
construction, invalid-grid rejection, and the power/count Whittle expression.
The next step is an M1 NumPyro wrapper with fixed RCL shape and fixed harmonic
centres, followed by a short multi-seed recovery pilot against the existing
LISA simulator.

## Standalone demo

`demo_m1.py` performs the fixed-shape/fixed-modulation oracle experiment with
one unknown Galactic scale and a stationary instrumental log-P-spline. It also
profiles the Galactic scale for a stationary control generated with the same
Gaussian draw. The contrast between the two profiles is the first direct test
of how much identifiability comes from annual modulation.
