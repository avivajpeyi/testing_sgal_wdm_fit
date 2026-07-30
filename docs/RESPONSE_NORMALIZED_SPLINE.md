# Splining in units of the known response

## Question

`REALISTIC_M0_STUDY.md` ends on an admission: above `0.02 Hz` the fitted surface
misses by `0.117` in log while its posterior interval is `0.041` wide, because
"between the masked null cores the response oscillates finer than the basis
resolves". `79%` of the retained WDM cells are in that regime. The spline is
being asked to bend into cusps.

Those cusps are not unknown. They are the zeros of the transfer function from
the six single-link measurements to `A/E/T`, they sit at multiples of `c/(4L)`,
and they move only because the arm lengths breathe. The orbit file determines
them completely. So the question is whether to make the spline learn them at
all:

    S_c(t, f) = T_c(t, f) * S_c~(t, f)

Divide the coefficient powers by the known `T_c`, fit the spline to the smooth
remainder, multiply the response back. In the likelihood this is not a
transformation of the data at all — `log T_c` is a fixed offset on the log
surface, so it is the same model with a known intercept function, and both the
posterior mean and its quantiles shift by exactly `log T_c`.

## What the response is

`response_template.py` builds `T_c(t, f) = mean_j |M_cj(t, f)|^2` over the six
links, with `M = A_AET M_TDI` from `backgrounds.tdi`. Two properties matter:

1. **It is known, not oracular.** It needs the orbit file and nothing else: no
   noise amplitudes, no Galactic spectrum, no injected truth. This is the
   difference from the response-null mask, which is selected from the injected
   instrument surface and has to be labelled a simulation diagnostic.
2. **It is shared by the components that matter.** The total is
   `|M_oms|^2 S_oms + |M_tm|^2 S_tm + R S_h`, and the OMS and test-mass transfer
   matrices do *not* have the same zeros — the test-mass path carries an extra
   single-link delay factor. The factorization nevertheless holds where it
   counts: above `20 mHz`, where the nulls are deep, the OMS term dominates,
   and the band where the test-mass term dominates has no nulls in it, only a
   smooth power law. So `kind="oms"` is the correct normalizer and `kind="tm"`
   is not — median curvature above `20 mHz` is `2.2e-4` with OMS against `9.8`
   with test-mass and `230` unnormalized. The `p99` of `0.0199` rather than `0`
   in the table below is exactly this inexactness, and it is four to five orders
   of magnitude smaller than the cusp it replaces.

The template is clipped from below at `1e-8` of its channel maximum and
normalized to unit geometric mean. Both are free choices: the zeros are true
zeros, and the overall scale is degenerate with the spline intercept.

## What it does to the surface

A-channel, `results/realistic_1yr` (one year, `nt = 256`, `24625` channels from
`1e-4` to `0.1 Hz`). The quantity is `|d^2 log S / d(log f)^2|` — curvature in
log-frequency, which is what a log-knot basis pays for, and which a power law
gets for free.

| band | share of retained cells | median raw | median normalized | p99 raw | p99 normalized |
| --- | ---: | ---: | ---: | ---: | ---: |
| `f <= 3 mHz` | 3.1% | `2.13` | `2.10` | `18.2` | `18.0` |
| `3--20 mHz` | 18% | `4.47` | `0.219` | `38.7` | `39.0` |
| `f >= 20 mHz` | 79% | `230` | `2.3e-4` | `8940` | `0.0199` |

Dynamic range over the band falls from `3.1e13` to `7.5e6`.

Read the first row as carefully as the last: **in the foreground band nothing
changes**. There are no nulls below `3 mHz`, the response there is a clean `f^4`
power law which a cubic log-knot basis reproduces exactly, and the technique is
neutral. In the middle band the median improves twentyfold but the `p99` does
not, because what sets the tail there is the Galactic confusion knee — a real
feature of the signal, which no response normalization can or should remove.
Everything the technique buys is above `20 mHz` — which is where `79%` of the
cells are, and where the M0 study had its known failure.

## Does the fit actually improve?

`response_spline_study.py` answers this without the sampler, so that the answer
is about the basis rather than about NUTS. Both arms are fitted by maximum
likelihood on the same tensor-product B-spline basis, with the same WDM Gaussian
likelihood, on the same training rows, with **no penalty** — hence no smoothing
parameter that could be tuned to favour one arm. Frequency is not
coarse-grained, because the adaptive binning of the posterior study assumes `S`
is constant inside a bin, which is the assumption the raw arm violates near a
null, and leaving it in would credit the basis with a binning effect.

Two numbers per configuration:

* **representability** — least-squares distance from the *injected* log surface
  to the span of the basis. No data, no noise: what the basis can express.
* **held-out log-RMSE** — the maximum-likelihood fit scored by
  `surface_metrics` on the `50` withheld time rows and the `23004` retained
  channels, exactly as in `REALISTIC_M0_STUDY.md`.

`8` time knots throughout. "raw" fits `log S`; "normalized" fits
`log S - log T` and multiplies back before scoring, so both columns describe the
physical surface.

| frequency basis | knots | repr. raw | repr. norm. | held-out raw | held-out norm. |
| --- | ---: | ---: | ---: | ---: | ---: |
| log | 20 | `0.9902` | `0.0130` | `1.1015` | `0.0176` |
| log | 40 | `0.5153` | `0.0012` | `0.5496` | **`0.0160`** |
| log | 80 | `0.2246` | `0.0004` | `0.2322` | `0.0213` |
| log | 160 | `0.0944` | `0.0004` | `0.0999` | `0.0304` |
| hybrid | 20 | `0.4600` | `0.0356` | `0.4847` | `0.0376` |
| hybrid | 40 | `0.2195` | `0.0057` | `0.2258` | `0.0164` |
| hybrid | 80 | `0.0501` | `0.0004` | `0.0545` | `0.0210` |
| hybrid | 160 | `0.0032` | `0.0004` | **`0.0295`** | `0.0293` |

The stationary training baseline is `0.1254`. Repeated runs move the last digit
of the held-out numbers (`0.0157`--`0.0160` for log `x` 40) — that is L-BFGS
stopping on a flat objective, not a difference in the estimator.

Four readings:

1. **The normalized arm is bias-free at every basis size.** Its
   representability is `0.0012` at `40` log knots and `0.0004` beyond, one to two
   orders of magnitude below its held-out error, so that error is pure estimation
   variance and it *grows* with knot count (`0.0160` at 40, `0.0304` at 160). The
   raw arm is bias-dominated instead: its held-out error is `1.03--1.11` times its
   representability in every configuration except `hybrid x 160`, where it finally
   resolves the nulls and becomes variance-dominated too — and there the two arms
   coincide (`0.0295` and `0.0293`), as they must. That is the whole argument in
   one line: the technique converts a bias you cannot regularize away into a
   variance you can, by shrinking the basis.

2. **The best normalized fit beats the best raw fit with a quarter of the
   knots and no hand-tuned knot placement.** `0.0160` on plain log knots at
   `40`, against `0.0295` for `hybrid x 160`. The `hybrid` basis exists in this
   repository only because the raw surface needs linear knots at high frequency
   to chase the nulls; with normalization plain log knots are better at every
   size, and the two arms only meet at `hybrid x 160`, where the raw basis has
   finally bought enough resolution to resolve the cusps itself.

3. **Raw log-knot fits are worse than assuming stationarity.** At `<= 80` log
   knots the raw arm's `0.23--1.10` is above the stationary baseline's `0.1254`;
   the normalized arm is below it at every basis size, by factors of `3.3`
   (`hybrid x 20`) to `7.8` (log `x` 40). In held-out Gaussian score per cell
   against the stationary baseline, the raw arm is *negative* — worse than
   stationary — in five of the eight configurations, while the normalized arm
   gains `+0.0051` to `+0.0057` in all eight: flat, because the response has
   stopped costing anything.

4. **The foreground band is untouched, in both directions.** The normalized/raw
   ratio of low-band held-out log-RMSE stays inside `[0.77, 1.11]` across all
   eight configurations, with no systematic direction: `1.105` at log `x` 20
   (the one place normalization costs anything, `0.0515` against `0.0569`, since
   with only 20 knots the `f^-4` remainder is a slightly harder shape than the
   near-flat surface), `0.98` at log `x` 40, and within `0.5%` at every larger
   basis. Centered time correlation and recovered variation amplitude agree to
   the third digit throughout (log `x` 40: `0.973`/`0.976` and
   `1.029`/`1.025`), and whitening is unaffected — mean `z^2` on retained
   held-out cells is `1.0016` raw against `1.0015` normalized. The technique
   does not buy Galactic science and does not endanger it either.

## The figure

`plot_response_spline_study.py` draws each arm at *its own* best configuration
(`results/response_spline_study/response_spline_comparison.png`):

* **(a)** both fits track the time-averaged surface over eight decades, so
  neither is broadly wrong;
* **(b)** zoomed on the `0.06 Hz` null, the normalized fit follows the injected
  spectrum down to the template's clipping floor (`7e-6` against an injected
  `2.4e-7`) while the raw fit — with four times as many knots — bottoms out at
  `1.2e-3`, four decades high. The whole corridor is masked, so this costs
  nothing in the score; it is the mechanism made visible;
* **(c)** the mean log ratio on retained channels: the raw fit rings at
  `+/-0.05` dex across the band, the normalized one at a third of that;
* **(d)** held-out error against basis size — the raw curves fall steeply and
  cross the stationary baseline only near `60` (hybrid) or `140` (log) knots,
  while the normalized curves are flat, low, and slightly *rising*.

## A generator fix that had to come first

The instrument diagonal used to be log-interpolated from `1024` frequencies.
Near `0.06 Hz` those are `4e-4 Hz` apart while a TDI null is an order of
magnitude narrower, so interpolation moved each null by up to half a grid step
and flattened its bottom. The injected "truth" therefore had nulls in slightly
the wrong places, and no *known* response can line up with an interpolation
artifact — measured against that archive the normalization looked like it made
the surface `1.85x` rougher.

`realistic_data.py --noise-frequency-mode exact` (now the default) evaluates the
OMS and test-mass diagonals analytically on whatever grid is asked, at each
segment's own time, for one transfer matrix per frequency chunk and no sky
integral. `interp` reproduces the old behaviour. The synthesis closure ratios
are unchanged (`0.998` foreground, `1.003` instrument).

The closure check itself had to be narrowed at the same time. A synthesis
segment is only `2 * segment_pixels` WDM time pixels long, so the overlap-add
cannot produce a notch six decades deep and a few channels wide: inside a null
core the realized power sits far above the target. Averaging the ratio over all
of `f > 20 mHz` therefore measured null depth rather than normalization, and it
now uses only channels where the known response is within a factor of two of its
own median. **This is a property of the simulation, not of the estimator:** the
data in a null core are a synthesis floor, so neither arm can be scored there,
and the null mask remains necessary for that reason even though the basis no
longer needs it. The WDM transform itself is not the culprit — an eight-decade
notch two channels wide is measured at `0.92` of its injected depth.

## Status of the posterior path

`realistic_m0_study.py --response-normalize` (the default;
`--no-response-normalize` restores the old behaviour) applies the same division
to the powers and the bin-selection surface, and adds `log T` back to the
posterior mean and to both quantiles before any metric is computed. **It has not
been run:** the sampler lives in the sibling `wdm_psd` checkout
(`tv_pspline_psd`), which is not present in this workspace, so the numbers above
come from the maximum-likelihood study and not from NUTS. Reproducing the
posterior tables of `REALISTIC_M0_STUDY.md` under normalization is the next step,
and the specific things to check there are the ones a point estimate cannot show:
whether the `31%` coverage above `20 mHz` rises towards nominal now that the
residual is variance rather than smoothing bias, and whether the sampler needs
fewer knots and therefore fewer divergences.

## Reproduction

```bash
PYTHONPATH=. python realistic_data.py \
  --years 1.0 --nt 256 --map-nside 16 --output-dir results/realistic_1yr

PYTHONPATH=. python response_spline_study.py \
  --data results/realistic_1yr/time_domain_arrays.npz \
  --output-dir results/response_spline_study/a_1yr \
  --knot-counts 20 40 80 160 --strategies log hybrid --knots-time 8

PYTHONPATH=. python plot_response_spline_study.py \
  --run-dir results/response_spline_study/a_1yr \
  --output results/response_spline_study/response_spline_comparison.png
```

An archive made before `response_template` was stored can be upgraded without
regenerating it:

```bash
PYTHONPATH=. python response_template.py \
  --data results/realistic_1yr/time_domain_arrays.npz \
  --orbits results/realistic_1yr/keplerian_orbits.h5 --start-time <t0>
```
