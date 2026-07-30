# Realistic M0 surface-recovery study

> **Follow-up.** The "above `0.02 Hz` the intervals are too narrow" finding below
> is the spline bending into TDI nulls that the orbit file already determines.
> [`RESPONSE_NORMALIZED_SPLINE.md`](RESPONSE_NORMALIZED_SPLINE.md) divides them
> out before fitting and multiplies them back afterwards, which removes that
> residual as a *basis* limitation; the posterior numbers in this file have not
> yet been recomputed under it.

## Question

Can the tensor-product log-P-spline describe the time-varying total PSD surface
of the realistic anisotropic LISA simulation over
`1e-4 <= f <= 1e-1 Hz`, without requiring it to reproduce the near-zero cores
of the TDI transfer-function nulls?

This is an M0 study. It validates recovery of the total coefficient variance,
not separation of instrumental and Galactic components.

## The data

`realistic_data.py` builds `S_c(t, f) = N_c(t, f) + R_c(t, f) S_h(f)` in five
stages: the Milky Way amplitude skymap; a Keplerian orbit file covering the
padded synthesis window; the sky-integrated AET response diagonal `R_c(f, t)` on
128 log frequencies by 65 times; the analytic OMS + test-mass instrument
diagonal on 1024 frequencies, plus the analytic strain spectrum `S_h`; and a
segment-by-segment overlap-add with a square-root-Hann window. Nothing about the
annual modulation is put in by hand — it follows from the orbit sweeping an
anisotropic sky, which is why it differs per channel and leaves T a near-null.

`plot_data_generation.py` draws the intermediate product of each stage
(`results/diagnostics/generation_stage_response.png` and
`generation_stage_spectra.png`); `sgal_method.tex` describes them stage by
stage. The end-to-end check is the realized/target power ratio in
`metrics.json`, `0.998` for the foreground and `1.002` for the instrument.

## Validation design

`realistic_m0_study.py` adds two controls that were missing from the original
full-band fit:

1. A response-derived frequency mask excludes narrow corridors around the
   moving TDI nulls. In this controlled simulation the selector uses the known
   injected TDI-noise response divided by a broad local continuum. The union
   over time follows the moving nulls, and a small pixel dilation protects
   against WDM leakage. This is an oracle simulation diagnostic, not a
   production data-quality rule.
2. Every fifth interior WDM time row is withheld from the likelihood. The
   posterior surface is reconstructed on all time rows, and predictions on the
   50 held-out rows are compared with the exact injected surface and a
   stationary variance estimated from training powers.

The frequency likelihood retains adaptive power/count coarse-graining. A
hybrid frequency basis assigns half of the knots logarithmically below
`0.01 Hz` and half linearly above it. This resolves the confusion knee without
starving the high-frequency TDI structure of basis functions.

## Experiments

All entries below use A-channel data and held-out time rows. The short runs are
basis/mask pilots rather than scientific posterior campaigns.

| null rule | frequency basis | time knots | excluded | retained log-RMSE | low-band log-RMSE | low-band time correlation | variation amplitude |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| response `<0.1`, dilate 8 px | 30 log | 16 | 3.1% | 1.103 | 0.049 | 0.985 | 1.012 |
| response `<0.9`, dilate 16 px | 30 linear | 16 | 6.6% | 0.146 | 0.156 | 0.992 | 1.016 |
| response `<0.9`, dilate 16 px | 60 log | 16 | 6.6% | 0.425 | 0.062 | 0.977 | 1.015 |
| response `<0.9`, dilate 16 px | 60 hybrid | 16 | 6.6% | 0.105 | 0.057 | 0.981 | 1.013 |
| response `<0.9`, dilate 16 px | 60 hybrid | 8 | 6.6% | **0.105** | **0.047** | **0.988** | **0.997** |
| response `<0.5`, dilate 16 px | 60 hybrid | 8 | 5.4% | 0.130 | 0.047 | 0.988 | 0.998 |

The longer 16-time-knot hybrid run used 300 warmup and 300 retained draws. It
had zero divergences, `R-hat = 1.000` for the time smoothing precision and
`1.002` for the frequency smoothing precision. The 8-time-knot sensitivity run
used 200+200 draws, also had zero divergences, and had smoothing-precision
R-hats `0.996` and `1.000`.

The preferred 8-by-60 configuration was then repeated on E with 200+200 draws:

| channel | excluded | retained log-RMSE | low-band log-RMSE | low-band time correlation | variation amplitude | low-band score gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 6.6% | 0.105 | 0.047 | 0.988 | 0.997 | 0.0342 |
| E | 6.5% | 0.107 | 0.050 | 0.985 | 1.027 | 0.0351 |

The E run also had zero divergences and smoothing-precision R-hats `0.996` and
`0.996`. This channel replication was not used to choose the mask or basis.

## Robustness across independent realizations

Basis and mask were selected on one realization, so the numbers above cannot by
themselves establish repeatability. The preferred `8 x 60` hybrid
configuration was therefore rerun unchanged on five independent noise
realizations of the same simulation (seeds `20260729`, `20260801`--`20260804`,
each a fresh `realistic_data.py` draw whose own synthesis ratios are within
`0.7%` of target). All five had zero divergences.

| quantity (held-out rows) | M0 | stationary baseline |
| --- | ---: | ---: |
| centered log correlation, `f <= 3 mHz` | `0.9852 +/- 0.0027` | — |
| variation amplitude ratio | `1.0007 +/- 0.0155` | — |
| log-RMSE, `f <= 3 mHz` | `0.0498 +/- 0.0044` | — |
| log-RMSE, retained band | `0.1048 +/- 0.0001` | `0.1256 +/- 0.0004` |
| mean `z^2`, `f <= 3 mHz` | `1.0012 +/- 0.0047` | `1.0116 +/- 0.0052` |
| score gain per cell, `f <= 3 mHz` | `0.0342 +/- 0.0006` | — |

Three readings, in increasing relevance to a global fit:

1. **The recovered variation is unbiased and repeatable.** Amplitude ratio
   averages `1.0000` with a `1.6%` spread; correlation is `0.985 +/- 0.0025`.
   The estimator reproduces orbit-driven annual structure at the right
   amplitude in rows it never saw.
2. **It predicts better than a stationary model.** Held-out log-RMSE over the
   retained band is `0.1048` against `0.1256`, and the seed-to-seed spread of
   each is orders of magnitude smaller than the gap between them.
3. **It whitens unseen data correctly.** A global fit uses `S` as the weight on
   residuals, so `<P/S>` on held-out rows is the directly relevant quantity and
   must sit at one. M0 gives `1.0010 +/- 0.0049`; the stationary baseline gives
   `1.0116 +/- 0.0052` and sits above one in *all five* realizations. A
   stationary noise model leaves a systematic few-percent mis-scaling in
   low-frequency residuals that the time-varying surface removes.

## How close is the surface to the truth?

The archive stores the exact injected `S(t, f)`, so recovery is also scored
against truth directly. Each run now reconstructs pointwise `90%` posterior
quantiles on the full grid, which lets the *interval* be scored as well as the
mean. All numbers are held-out time rows, mean `+/-` sd over the five
realizations. Bias and scatter are of `log(S_hat / S_true)` per cell.

| band | cells | bias | scatter | 90% coverage | interval width |
| --- | ---: | ---: | ---: | ---: | ---: |
| `f <= 3 mHz` | 711 | `+0.0016 +/- 0.0021` | `0.0497 +/- 0.0044` | `0.872 +/- 0.033` | `0.149` |
| `f >= 0.02 Hz` | 18102 | `+0.0077 +/- 0.0008` | `0.1173 +/- 0.0002` | `0.313 +/- 0.009` | `0.041` |
| all retained | 23004 | `+0.0066 +/- 0.0008` | `0.1046 +/- 0.0002` | `0.434 +/- 0.010` | `0.046` |

* **In the foreground band the surface is accurate and its error bars are
  honest.** Bias `0.16%` in variance, `5%` pointwise scatter, and coverage
  `87.2 +/- 3.3%` against a nominal `90%`. A smoothing model has no coverage
  guarantee, so this had to be measured.
* **Agreement spans the whole dynamic range.** The time-averaged spectra track
  over seven decades in `S`, including the shoulders of the masked nulls, and the
  log-ratio plane is structureless at `+/-0.1` with no drift in time.
* **Above `0.02 Hz` the intervals are too narrow.** Scatter rises to `0.117`
  while the interval shrinks to `0.041`, so coverage falls to `31%`: between the
  masked null cores the response oscillates finer than the basis resolves, so the
  residual is smoothing bias, not statistical uncertainty. Because the WDM
  channel grid is uniform in frequency, `79%` of retained cells live there — the
  whole-band `43%` coverage is that regime, not a statement about the foreground
  band. For a global fit: use the surface as a point estimate, and do not
  propagate its pointwise uncertainty above `0.02 Hz` without widening it.

```bash
PYTHONPATH="wdm_psd:sgal_fit" wdm_psd/.venv/bin/python sgal_fit/plot_realistic_m0_truth.py \
  --run-dir sgal_fit/results/realistic_m0_study/seeds/s20260729 \
  --output sgal_fit/results/realistic_m0_study/realistic_m0_truth_comparison.png
```

```bash
for s in 20260801 20260802 20260803 20260804; do
  PYTHONPATH="wdm_psd:sgal_fit" wdm_psd/.venv/bin/python sgal_fit/realistic_data.py \
    --years 1.0 --nt 256 --map-nside 16 --seed $s \
    --output-dir sgal_fit/results/realistic_1yr_s$s
done
# then realistic_m0_study.py with the preferred flags per seed, and
PYTHONPATH="wdm_psd:sgal_fit" wdm_psd/.venv/bin/python sgal_fit/plot_realistic_m0_seeds.py \
  --run-dirs sgal_fit/results/realistic_m0_study/seeds/s*/ \
  --output sgal_fit/results/realistic_m0_study/realistic_m0_seed_robustness.png
```

## Result

The P-spline recovers the time-varying PSD surface in both A and E on held-out
time rows where that variation is present. For A:

* below `3 mHz`, centered log-surface correlation is `0.988`;
* recovered modulation RMS is `0.997` of the injected value;
* held-out log-RMSE is `0.047`;
* the held-out Gaussian score improves over the stationary training baseline
  by `0.0342` per low-frequency WDM cell.

Across the complete retained band, the preferred 8-by-60 hybrid surface has
held-out log-RMSE `0.1047`, compared with `0.1255` for the stationary training
baseline. The aggregate held-out score improves only slightly (`0.00068` per
cell) because most high-frequency cells are nearly stationary. Above `0.02 Hz`
the time-varying spline is marginally worse than the stationary baseline by
`0.0016` per retained cell. This is useful structure, not a failure: the data
support time variation in the foreground-dominated band, while unnecessary
high-frequency time flexibility should remain regularized.

The mask sensitivity establishes the trade-off. Reducing the excluded fraction
from `6.6%` to `5.4%` preserves the time-variation result but raises full-band
log-RMSE from `0.105` to `0.130` and loses the small aggregate predictive gain.
For a figure demonstrating the recovered surface, the broader mask is the
clearer diagnostic. It must be labelled as a response-derived simulation mask.

## Reproduction

```bash
PYTHONPATH="wdm_psd:sgal_fit" JAX_PLATFORMS=cpu \
  wdm_psd/.venv/bin/python sgal_fit/realistic_m0_study.py \
  --data sgal_fit/results/realistic_1yr/time_domain_arrays.npz \
  --output-dir sgal_fit/results/realistic_m0_study/main_mask090_hybrid_k16x60_holdout5 \
  --n-warmup 300 --n-samples 300 \
  --knots-time 16 --knots-frequency 60 \
  --frequency-knot-strategy hybrid \
  --hybrid-transition-hz 0.01 --hybrid-low-fraction 0.5 \
  --null-threshold 0.9 --null-dilation-pixels 16 \
  --holdout-stride 5

PYTHONPATH="wdm_psd:sgal_fit" \
  wdm_psd/.venv/bin/python sgal_fit/plot_realistic_m0_study.py \
  --run-dir sgal_fit/results/realistic_m0_study/sensitivity_mask090_hybrid_k8x60_holdout5 \
  --output sgal_fit/results/realistic_m0_study/realistic_m0_surface_recovery.png
```

Each run records the realized mask, minimum response ratio, train/held-out
time split, adaptive bin starts, physical knot locations, fitted surface,
injected surface, sampler diagnostics, and all metrics.
