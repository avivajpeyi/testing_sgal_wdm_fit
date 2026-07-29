# Realistic M0 surface-recovery study

## Question

Can the tensor-product log-P-spline describe the time-varying total PSD surface
of the realistic anisotropic LISA simulation over
`1e-4 <= f <= 1e-1 Hz`, without requiring it to reproduce the near-zero cores
of the TDI transfer-function nulls?

This is an M0 study. It validates recovery of the total coefficient variance,
not separation of instrumental and Galactic components.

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
