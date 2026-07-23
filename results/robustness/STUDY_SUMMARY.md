# M1 robustness study summary

This study used 12 paired Gaussian realizations per condition. The
published A-channel annual modulation generated every dataset. Fits varied
foreground strength, instrument-spline flexibility, and the assumed
modulation curve.

## Baseline matched-template results

| Injected scale | Recovered median [10%, 90%] | Total log-RMSE | Instrument log-RMSE |
|---:|---:|---:|---:|
| 0.1 | 0.098 [0.093, 0.102] | 0.068 | 0.195 |
| 0.3 | 0.292 [0.284, 0.302] | 0.068 | 0.366 |
| 1 | 0.973 [0.957, 1.015] | 0.068 | 0.782 |

## Modulation-template stress test at unit scale

| Fitted modulation | Recovered scale | Galactic log-RMSE | Total log-RMSE | Delta objective |
|---|---:|---:|---:|---:|
| Matched A template | 0.973 | 0.027 | 0.068 | 0.0 |
| A template +30 d | 0.542 | 0.820 | 0.397 | 230.1 |
| E template | 0.994 | 0.185 | 0.148 | 32.6 |
| No annual modulation | 0.000 | 7.888 | 0.465 | 308.0 |

The matched-template result is an identifiability benchmark, not a
production posterior. A narrow recovered amplitude can coexist with a
poorly recovered instrumental component where Galactic power dominates.

## Predefined interpretation gates

* Optimization success must be 100% before interpreting a condition.
* Median absolute log Galactic-scale error below 0.15 is considered a
  useful oracle recovery result, not a coverage statement.
* Total log-RMSE and component log-RMSE are reported separately; passing
  the former never substitutes for passing the latter.
* Misspecified modulation results are stress tests and are not pooled with
  matched-template recovery.

## Remaining boundary

The data are independent coefficient draws. End-to-end WDM calibration,
coefficient correlations, unknown modulation parameters, Bayesian coverage,
instrumental time variation, and A/E/T covariance remain outside this study.
