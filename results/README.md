# Generated results

This directory contains local simulation archives, calibration templates,
posterior arrays, figures, and study summaries. It is intentionally not a
source-of-truth input: outputs are reproducible from the commands in
[`../README.md`](../README.md).

Keep the following provenance linked when sharing a result:

1. the exact `time_domain_arrays.npz` archive and seed;
2. the Galactic/instrument calibration files made from that archive;
3. the M0/M1 output directories and their `metrics.json` files;
4. the command-line settings used for the fit and figure.

Do not mix outputs from different seeds or calibration archives. The WDM
calibration array is part of the data contract.
