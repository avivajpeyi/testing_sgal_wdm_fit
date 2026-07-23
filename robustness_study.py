"""Robustness study for parametric Galactic foreground separation.

This extends ``demo_m1.py`` into a paired, repeated-seed experiment.  It maps
foreground strength, instrumental spline flexibility, and modulation-template
misspecification while keeping the coefficient-domain estimand explicit.

Run from the workspace root::

    PYTHONPATH=wdm_psd:sgal_fit wdm_psd/.venv/bin/python sgal_fit/robustness_study.py

The script writes tidy row-level CSV, grouped summary CSV, NPZ arrays, a short
Markdown report, and publication-style PNG/PDF figures.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from demo_m1 import _surface_from_fit, fit_m1
from tv_pspline_psd.datasets.lisa_tdi import (
    digman_cornish_power_modulation,
    lisa_galactic_confusion_psd,
    lisa_instrument_psd,
)
from tv_pspline_psd.plotting import set_paper_style
from tv_pspline_psd.splines import (
    create_bspline_basis,
    create_difference_penalty_matrix,
)


FLEXIBILITY = {
    "constrained": (6, 20.0),
    "baseline": (14, 2.0),
    "flexible": (24, 0.2),
}
MODULATION_LABELS = {
    "matched": "Matched A template",
    "phase_shifted": "A template +30 d",
    "e_template": "E template",
    "stationary": "No annual modulation",
}


def _quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (
            row["modulation_model"], row["flexibility"], row["n_interior_knots"],
            row["smoothing"], row["true_galactic_scale"],
        )
        grouped[key].append(row)
    summary = []
    metrics = (
        "recovered_galactic_scale",
        "log_scale_error",
        "galactic_surface_log_rmse",
        "instrument_log_rmse",
        "instrument_visible_log_rmse",
        "total_log_rmse",
        "whitened_mean_square",
        "objective_delta_vs_matched",
    )
    for key, group in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        record: dict[str, object] = {
            "modulation_model": key[0],
            "flexibility": key[1],
            "n_interior_knots": key[2],
            "smoothing": key[3],
            "true_galactic_scale": key[4],
            "n": len(group),
            "fit_success_rate": float(np.mean([bool(row["fit_success"]) for row in group])),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            record[f"{metric}_mean"] = float(np.mean(values))
            record[f"{metric}_median"] = float(np.median(values))
            record[f"{metric}_q10"] = _quantile(values, 0.1)
            record[f"{metric}_q90"] = _quantile(values, 0.9)
        summary.append(record)
    return summary


def _find_summary(
    summary: list[dict[str, object]],
    *,
    modulation: str,
    flexibility: str,
    scale: float,
) -> dict[str, object]:
    for row in summary:
        if (
            row["modulation_model"] == modulation
            and row["flexibility"] == flexibility
            and np.isclose(float(row["true_galactic_scale"]), scale)
        ):
            return row
    raise KeyError((modulation, flexibility, scale))


def _plot_summary(
    rows: list[dict[str, object]],
    summary: list[dict[str, object]],
    output_dir: Path,
    *,
    n_seeds: int,
) -> None:
    set_paper_style()
    blue = "#2C6EAA"
    blue_dark = "#174A73"
    blue_light = "#8EBAD9"
    orange = "#D17A22"
    neutral = "#555555"
    palette = {"constrained": blue_light, "baseline": blue, "flexible": blue_dark}
    markers = {"constrained": "s", "baseline": "o", "flexible": "^"}
    scales = sorted({float(row["true_galactic_scale"]) for row in rows})

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.2))
    ax = axes[0, 0]
    ax.plot(scales, scales, color="black", ls="--", lw=1.2, label="ideal")
    for name in FLEXIBILITY:
        subset = [
            _find_summary(summary, modulation="matched", flexibility=name, scale=scale)
            for scale in scales
        ]
        med = np.array([row["recovered_galactic_scale_median"] for row in subset], dtype=float)
        lo = np.array([row["recovered_galactic_scale_q10"] for row in subset], dtype=float)
        hi = np.array([row["recovered_galactic_scale_q90"] for row in subset], dtype=float)
        ax.errorbar(
            scales, med, yerr=np.vstack([med - lo, hi - med]), marker=markers[name],
            color=palette[name], capsize=2.5, label=name,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="injected Galactic scale", ylabel="recovered Galactic scale",
           title="(a) Matched-template recovery")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    variants = ["matched", "phase_shifted", "e_template", "stationary"]
    variant_colors = [blue, orange, neutral, "#AAAAAA"]
    rng = np.random.default_rng(7)
    selected = [
        row for row in rows
        if row["flexibility"] == "baseline" and np.isclose(float(row["true_galactic_scale"]), 1.0)
    ]
    for index, (variant, color) in enumerate(zip(variants, variant_colors)):
        values = np.array([
            float(row["galactic_surface_log_rmse"]) for row in selected
            if row["modulation_model"] == variant
        ])
        jitter = rng.normal(0.0, 0.035, values.size)
        ax.scatter(index + jitter, values, s=19, facecolors="none", edgecolors=color,
                   linewidths=0.9, alpha=0.8)
        ax.errorbar(index, np.median(values),
                    yerr=[[np.median(values) - np.quantile(values, 0.1)],
                          [np.quantile(values, 0.9) - np.median(values)]],
                    fmt="o", color=color, capsize=3, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(range(len(variants)), ["matched", "+30 d", "E template", "stationary"],
                  rotation=18, ha="right")
    ax.set(ylabel="Galactic-surface log-RMSE", title="(b) Modulation misspecification")

    ax = axes[1, 0]
    matrix = np.zeros((len(FLEXIBILITY), len(scales)))
    for i, name in enumerate(FLEXIBILITY):
        for j, scale in enumerate(scales):
            row = _find_summary(summary, modulation="matched", flexibility=name, scale=scale)
            matrix[i, j] = abs(float(row["log_scale_error_median"]))
    ax.imshow(matrix, origin="lower", aspect="auto", cmap="Blues", vmin=0.0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > 0.5 * max(float(matrix.max()), 1e-12) else "black"
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(range(len(scales)), [f"{scale:g}" for scale in scales])
    ax.set_yticks(range(len(FLEXIBILITY)), list(FLEXIBILITY))
    ax.set(xlabel="injected Galactic scale", ylabel="instrument spline",
           title="(c) Median absolute log-scale error")

    ax = axes[1, 1]
    matched = [row for row in rows if row["modulation_model"] == "matched"]
    strength_colors = [blue_light, blue, blue_dark]
    for name in FLEXIBILITY:
        subset = [row for row in matched if row["flexibility"] == name]
        for scale_index, scale in enumerate(scales):
            points = [row for row in subset if np.isclose(float(row["true_galactic_scale"]), scale)]
            x_value = float(np.median([float(row["total_log_rmse"]) for row in points]))
            y_value = float(np.median([float(row["instrument_log_rmse"]) for row in points]))
            ax.scatter(
                x_value, y_value, marker=markers[name], s=48,
                facecolors=strength_colors[scale_index], edgecolors="black",
                linewidths=0.7, zorder=3,
            )
            if name == "flexible":
                ax.annotate(f"{scale:g}", (x_value, y_value), xytext=(4, 2),
                            textcoords="offset points", fontsize=7, color=neutral)
    ax.set(xlabel="total-surface log-RMSE", ylabel="instrument log-RMSE",
           title="(d) Prediction versus separation")
    handles = [
        Line2D([0], [0], marker=markers[name], color="none", markeredgecolor="black",
               markerfacecolor="white", label=name, markersize=6)
        for name in FLEXIBILITY
    ]
    ax.legend(handles=handles, title="instrument spline", fontsize=7, title_fontsize=7,
              loc="upper left")

    fig.suptitle("Galactic foreground separation robustness", y=0.992, fontsize=14)
    fig.text(
        0.5, 0.955,
        f"A-channel coefficient-domain study; 96 x 72 cells; {n_seeds} paired seeds per condition",
        ha="center", va="bottom", fontsize=8.5, color=neutral,
    )
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.09, top=0.88, wspace=0.34, hspace=0.42)
    fig.savefig(output_dir / "robustness_summary.png", dpi=220, bbox_inches="tight")
    fig.savefig(output_dir / "robustness_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def _write_report(
    output_dir: Path,
    summary: list[dict[str, object]],
    *,
    n_seeds: int,
) -> None:
    baseline = [
        _find_summary(summary, modulation="matched", flexibility="baseline", scale=scale)
        for scale in sorted({float(row["true_galactic_scale"]) for row in summary})
    ]
    scale_lines = [
        f"| {float(row['true_galactic_scale']):g} | "
        f"{float(row['recovered_galactic_scale_median']):.3f} "
        f"[{float(row['recovered_galactic_scale_q10']):.3f}, "
        f"{float(row['recovered_galactic_scale_q90']):.3f}] | "
        f"{float(row['total_log_rmse_median']):.3f} | "
        f"{float(row['instrument_log_rmse_median']):.3f} |"
        for row in baseline
    ]
    unit_scale_mismatch = [
        row for row in summary
        if row["flexibility"] == "baseline"
        and np.isclose(float(row["true_galactic_scale"]), 1.0)
    ]
    mismatch_order = {name: index for index, name in enumerate(
        ("matched", "phase_shifted", "e_template", "stationary")
    )}
    unit_scale_mismatch.sort(key=lambda row: mismatch_order[str(row["modulation_model"])])
    mismatch_lines = [
        f"| {MODULATION_LABELS[str(row['modulation_model'])]} | "
        f"{float(row['recovered_galactic_scale_median']):.3f} | "
        f"{float(row['galactic_surface_log_rmse_median']):.3f} | "
        f"{float(row['total_log_rmse_median']):.3f} | "
        f"{float(row['objective_delta_vs_matched_median']):.1f} |"
        for row in unit_scale_mismatch
    ]
    text = "\n".join(
        [
            "# M1 robustness study summary",
            "",
            f"This study used {n_seeds} paired Gaussian realizations per condition. The",
            "published A-channel annual modulation generated every dataset. Fits varied",
            "foreground strength, instrument-spline flexibility, and the assumed",
            "modulation curve.",
            "",
            "## Baseline matched-template results",
            "",
            "| Injected scale | Recovered median [10%, 90%] | Total log-RMSE | Instrument log-RMSE |",
            "|---:|---:|---:|---:|",
            *scale_lines,
            "",
            "## Modulation-template stress test at unit scale",
            "",
            "| Fitted modulation | Recovered scale | Galactic log-RMSE | Total log-RMSE | Delta objective |",
            "|---|---:|---:|---:|---:|",
            *mismatch_lines,
            "",
            "The matched-template result is an identifiability benchmark, not a",
            "production posterior. A narrow recovered amplitude can coexist with a",
            "poorly recovered instrumental component where Galactic power dominates.",
            "",
            "## Predefined interpretation gates",
            "",
            "* Optimization success must be 100% before interpreting a condition.",
            "* Median absolute log Galactic-scale error below 0.15 is considered a",
            "  useful oracle recovery result, not a coverage statement.",
            "* Total log-RMSE and component log-RMSE are reported separately; passing",
            "  the former never substitutes for passing the latter.",
            "* Misspecified modulation results are stress tests and are not pooled with",
            "  matched-template recovery.",
            "",
            "## Remaining boundary",
            "",
            "The data are independent coefficient draws. End-to-end WDM calibration,",
            "coefficient correlations, unknown modulation parameters, Bayesian coverage,",
            "instrumental time variation, and A/E/T covariance remain outside this study.",
            "",
        ]
    )
    (output_dir / "STUDY_SUMMARY.md").write_text(text)


def run_study(
    output_dir: Path,
    *,
    n_seeds: int = 12,
    seed_base: int = 20260800,
    scales: tuple[float, ...] = (0.1, 0.3, 1.0),
) -> dict[str, object]:
    nt, nf = 96, 72
    time_cycles = (np.arange(nt) + 0.5) / nt
    freq_hz = np.geomspace(3.0e-4, 5.0e-3, nf)
    x_freq = (np.log(freq_hz) - np.log(freq_hz[0])) / np.log(freq_hz[-1] / freq_hz[0])
    inst_physical = lisa_instrument_psd(freq_hz)
    gal_physical = lisa_galactic_confusion_psd(freq_hz, tobs_key="1yr")
    normalization = float(np.median(inst_physical + gal_physical))
    instrument_truth = inst_physical / normalization
    galactic_shape = gal_physical / normalization
    modulation_truth = digman_cornish_power_modulation(time_cycles, channel="A", tobs_key="1yr")
    modulation_truth /= np.mean(modulation_truth)
    modulation_models = {
        "matched": modulation_truth,
        "phase_shifted": digman_cornish_power_modulation(
            time_cycles + 30.0 / 365.25, channel="A", tobs_key="1yr"
        ),
        "e_template": digman_cornish_power_modulation(
            time_cycles, channel="E", tobs_key="1yr"
        ),
        "stationary": np.ones(nt),
    }
    for key in modulation_models:
        modulation_models[key] = modulation_models[key] / np.mean(modulation_models[key])

    bases = {}
    for name, (knots, smoothing) in FLEXIBILITY.items():
        basis, _ = create_bspline_basis(x_freq, n_interior_knots=knots, degree=3)
        bases[name] = (
            basis,
            create_difference_penalty_matrix(basis.shape[1], diff_order=2),
            smoothing,
        )

    rows: list[dict[str, object]] = []
    for true_scale in scales:
        galactic_truth = true_scale * modulation_truth[:, None] * galactic_shape[None, :]
        total_truth = instrument_truth[None, :] + galactic_truth
        visible = instrument_truth / np.mean(total_truth, axis=0) >= 0.1
        for seed_index in range(n_seeds):
            seed = seed_base + seed_index
            draw = np.random.default_rng(seed).standard_normal((nt, nf))
            power = (np.sqrt(total_truth) * draw) ** 2
            matched_objective = None

            for flexibility, (basis, penalty, smoothing) in bases.items():
                fit = fit_m1(
                    power, basis, penalty, galactic_shape, modulation_truth,
                    smoothing=smoothing,
                )
                instrument_fit, galactic_fit, total_fit = _surface_from_fit(
                    fit, basis, galactic_shape, modulation_truth
                )
                if flexibility == "baseline":
                    matched_objective = fit.objective
                recovered = float(np.exp(fit.log_galactic_scale))
                rows.append(
                    {
                        "seed": seed,
                        "modulation_model": "matched",
                        "modulation_label": MODULATION_LABELS["matched"],
                        "flexibility": flexibility,
                        "n_interior_knots": FLEXIBILITY[flexibility][0],
                        "smoothing": smoothing,
                        "true_galactic_scale": true_scale,
                        "recovered_galactic_scale": recovered,
                        "log_scale_error": float(np.log(recovered / true_scale)),
                        "galactic_surface_log_rmse": float(
                            np.sqrt(np.mean((np.log(galactic_fit) - np.log(galactic_truth)) ** 2))
                        ),
                        "instrument_log_rmse": float(
                            np.sqrt(np.mean((np.log(instrument_fit) - np.log(instrument_truth)) ** 2))
                        ),
                        "instrument_visible_log_rmse": float(
                            np.sqrt(np.mean((np.log(instrument_fit[visible]) - np.log(instrument_truth[visible])) ** 2))
                        ),
                        "total_log_rmse": float(
                            np.sqrt(np.mean((np.log(total_fit) - np.log(total_truth)) ** 2))
                        ),
                        "whitened_mean_square": float(np.mean(power / total_fit)),
                        "objective": fit.objective,
                        "objective_delta_vs_matched": 0.0,
                        "fit_success": fit.success,
                        "optimizer_message": fit.message,
                    }
                )

            assert matched_objective is not None
            basis, penalty, smoothing = bases["baseline"]
            for variant in ("phase_shifted", "e_template", "stationary"):
                assumed_modulation = modulation_models[variant]
                fit = fit_m1(
                    power, basis, penalty, galactic_shape, assumed_modulation,
                    smoothing=smoothing,
                )
                instrument_fit, galactic_fit, total_fit = _surface_from_fit(
                    fit, basis, galactic_shape, assumed_modulation
                )
                recovered = float(np.exp(fit.log_galactic_scale))
                rows.append(
                    {
                        "seed": seed,
                        "modulation_model": variant,
                        "modulation_label": MODULATION_LABELS[variant],
                        "flexibility": "baseline",
                        "n_interior_knots": FLEXIBILITY["baseline"][0],
                        "smoothing": smoothing,
                        "true_galactic_scale": true_scale,
                        "recovered_galactic_scale": recovered,
                        "log_scale_error": float(np.log(recovered / true_scale)),
                        "galactic_surface_log_rmse": float(
                            np.sqrt(np.mean((np.log(galactic_fit) - np.log(galactic_truth)) ** 2))
                        ),
                        "instrument_log_rmse": float(
                            np.sqrt(np.mean((np.log(instrument_fit) - np.log(instrument_truth)) ** 2))
                        ),
                        "instrument_visible_log_rmse": float(
                            np.sqrt(np.mean((np.log(instrument_fit[visible]) - np.log(instrument_truth[visible])) ** 2))
                        ),
                        "total_log_rmse": float(
                            np.sqrt(np.mean((np.log(total_fit) - np.log(total_truth)) ** 2))
                        ),
                        "whitened_mean_square": float(np.mean(power / total_fit)),
                        "objective": fit.objective,
                        "objective_delta_vs_matched": fit.objective - matched_objective,
                        "fit_success": fit.success,
                        "optimizer_message": fit.message,
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = _summarize(rows)
    _write_csv(output_dir / "robustness_rows.csv", rows)
    _write_csv(output_dir / "robustness_summary.csv", summary)
    _plot_summary(rows, summary, output_dir, n_seeds=n_seeds)
    _write_report(output_dir, summary, n_seeds=n_seeds)
    manifest = {
        "study": "sgal_fit M1 robustness",
        "seed_base": seed_base,
        "n_seeds": n_seeds,
        "nt": nt,
        "nf": nf,
        "scales": list(scales),
        "flexibility": {key: {"knots": value[0], "smoothing": value[1]} for key, value in FLEXIBILITY.items()},
        "modulation_models": MODULATION_LABELS,
        "n_fits": len(rows),
        "outputs": [
            "robustness_rows.csv", "robustness_summary.csv", "robustness_summary.png",
            "robustness_summary.pdf", "STUDY_SUMMARY.md",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "results" / "robustness",
    )
    parser.add_argument("--n-seeds", type=int, default=12)
    parser.add_argument("--seed-base", type=int, default=20260800)
    args = parser.parse_args()
    manifest = run_study(args.output_dir, n_seeds=args.n_seeds, seed_base=args.seed_base)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
