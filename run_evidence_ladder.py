"""Run one stepping-stone temperature ladder and aggregate its log evidence.

Each rung is an independent ``posterior_time_domain.py`` job in its own
directory, so a ladder is resumable: rungs whose
``log_likelihood_samples.npz`` already exists are skipped. Run this once per
model, and once per channel for ``M0`` (whose three A/E/T fits are
independent), then combine and compare with ``stepping_stone.py``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stepping_stone import aggregate_rungs, beta_ladder, geometric_beta_ladder


SCRIPT = Path(__file__).resolve().parent / "posterior_time_domain.py"


def _rung_command(beta: float, rung_dir: Path, args) -> list[str]:
    command = [
        sys.executable, str(SCRIPT),
        "--data", str(args.data),
        "--output-dir", str(rung_dir),
        "--model", args.model,
        "--likelihood-beta", repr(float(beta)),
        "--n-warmup", str(args.n_warmup),
        "--n-samples", str(args.n_samples),
        "--seed", str(args.seed),
    ]
    if args.model == "m0":
        command += ["--m0-channel", str(args.m0_channel)]
    else:
        if args.parametric_galactic:
            command += ["--parametric-galactic"]
        command += ["--m1-channels", *[str(c) for c in args.m1_channels]]
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("m0", "m1"), required=True)
    parser.add_argument("--m0-channel", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--parametric-galactic", action="store_true")
    parser.add_argument("--m1-channels", type=int, nargs="+", default=(0, 1, 2))
    parser.add_argument("--ladder", choices=("geometric", "power"), default="geometric")
    parser.add_argument("--n-steps", type=int, default=48)
    parser.add_argument("--alpha", type=float, default=0.3, help="power ladder only")
    parser.add_argument("--beta-min", type=float, default=1.0e-12, help="geometric ladder only")
    parser.add_argument("--n-warmup", type=int, default=300)
    parser.add_argument("--n-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--jobs", type=int, default=4,
                        help="rungs to run concurrently; each job uses 1-3 cores")
    parser.add_argument("--bootstrap-draws", type=int, default=200)
    args = parser.parse_args()

    beta = (geometric_beta_ladder(args.n_steps, args.beta_min) if args.ladder == "geometric"
            else beta_ladder(args.n_steps, args.alpha))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def run_rung(index_and_beta) -> Path:
        index, value = index_and_beta
        rung_dir = args.output_dir / f"beta_{index:03d}"
        archive = rung_dir / "log_likelihood_samples.npz"
        if archive.exists():
            return archive
        result = subprocess.run(_rung_command(value, rung_dir, args),
                                capture_output=True, text=True)
        if result.returncode != 0 or not archive.exists():
            raise RuntimeError(
                f"rung {index} (beta={value:.6g}) failed:\n{result.stderr[-2000:]}"
            )
        return archive

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        archives = list(pool.map(run_rung, enumerate(beta)))

    result = aggregate_rungs(archives, bootstrap_draws=args.bootstrap_draws, seed=args.seed)
    result["model"] = args.model
    result["ladder"] = args.ladder
    result["n_steps"] = args.n_steps
    result["alpha"] = args.alpha
    result["beta_min"] = args.beta_min
    if args.model == "m0":
        result["m0_channel"] = args.m0_channel
    else:
        result["m1_channels"] = list(args.m1_channels)
    (args.output_dir / "evidence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if not isinstance(value, list)}, indent=2))


if __name__ == "__main__":
    main()
