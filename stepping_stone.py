"""Temperature-ladder utilities for the sgal_fit M0/M1 evidence study.

Each temperature rung is intentionally independent: run
``posterior_time_domain.py --likelihood-beta BETA`` in a separate job directory,
then aggregate its ``log_likelihood_samples.npz`` files here.  M0 evidence for
independent A/E/T fits is the sum of three separately aggregated log evidences.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def beta_ladder(n_steps: int = 30, alpha: float = 0.3) -> np.ndarray:
    """Return monotonically increasing rungs from 0 to 1 inclusive."""
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    beta = (np.arange(n_steps + 1, dtype=float) / n_steps) ** (1.0 / alpha)
    beta[-1] = 1.0
    return beta


def geometric_beta_ladder(n_steps: int = 48, beta_min: float = 1.0e-12) -> np.ndarray:
    """Return a ladder that is log-spaced in beta between ``beta_min`` and 1.

    A power ladder cannot bridge the first rung when the prior is broad relative
    to the likelihood: with ~1e5 data cells the prior spread of ``log L`` is many
    orders of magnitude, so accuracy needs ``dbeta * sd(log L) <~ 1`` and hence
    ``dbeta ~ 1e-11`` at the bottom. Because the tempered spread falls roughly
    like ``1 / beta`` in that regime, a constant *ratio* between rungs keeps the
    per-rung increment controlled all the way up.

    The ``beta = 0`` endpoint is retained so the stepping-stone identity still
    telescopes to the full evidence; the first increment is then small enough
    that its contribution is negligible rather than dominant.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    if not 0.0 < beta_min < 1.0:
        raise ValueError("beta_min must lie strictly between 0 and 1")
    return np.r_[0.0, np.geomspace(beta_min, 1.0, n_steps)]


def _logmeanexp(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("log-likelihood samples must be non-empty and finite")
    maximum = float(np.max(values))
    return maximum + float(np.log(np.mean(np.exp(values - maximum))))


def stepping_stone_log_evidence(beta: np.ndarray, log_likelihood_samples: Iterable[np.ndarray]) -> tuple[float, np.ndarray, np.ndarray]:
    """Return forward and reverse stepping-stone estimates from one ladder.

    Forward uses draws at the lower beta, as in the standard stepping-stone
    identity.  Reverse uses draws at the upper beta.  They have the same limit;
    their finite-sample discrepancy is a useful ladder/mixing diagnostic.
    """
    beta = np.asarray(beta, dtype=float)
    if beta.ndim != 1 or beta.size < 2 or beta[0] != 0.0 or beta[-1] != 1.0:
        raise ValueError("beta must be a one-dimensional ladder beginning at 0 and ending at 1")
    if np.any(~np.isfinite(beta)) or np.any(np.diff(beta) <= 0.0):
        raise ValueError("beta must be finite and strictly increasing")
    samples = [np.asarray(values, dtype=float).reshape(-1) for values in log_likelihood_samples]
    if len(samples) != beta.size:
        raise ValueError("one log-likelihood sample array is required for every beta rung")

    increments = np.diff(beta)
    forward = np.asarray([
        _logmeanexp(increments[k] * samples[k]) for k in range(increments.size)
    ])
    reverse = np.asarray([
        -_logmeanexp(-increments[k] * samples[k + 1]) for k in range(increments.size)
    ])
    return float(np.sum(forward)), forward, reverse


def _load_rung(path: Path) -> tuple[float, np.ndarray]:
    with np.load(path) as archive:
        if "beta" not in archive or "log_likelihood" not in archive:
            raise ValueError(f"{path} must contain beta and log_likelihood")
        beta = float(np.asarray(archive["beta"]).reshape(()))
        log_likelihood = np.asarray(archive["log_likelihood"], dtype=float)
    return beta, log_likelihood


def aggregate_rungs(paths: Iterable[Path], *, bootstrap_draws: int = 200, seed: int = 0) -> dict[str, object]:
    """Aggregate saved rungs and estimate Monte-Carlo uncertainty by bootstrap."""
    loaded = sorted((_load_rung(Path(path)) for path in paths), key=lambda item: item[0])
    if not loaded:
        raise ValueError("at least one rung file is required")
    beta = np.asarray([item[0] for item in loaded])
    draws = [item[1].reshape(-1) for item in loaded]
    log_z, forward, reverse = stepping_stone_log_evidence(beta, draws)
    reverse_log_z = float(np.sum(reverse))

    rng = np.random.default_rng(seed)
    replicas = []
    for _ in range(bootstrap_draws):
        resampled = [values[rng.integers(values.size, size=values.size)] for values in draws]
        replicas.append(stepping_stone_log_evidence(beta, resampled)[0])
    return {
        "beta": beta.tolist(),
        "n_samples_per_rung": [int(values.size) for values in draws],
        "log_evidence_forward": log_z,
        "log_evidence_reverse": reverse_log_z,
        "forward_reverse_difference": log_z - reverse_log_z,
        "bootstrap_standard_error": float(np.std(replicas, ddof=1)) if len(replicas) > 1 else 0.0,
        "forward_log_ratios": forward.tolist(),
        "reverse_log_ratios": reverse.tolist(),
    }


def combine_independent_log_evidences(results: Iterable[dict[str, object]]) -> dict[str, float]:
    """Combine independent M0 channel evidences and their MC error estimates."""
    results = list(results)
    if not results:
        raise ValueError("at least one channel result is required")
    return {
        "log_evidence": float(sum(float(result["log_evidence_forward"]) for result in results)),
        "bootstrap_standard_error": float(np.sqrt(sum(
            float(result["bootstrap_standard_error"]) ** 2 for result in results
        ))),
    }


def log_bayes_factor(m1: dict[str, object], m0: dict[str, object]) -> dict[str, float]:
    """Return ``log Z_M1 - log Z_M0`` with independent MC uncertainty."""
    m1_log_z = float(m1["log_evidence_forward"])
    m1_se = float(m1["bootstrap_standard_error"])
    m0_log_z = float(m0["log_evidence"])
    m0_se = float(m0["bootstrap_standard_error"])
    return {
        "log_bayes_factor_m1_over_m0": m1_log_z - m0_log_z,
        "bootstrap_standard_error": float(np.hypot(m1_se, m0_se)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    ladder_parser = subparsers.add_parser("ladder", help="print a beta ladder as JSON")
    ladder_parser.add_argument("--n-steps", type=int, default=30)
    ladder_parser.add_argument("--alpha", type=float, default=0.3)
    aggregate_parser = subparsers.add_parser("aggregate", help="aggregate rung archives")
    aggregate_parser.add_argument("rungs", type=Path, nargs="+")
    aggregate_parser.add_argument("--bootstrap-draws", type=int, default=200)
    aggregate_parser.add_argument("--seed", type=int, default=0)
    aggregate_parser.add_argument("--output", type=Path)
    combine_parser = subparsers.add_parser("combine", help="sum independent channel evidence JSON files")
    combine_parser.add_argument("results", type=Path, nargs="+")
    combine_parser.add_argument("--output", type=Path)
    compare_parser = subparsers.add_parser("compare", help="compare joint M1 against combined M0")
    compare_parser.add_argument("--m1", type=Path, required=True)
    compare_parser.add_argument("--m0", type=Path, required=True)
    compare_parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "ladder":
        print(json.dumps(beta_ladder(args.n_steps, args.alpha).tolist()))
        return
    if args.command == "aggregate":
        result = aggregate_rungs(args.rungs, bootstrap_draws=args.bootstrap_draws, seed=args.seed)
    elif args.command == "combine":
        result = combine_independent_log_evidences(
            json.loads(path.read_text()) for path in args.results
        )
    else:
        result = log_bayes_factor(json.loads(args.m1.read_text()), json.loads(args.m0.read_text()))
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)


if __name__ == "__main__":
    main()
