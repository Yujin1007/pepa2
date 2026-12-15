"""Evaluation against the exact posterior under the TRUE target prior N(MU_T, I).

The reference is computed per coordinate. (The upstream repository's accurate_posterior helper
averaged the coordinates of a single observation into one scalar mean, which distorts the metrics.)
"""
import numpy as np

from .config import DIM, MU_T, N_DRAWS, NOISE_STD, PRIOR_STD


def target_posterior(x):
    """Exact posterior N(mean, sd^2 I) under the true target prior, per coordinate."""
    precision = 1 / PRIOR_STD ** 2 + 1 / NOISE_STD ** 2
    mean = (MU_T / PRIOR_STD ** 2 + np.asarray(x, dtype=float) / NOISE_STD ** 2) / precision
    return mean, np.full(DIM, np.sqrt(1 / precision))


def target_reference(x):
    """Draws from the exact target posterior (seed 30000), with its mean and SD."""
    mean, sd = target_posterior(x)
    draws = np.random.default_rng(30000).normal(mean, sd, (N_DRAWS, DIM))
    return draws, mean, sd


def sample(trainer, x):
    """N_DRAWS posterior draws from a trained network for one observation."""
    inputs = {"parameters": np.zeros((1, DIM), dtype=np.float32),
              "direct_conditions": np.array([x], dtype=np.float32)}
    return np.asarray(trainer.amortizer.sample(inputs, n_samples=N_DRAWS)).reshape(N_DRAWS, DIM)


def error(draws, mean, sd):
    """RMSE of posterior mean/SD vs the reference; None if any draw is non-finite.

    (The NPE-only baseline returns NaN at mu_obs = 50.)
    """
    nonfinite = int((~np.isfinite(draws)).any(axis=1).sum())
    if nonfinite:
        return dict(mean_rmse=None, sd_rmse=None, nonfinite_draws=nonfinite)
    return dict(mean_rmse=float(np.sqrt(np.mean((draws.mean(0) - mean) ** 2))),
                sd_rmse=float(np.sqrt(np.mean((draws.std(0) - sd) ** 2))), nonfinite_draws=0)


def heldout_metrics(trainer, observations):
    """Per-observation and averaged error vs the true-target posterior."""
    rows = []
    for x in observations:
        mean, sd = target_posterior(x)
        rows.append(error(sample(trainer, x), mean, sd))
    failed = sum(r["mean_rmse"] is None for r in rows)
    aggregate = None if failed else {k: float(np.mean([r[k] for r in rows])) for k in ("mean_rmse", "sd_rmse")}
    return dict(total=len(rows), failed=failed, aggregate=aggregate, per_observation=rows)
