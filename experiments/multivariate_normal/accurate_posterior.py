import logging
from pathlib import Path

import numpy as np
from cmdstanpy import CmdStanModel
from scipy.stats import multivariate_normal


def analytic_posterior(
    y: list | np.ndarray,
    prior_mean: list | np.ndarray,
    prior_std: list | np.ndarray,
    y_std=None,
):
    if y_std is None:
        y_std = np.full(len(y), 1.0)

    y = np.array(y)
    prior_mean = np.array(prior_mean)
    prior_std = np.array(prior_std)
    y_std = np.array(y_std)

    post_var = 1 / (1 / prior_std**2 + 1 / y_std**2)
    post_mean = post_var * (prior_mean / prior_std**2 + y / y_std**2)

    return post_mean, np.sqrt(post_var)


def analytic_posterior_draws(
    y: list | np.ndarray,
    prior_mean: list | np.ndarray,
    prior_std: list | np.ndarray,
    y_std=None,
    n_samples: int = 200,
):
    D = len(y)
    if y_std is None:
        y_std = np.full(len(y), 1.0)

    post_mean, post_std = analytic_posterior(y, prior_mean, prior_std, y_std)
    post_var = post_std**2
    draws = multivariate_normal.rvs(
        post_mean * D, np.diag(post_var * D), size=n_samples
    )

    return draws


def stan_posterior_draws(
    y: list | np.ndarray,
    prior_mean: list | np.ndarray,
    prior_std: list | np.ndarray,
    y_std=None,
    n_samples: int = 200,
):
    if y_std is None:
        y_std = np.full(len(y), 1.0)

    path = str(Path(__file__).parents[0] / "stan" / "normal_dim_2.stan")

    data = {
        "N": 1,
        "D": len(y),
        "y": np.array(y),
        "prior_mean": np.array(prior_mean),
        "prior_std": np.array(prior_std),
        "y_std": np.array(y_std),
    }

    logger = logging.getLogger("cmdstanpy")
    level = logger.level

    try:
        logger.setLevel(logging.CRITICAL)
        model = CmdStanModel(stan_file=path)
        fit = model.sample(data, show_progress=False, iter_sampling=n_samples // 4)
    finally:
        logger.setLevel(level)

    theta = fit.draws_pd("theta")

    return np.array(theta)
