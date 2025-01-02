from pathlib import Path
import numpy as np
from cmdstanpy import CmdStanModel
import logging

logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL)


def analytical_posterior(
    y: list | np.ndarray,
    prior_mean: list | np.ndarray,
    prior_std: list | np.ndarray,
    y_std=None | np.ndarray,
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


def stan_posterior(
    y: list | np.ndarray,
    prior_mean: list | np.ndarray,
    prior_std: list | np.ndarray,
    y_std=None,
):
    if y_std is None:
        y_std = np.full(len(y), 1.0)

    path = str(Path(__file__).parents[0] / "normal_dim_2.stan")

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
        fit = model.sample(data, show_progress=False)
    finally:
        logger.setLevel(level)

    theta = fit.draws_pd("theta")
    post_mean = np.mean(np.array(theta), 0)
    post_std = np.std(np.array(theta), 0)

    return post_mean, post_std
