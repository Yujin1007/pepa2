"""Datasets. Every seed is fixed, so each dataset is identical across methods and runs."""
import numpy as np

from .config import DIM, MU_T, N_HELDOUT, N_MIX_FITTED, N_MIX_SOURCE, N_SOURCE, N_TARGET, NOISE_STD, \
    OBSERVED_MEANS, PRIOR_STD


def training_data():
    """D_s: N_SOURCE pairs, theta ~ N(0, I), x ~ N(theta, I), seed 0.

    Also returns the generator, which the trainers are built with (as in the original sweep).
    """
    from experiments.multivariate_normal.generative_model import get_generative_model  # TensorFlow

    rng = np.random.default_rng(0)
    data = get_generative_model(dimension=DIM, rng=rng)(N_SOURCE)
    return data, rng


def mix_data(eta_hat, seed=30000):
    """D_mix: the first N_MIX_SOURCE pairs of D_s plus N_MIX_FITTED simulations from N(eta_hat, I)."""
    source, rng = training_data()
    fitted_rng = np.random.default_rng(seed)
    theta = fitted_rng.normal(np.asarray(eta_hat), PRIOR_STD, (N_MIX_FITTED, DIM))
    x = fitted_rng.normal(theta, NOISE_STD)
    data = dict(source)
    data["prior_draws"] = np.concatenate([source["prior_draws"][:N_MIX_SOURCE], theta]).astype(np.float32)
    data["sim_data"] = np.concatenate([source["sim_data"][:N_MIX_SOURCE], x]).astype(np.float32)
    return data, rng


def _target(n, seed):
    """theta ~ N(MU_T, I), x ~ N(theta, I); the latents are discarded."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(MU_T, PRIOR_STD, (n, DIM))
    return rng.normal(theta, NOISE_STD)


def target_observations():
    """D_t: the unlabeled target data every method adapts to (seed 10000)."""
    return _target(N_TARGET, 10000)


def heldout_target_observations():
    """Fresh target data for evaluation only (seed 20000)."""
    return _target(N_HELDOUT, 20000)


def grid_observations():
    """One observation near mu_obs * 1 for each figure panel (seed 0)."""
    rng = np.random.default_rng(0)
    return [rng.normal(loc=[m] * DIM, scale=0.1) for m in OBSERVED_MEANS]
