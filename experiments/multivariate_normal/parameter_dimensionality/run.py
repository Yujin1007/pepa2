from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from experiments.multivariate_normal.accurate_posterior import (
    stan_posterior_draws,
)
from experiments.multivariate_normal.generative_model import get_generative_model
from experiments.multivariate_normal.network_config import (
    get_trainer,
    get_trainer_no_sc,
)
from experiments.multivariate_normal.plots import reference_scatter
from src.self_consistency_real.utils import delete_checkpoints


def train_model(dimension: int, replication: int, rerun=True):
    rng = np.random.default_rng(replication)
    checkpoint_dir = (
        Path(__file__).parents[0]
        / "checkpoints"
        / f"dim_{dimension}"
        / f"npe_with_sc_{replication}"
    )

    generative_model = get_generative_model(dimension=dimension, rng=rng)
    train_data = generative_model(1024)

    trainer = get_trainer(dimension=dimension, rng=rng, checkpoint_path=checkpoint_dir)
    if rerun or trainer.loss_history.latest == 0:
        delete_checkpoints(checkpoint_dir)
        trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)

    return trainer


def train_model_no_sc(dimension: int, replication: int, rerun=True):
    rng = np.random.default_rng(replication)
    checkpoint_dir = (
        Path(__file__).parents[0]
        / "checkpoints"
        / f"dim_{dimension}"
        / f"npe_only_{replication}"
    )

    generative_model = get_generative_model(dimension=dimension, rng=rng)
    train_data = generative_model(1024)

    trainer = get_trainer_no_sc(
        dimension=dimension, rng=rng, checkpoint_path=checkpoint_dir
    )
    if rerun or trainer.loss_history.latest == 0:
        delete_checkpoints(checkpoint_dir)
        trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)

    return trainer


if __name__ == "__main__":
    for dimension in [2, 10, 100]:
        for replication in range(10):
            train_model(dimension, replication, rerun=False)
            train_model_no_sc(dimension, replication, rerun=False)
