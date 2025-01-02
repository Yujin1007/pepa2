from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.normal_dim_2.accurate_posterior import (
    stan_posterior,
)
from experiments.normal_dim_2.generative_model import get_generative_model
from experiments.normal_dim_2.network_config import get_trainer
from experiments.normal_dim_2.plots import posterior_scatter_subplot
from src.self_consistency_real.utils import delete_checkpoints


def train_model(rng=np.random.default_rng(), rerun=True):
    checkpoint_dir = (
        Path(__file__).parents[1] / "checkpoints" / "sc_increasing_misspecification"
    )

    generative_model = get_generative_model(rng=rng)
    train_data = generative_model(1024)

    trainer = get_trainer(rng=rng, checkpoint_path=checkpoint_dir)
    if rerun or trainer.loss_history.latest == 0:
        delete_checkpoints(checkpoint_dir)
        trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)

    return trainer


def posterior_scatter(rng=np.random.default_rng(), rerun=True):
    trainer = train_model(rng=rng, rerun=rerun)

    fig, axes = plt.subplots(nrows=3, ncols=4, sharex=True, sharey=True)
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        input_dict = {
            "parameters": np.array([[1.0, 1.0]], dtype=np.float32),
            "direct_conditions": np.array([[i, i]], dtype=np.float32),
        }
        posterior_draws = trainer.amortizer.sample(input_dict, n_samples=2000)
        accurate_mean, _ = stan_posterior([i, i], prior_mean=1, prior_std=1)

        axes[i] = posterior_scatter_subplot(
            ax,
            posterior_draws,
            np.array([accurate_mean, accurate_mean]),
        )

    path = Path(__file__).parents[1] / "plots" / "sc_increasing_misspecification.pdf"
    fig.savefig(path)

    return fig


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    posterior_scatter(rng=rng, rerun=False)
