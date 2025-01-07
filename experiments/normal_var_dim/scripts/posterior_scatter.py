from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from experiments.normal_var_dim.accurate_posterior import (
    stan_posterior_draws,
)
from experiments.normal_var_dim.generative_model import get_generative_model
from experiments.normal_var_dim.network_config import get_trainer, get_trainer_no_sc
from experiments.normal_var_dim.plots import reference_scatter_2
from src.self_consistency_real.utils import delete_checkpoints


def train_model(dimension=2, rng=np.random.default_rng(), rerun=True):
    checkpoint_dir = (
        Path(__file__).parents[1] / "checkpoints" / f"npe_with_sc_{dimension}"
    )

    generative_model = get_generative_model(dimension=dimension, rng=rng)
    train_data = generative_model(1024)

    trainer = get_trainer(dimension=dimension, rng=rng, checkpoint_path=checkpoint_dir)
    if rerun or trainer.loss_history.latest == 0:
        delete_checkpoints(checkpoint_dir)
        trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)

    return trainer


def train_model_no_sc(dimension=2, rng=np.random.default_rng(), rerun=True):
    checkpoint_dir = (
        Path(__file__).parents[1] / "checkpoints" / f"npe_no_sc_{dimension}"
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


def posterior_scatter(
    dimension=2, rng=np.random.default_rng(), self_consistency=True, rerun=True
):
    if self_consistency:
        trainer = train_model(dimension=dimension, rng=rng, rerun=rerun)
    else:
        trainer = train_model_no_sc(dimension=dimension, rng=rng, rerun=rerun)

    fig, axes = plt.subplots(nrows=3, ncols=4, sharex=True, sharey=True)
    axes = axes.flatten()

    # scatter plots
    for i, ax in enumerate(axes):
        input_dict = {
            "parameters": np.array([[1.0] * dimension], dtype=np.float32),
            "direct_conditions": np.array([[i] * dimension], dtype=np.float32),
        }
        posterior_draws = trainer.amortizer.sample(input_dict, n_samples=100)
        accurate_draws = stan_posterior_draws(
            [i] * dimension,
            prior_mean=[1] * dimension,
            prior_std=[1] * dimension,
            n_samples=100,
        )

        axes[i] = reference_scatter_2(
            ax, posterior_draws, accurate_draws, title=f"μ={i}"
        )

    # legend
    npe_label = "NPE + SC" if self_consistency else "NPE"
    handles = [
        Patch(color="#052744", label=npe_label),
        Patch(color="#adcae6", label="reference"),
    ]

    fig.legend(
        handles=handles,
        loc="lower right",
        frameon=False,
        ncol=2,
        bbox_to_anchor=(1, 0.025),
    )

    # labels
    fig.supxlabel("dimension 1")
    fig.supylabel("dimension 2")

    fig.tight_layout()

    if self_consistency:
        path = (
            Path(__file__).parents[1] / "plots" / f"posterior_scatter_{dimension}.pdf"
        )
    else:
        path = (
            Path(__file__).parents[1]
            / "plots"
            / f"posterior_scatter_no_sc_{dimension}.pdf"
        )

    fig.savefig(path)

    return fig


if __name__ == "__main__":
    for dimension in [2, 10, 100]:
        rng = np.random.default_rng(123)
        posterior_scatter(dimension=dimension, rng=rng, rerun=True)

        rng = np.random.default_rng(123)
        posterior_scatter(
            dimension=dimension, rng=rng, self_consistency=False, rerun=True
        )
