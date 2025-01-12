from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from bayesflow.computational_utilities import maximum_mean_discrepancy
from bayesflow.trainers import Trainer

from experiments.multivariate_normal.accurate_posterior import (
    analytic_posterior,
    analytic_posterior_draws,
)
from experiments.multivariate_normal.generative_model import get_generative_model
from experiments.multivariate_normal.network_config import (
    get_trainer,
    get_trainer_no_sc,
)
from experiments.multivariate_normal.plots import comparison_lines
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


def posterior_bias(trainer: Trainer, observed_data: list):
    D = len(observed_data)
    input_dict = {
        "parameters": np.array([[0.0] * D], dtype=np.float32),
        "direct_conditions": np.array([observed_data], dtype=np.float32),
    }
    posterior_draws = trainer.amortizer.sample(input_dict, n_samples=50000)

    posterior_mean = np.mean(posterior_draws, axis=0)
    posterior_std = np.std(posterior_draws, axis=0)

    accurate_posterior = analytic_posterior(
        observed_data, prior_mean=[0.0] * D, prior_std=[1.0] * D
    )

    mean_bias = posterior_mean - accurate_posterior[0]
    std_bias = posterior_std - accurate_posterior[1]

    return mean_bias, std_bias


def posterior_mmd(trainer: Trainer, observed_data: list):
    D = len(observed_data)

    input_dict = {
        "parameters": np.array([[0.0] * D], dtype=np.float32),
        "direct_conditions": np.array([observed_data], dtype=np.float32),
    }
    posterior_draws = trainer.amortizer.sample(input_dict, n_samples=1000)
    accurate_draws = analytic_posterior_draws(
        observed_data, prior_mean=[0.0] * D, prior_std=[1.0] * D, n_samples=1000
    ).astype(np.float32)

    mmd = maximum_mean_discrepancy(posterior_draws, accurate_draws)

    return mmd


def posterior_metrics():
    # shape:
    # metric (mean_bias, std_bias, mmd),
    # dimension (2, 10, 100),
    # location (range(12))
    # replication (range(10)).
    metrics = np.zeros((3, 3, 12, 10))

    for dim_idx, dimension in enumerate((2, 10, 100)):
        for replication in range(10):
            trainer = train_model(dimension, replication, rerun=False)
            for location in range(12):
                mean, std = posterior_bias(trainer, [location] * dimension)
                mmd = posterior_mmd(trainer, [location] * dimension)

                metrics[0, dim_idx, location, replication] = mean[0]
                metrics[1, dim_idx, location, replication] = std[0]
                metrics[2, dim_idx, location, replication] = mmd

    return metrics


def posterior_metrics_no_sc():
    # shape:
    # metric (mean_bias, std_bias, mmd),
    # dimension (2, 10, 100),
    # location (range(12))
    # replication (range(10)).
    metrics = np.zeros((3, 3, 12, 10))

    for dim_idx, dimension in enumerate((2, 10, 100)):
        for replication in range(10):
            trainer = train_model_no_sc(dimension, replication, rerun=False)
            for location in range(12):
                mean, std = posterior_bias(trainer, [location] * dimension)
                mmd = posterior_mmd(trainer, [location] * dimension)

                metrics[0, dim_idx, location, replication] = mean[0]
                metrics[1, dim_idx, location, replication] = std[0]
                metrics[2, dim_idx, location, replication] = mmd

    return metrics


def posterior_metric_plot():
    metrics = posterior_metrics()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes = axes.flatten()

    titles = [r"$\mu$-bias", r"$\sigma$-bias", r"distance"]
    ylabels = [
        r"$\mu_{\text{est.}} - \mu_{\text{true}}$",
        r"$\sigma_{\text{est.}} - \sigma_{\text{true}}$",
        "MMD",
    ]
    labels = ["2", "10", "100"]
    offsets = [-0.2, 0, 0.2, 0]

    for i, ax in enumerate(axes):
        means = [np.mean(metrics[i, dim_idx, :, :], axis=-1) for dim_idx in range(3)]
        stds = [np.std(metrics[i, dim_idx, :, :], axis=-1) for dim_idx in range(3)]

        axes[i] = comparison_lines(
            ax,
            means,
            stds,
            linestyles=[":", "-.", "--", "solid"],
            colors=["#aebac5", "#648198", "#052744", "black"],
            offsets=offsets,
            labels=labels,
            ylabel=ylabels[i],
            title=titles[i],
        )

    fig.supxlabel("data location\n\n", fontsize=16)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower right",
        ncol=3,
        fontsize=16,
        title="Dimension",
        title_fontsize=16,
        bbox_to_anchor=(1, 0),
        frameon=False,
    )

    fig.tight_layout()

    path = Path(__file__).parents[0] / "plots" / "posterior_metric_plot.pdf"
    fig.savefig(path)

    return fig


if __name__ == "__main__":
    for dimension in [2, 10, 100]:
        for replication in range(10):
            train_model(dimension, replication, rerun=False)
            train_model_no_sc(dimension, replication, rerun=False)
