from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from experiments.multivariate_normal import network_config as analytic_likelihood
from experiments.multivariate_normal.accurate_posterior import (
    analytic_posterior_draws,
    posterior_bias,
    posterior_mmd,
)
from experiments.multivariate_normal.generative_model import get_generative_model

from experiments.multivariate_normal.estimated_likelihood.network_config import (
    get_trainer,
    get_trainer_no_sc,
)
from experiments.multivariate_normal.plots import reference_scatter, comparison_lines
from src.self_consistency_real.utils import delete_checkpoints


def train_model(estimated_likelihood: bool, replication: int, rerun=True):
    rng = np.random.default_rng(replication)
    subfolder = (
        "estimated_likelihood" if estimated_likelihood else "analytic_likelihood"
    )
    checkpoint_dir = (
        Path(__file__).parents[0]
        / "checkpoints"
        / subfolder
        / f"npe_with_sc_{replication}"
    )

    generative_model = get_generative_model(rng=rng)
    train_data = generative_model(1024)

    if estimated_likelihood:
        trainer = get_trainer(rng=rng, checkpoint_path=checkpoint_dir)
    else:
        trainer = analytic_likelihood.get_trainer(
            rng=rng, checkpoint_path=checkpoint_dir
        )
    if rerun or trainer.loss_history.latest == 0:
        delete_checkpoints(checkpoint_dir)
        trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)

    return trainer


def train_model_no_sc(estimated_likelihood: bool, replication: int, rerun=True):
    rng = np.random.default_rng(replication)
    subfolder = (
        "estimated_likelihood" if estimated_likelihood else "analytic_likelihood"
    )
    checkpoint_dir = (
        Path(__file__).parents[0]
        / "checkpoints"
        / subfolder
        / f"npe_only_{replication}"
    )

    generative_model = get_generative_model(rng=rng)
    train_data = generative_model(1024)

    if estimated_likelihood:
        trainer = get_trainer_no_sc(rng=rng, checkpoint_path=checkpoint_dir)
    else:
        trainer = analytic_likelihood.get_trainer_no_sc(
            rng=rng, checkpoint_path=checkpoint_dir
        )
    if rerun or trainer.loss_history.latest == 0:
        delete_checkpoints(checkpoint_dir)
        trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)

    return trainer


def posterior_metrics():
    # shape:
    # metric (mean_bias, std_bias, mmd),
    # estimated likelihood (True, False),
    # location (range(12))
    # replication (range(10)).
    metrics = np.zeros((3, 2, 12, 10))

    for likelihood_idx, estimated_likelihood in enumerate([True, False]):
        for replication in range(10):
            trainer = train_model(estimated_likelihood, replication, rerun=False)
            for location in range(12):
                mean, std = posterior_bias(trainer, [location] * 10)
                mmd = posterior_mmd(trainer, [location] * 10)

                metrics[0, likelihood_idx, location, replication] = mean[0]
                metrics[1, likelihood_idx, location, replication] = std[0]
                metrics[2, likelihood_idx, location, replication] = mmd

    return metrics


def posterior_metrics_no_sc():
    # shape:
    # metric (mean_bias, std_bias, mmd),
    # estimated likelihood (True, False),
    # location (range(12))
    # replication (range(10)).
    metrics = np.zeros((3, 2, 12, 10))

    for likelihood_idx, estimated_likelihood in enumerate([True, False]):
        for replication in range(10):
            trainer = train_model_no_sc(estimated_likelihood, replication, rerun=False)
            for location in range(12):
                mean, std = posterior_bias(trainer, [location] * 10)
                mmd = posterior_mmd(trainer, [location] * 10)

                metrics[0, likelihood_idx, location, replication] = mean[0]
                metrics[1, likelihood_idx, location, replication] = std[0]
                metrics[2, likelihood_idx, location, replication] = mmd

    return metrics


def posterior_metric_plot():
    metrics = posterior_metrics()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes = axes.flatten()

    titles = [r"$\mu$-bias", r"$\sigma$-bias", r"posterior distance"]
    ylabels = [
        r"$\mu_{\text{est.}} - \mu_{\text{true}}$",
        r"$\sigma_{\text{est.}} - \sigma_{\text{true}}$",
        "MMD",
    ]
    labels = ["estimated", "analytic"]
    offsets = [-0.1, 0.1]

    for i, ax in enumerate(axes):
        means = [np.mean(metrics[i, idx, :, :], axis=-1) for idx in range(2)]
        stds = [np.std(metrics[i, idx, :, :], axis=-1) for idx in range(2)]

        axes[i] = comparison_lines(
            ax,
            means,
            stds,
            linestyles=[":", "-."],
            colors=["#aebac5", "#052744"],
            offsets=offsets,
            labels=labels,
            ylabel=ylabels[i],
            title=titles[i],
        )

    fig.supxlabel("observed data location\n\n", fontsize=16)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower right",
        ncol=3,
        fontsize=16,
        title="likelihood",
        title_fontsize=16,
        bbox_to_anchor=(1, 0),
        frameon=False,
    )

    fig.tight_layout()

    path = Path(__file__).parents[0] / "plots" / "posterior_metric_plot.pdf"
    fig.savefig(path)

    return fig


def posterior_scatter_plot():
    trainer = train_model(True, 0, rerun=False)
    trainer_no_sc = train_model_no_sc(True, 0, rerun=False)

    fig, axes = plt.subplots(nrows=3, ncols=4, sharex=True, sharey=True)
    axes = axes.flatten()

    # scatter plots
    for i, ax in enumerate(axes):
        input_dict = {
            "parameters": np.array([[0.0] * 10], dtype=np.float32),
            "direct_conditions": np.array([[i] * 10], dtype=np.float32),
            "conditions": np.array([[0.0] * 10], dtype=np.float32),
            "observables": np.array([[i] * 10], dtype=np.float32),
        }
        posterior_draws = trainer.amortizer.sample(
            input_dict, n_lik_samples=100, n_post_samples=100
        )["posterior_samples"]
        accurate_draws = analytic_posterior_draws(
            [i] * 10,
            prior_mean=[0.0] * 10,
            prior_std=[1.0] * 10,
            y_std=None,
            n_samples=100,
        )
        no_sc_posterior = trainer_no_sc.amortizer.sample(
            input_dict, n_lik_samples=100, n_post_samples=100
        )["posterior_samples"]

        axes[i] = reference_scatter(
            ax,
            posterior_draws,
            accurate_draws,
            no_sc_posterior=no_sc_posterior,
            title=f"μ={i}",
        )

    # legend
    handles = [
        Patch(color="#052744", label="NPE + SC"),
        Patch(color="grey", label="NPE only"),
        Patch(color="#adcae6", label="reference"),
    ]

    fig.legend(
        handles=handles,
        loc="lower right",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(1, 0.0),
    )

    # labels
    subxlabel = fig.supxlabel("dimension 1\n\n")
    subxlabel.set_y(0.05)

    fig.supylabel("dimension 2")

    fig.tight_layout()

    path = Path(__file__).parents[0] / "plots" / "posterior_scatter.pdf"

    fig.savefig(path)

    return fig


if __name__ == "__main__":
    for estimated_likelihood in [True, False]:
        for replication in range(10):
            train_model(estimated_likelihood, replication, rerun=False)
            train_model_no_sc(estimated_likelihood, replication, rerun=False)

    posterior_metric_plot()
