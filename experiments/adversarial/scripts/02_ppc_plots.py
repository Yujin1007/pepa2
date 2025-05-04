import matplotlib.pyplot as plt
import numpy as np

from experiments.adversarial.attack import best_perturbation


def ppc_plot(trainer, theta, x, delta):
    # x: (1, 200)
    fig, axarr = plt.subplots(1, 2, figsize=(24, 4))

    # original input
    # theta = trainer.amortizer.sample({"summary_conditions": x}, n_samples=15000)
    pred = trainer.generative_model.simulator(theta)["sim_data"]

    axarr[0] = lineplot_(axarr[0], x, pred[::100, :])

    # perturbated input
    epsilon = best_perturbation(trainer, theta, x, delta=delta)
    theta_pert = trainer.amortizer.sample(
        {"summary_conditions": x + epsilon}, n_samples=15000
    )
    pred = trainer.generative_model.simulator(theta_pert)["sim_data"]

    axarr[1] = lineplot_(axarr[1], x + epsilon, pred[::100, :])

    fig.supxlabel("time [s]")
    fig.supylabel("membrane potential [V]")

    fig.tight_layout()

    return fig


def lineplot_(ax, x, pred):
    # x: (1, 200)
    # pred: (n_samples, 200)

    # ground truth
    ax.plot(np.linspace(0, 60, len(x[0])), x[0], color="#012F47", zorder=1)

    # posterior predictive draws
    for i in range(pred.shape[0]):
        ax.plot(
            np.linspace(0, 60, len(x[0])),
            pred[i],
            color="#AAAAAA",
            alpha=0.05,
            zorder=0,
        )

    # hide spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax
