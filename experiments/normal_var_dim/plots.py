import numpy as np
from matplotlib.axes._axes import Axes


def reference_scatter_1(
    ax: Axes, posterior_draws: np.ndarray, accurate_mean: np.ndarray | None, title=""
):
    ax.scatter(
        posterior_draws[:, 0], posterior_draws[:, 1], color="#052744", alpha=0.8, s=0.5
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title)

    if accurate_mean is not None:
        ax.scatter(accurate_mean[0], accurate_mean[1], color="#adcae6")

    return ax


def reference_scatter_2(
    ax: Axes,
    posterior_draws: np.ndarray,
    accurate_posterior: np.ndarray,
    posterior_label="posterior",
    accurate_label="reference",
    title="",
):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title)

    ax.scatter(
        posterior_draws[:, 0],
        posterior_draws[:, 1],
        label=posterior_label,
        color="#052744",
        alpha=0.8,
        s=0.5,
    )
    ax.scatter(
        accurate_posterior[:, 0],
        accurate_posterior[:, 1],
        label=accurate_label,
        color="#adcae6",
        s=0.5,
    )

    return ax
