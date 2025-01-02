import numpy as np
from matplotlib.axes._axes import Axes


def posterior_scatter_subplot(
    ax: Axes, posterior_draws: np.ndarray, accurate_mean: np.ndarray | None, title=""
):
    ax.scatter(posterior_draws[:, 0], posterior_draws[:, 1], color="maroon", s=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title)

    if accurate_mean is not None:
        ax.scatter(accurate_mean[0], accurate_mean[1], color="blue")

    return ax
