import numpy as np
from matplotlib.axes._axes import Axes
from matplotlib.ticker import MaxNLocator


def reference_scatter(
    ax: Axes,
    posterior_draws: np.ndarray,
    accurate_posterior: np.ndarray,
    no_sc_posterior=None,
    posterior_label="posterior",
    accurate_label="reference",
    title="",
):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title)

    ax.scatter(
        accurate_posterior[:, 0],
        accurate_posterior[:, 1],
        label=accurate_label,
        color="grey",
        alpha=0.8,
        s=0.5,
    )

    ax.scatter(
        posterior_draws[:, 0],
        posterior_draws[:, 1],
        label=posterior_label,
        color="#001842",
        alpha=0.8,
        s=0.5,
    )

    if no_sc_posterior is not None:
        ax.scatter(
            no_sc_posterior[:, 0],
            no_sc_posterior[:, 1],
            label="no_sc_posterior",
            s=1,
            alpha=0.8,
            color="#b33b4b",
            zorder=0,
        )

    return ax


def comparison_lines(
    ax: Axes,
    y_values: list[list],
    std_deviations: list[list],
    title="",
    ylabel="",
    labels=None,
    colors=None,
    linestyles=None,
    offsets=None,
):
    if labels is None:
        labels = [i for i in range(len(y_values))]

    if colors is None:
        colors = [None for _ in range(len(y_values))]

    if linestyles is None:
        linestyles = ["solid" for _ in range(len(y_values))]

    if offsets is None:
        offsets = [0 for _ in range(len(y_values))]

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_ylabel(ylabel, fontsize=18)
    ax.set_xlabel("observed data location", fontsize=16)
    ax.set_title(title, fontsize=18)
    ax.tick_params(axis="both", labelsize=14)

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    for i, y in enumerate(y_values):
        num_conditions = len(y)

        ax.errorbar(
            [x + offsets[i] for x in range(num_conditions)],
            y,
            yerr=std_deviations[i],
            capsize=2,
            label=labels[i],
            linestyle=linestyles[i],
            color=colors[i],
        )

    ax.axhline(0, linestyle="dotted", color="black")

    return ax
