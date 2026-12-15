"""Contour figures. Works from saved draws only, so it never needs TensorFlow or a checkpoint."""
import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import seaborn as sns

from .config import BASELINE_COLOR, BASELINE_LABEL, MU_T, OBSERVED_MEANS

# Sized for a full-width LaTeX figure (about 7 x 2 in): include it at width=\textwidth so the
# fonts below print at their nominal size.
FIGSIZE = (7, 2)
FONT_SIZE = 8  # axis labels, panel titles and legend
TICK_SIZE = 6.5
LINE_WIDTH = 0.8
MARKER_SIZE = 3  # in points, as for Line2D; scatter takes the square of it
REFERENCE_COLOR, REFERENCE_MEAN_COLOR = "grey", "dimgrey"
BASELINE_MEAN_COLOR = "#7b001b"
MARKERS = dict(method="s", reference="v", baseline="+")


def contour_panel(ax, draws, reference, baseline, title, baseline_contour,
                  color="#2a63bb", marker_color="navy"):
    """Grey reference, method colour, red NPE only; a marker at each posterior mean."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=FONT_SIZE, pad=3)
    s = MARKER_SIZE ** 2
    sns.kdeplot(x=reference[:, 0], y=reference[:, 1], ax=ax, color=REFERENCE_COLOR, levels=6,
                linewidths=LINE_WIDTH, alpha=0.9)
    ax.scatter(*reference[:, :2].mean(0), color=REFERENCE_MEAN_COLOR, marker=MARKERS["reference"],
               zorder=120, s=s, linewidths=0)
    draws = draws[np.isfinite(draws[:, :2]).all(1)]  # nothing is drawn if no draw is finite
    if len(draws):
        sns.kdeplot(x=draws[:, 0], y=draws[:, 1], ax=ax, color=color, levels=6,
                    alpha=0.9, linewidths=LINE_WIDTH)
        ax.scatter(*draws[:, :2].mean(0), color=marker_color, marker=MARKERS["method"], zorder=100,
                   s=s, linewidths=0)
    ax.scatter(*baseline[:, :2].mean(0), color=BASELINE_MEAN_COLOR, marker=MARKERS["baseline"], zorder=5,
               s=s * 1.5, linewidths=LINE_WIDTH)
    # The NPE-only contour is drawn only in the first (mu_obs = 0) panel.
    if baseline_contour:
        sns.kdeplot(x=baseline[:, 0], y=baseline[:, 1], ax=ax, levels=6, alpha=1,
                    color=BASELINE_COLOR, linewidths=LINE_WIDTH)


def _legend_handles(method):
    """A contour entry and a mean-marker entry per distribution, ordered to fill the legend column by column."""
    contour = lambda color, label: Line2D([], [], color=color, lw=1.2, label=label)
    mean = lambda color, marker, label: Line2D([], [], color=color, marker=marker, ls="none",
                                               markersize=MARKER_SIZE + 1, label=label)
    reference = rf"reference ($\mu_t$={MU_T:g})"
    return [contour(method.color, method.label),
            mean(method.marker_color, MARKERS["method"], f"{method.label} mean"),
            contour(BASELINE_COLOR, BASELINE_LABEL),
            mean(BASELINE_MEAN_COLOR, MARKERS["baseline"], f"{BASELINE_LABEL} mean"),
            contour(REFERENCE_COLOR, reference),
            mean(REFERENCE_MEAN_COLOR, MARKERS["reference"], "reference mean")]


def plot(draws, references, baselines, method, path):
    """One panel per observed mean: method draws, reference draws and NPE-only draws (N_DRAWS, DIM) each."""
    fig, axes = plt.subplots(1, len(OBSERVED_MEANS), figsize=FIGSIZE, squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.02)
    for i, (ax, observed_mean, method_draws, reference, baseline) in enumerate(
            zip(axes[0], OBSERVED_MEANS, draws, references, baselines)):
        contour_panel(ax, method_draws, reference, baseline,
                      r"$\mu_{\text{obs}}$=" + str(observed_mean), baseline_contour=i == 0,
                      color=method.color, marker_color=method.marker_color)
        ax.tick_params(axis="both", labelsize=TICK_SIZE, length=2, pad=1.5, width=0.6)
        ax.spines[["left", "bottom"]].set_linewidth(0.6)
        ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.set_xlabel(r"$\theta_1$", fontsize=FONT_SIZE, labelpad=1)
        ax.set_ylabel(r"$\theta_2$" if i == 0 else "", fontsize=FONT_SIZE, labelpad=1)
        # Zoom each panel around the central 99% of method/reference draws.
        # Distant NPE-only markers may fall outside this close-up.
        # Only finite draws count; a method with no finite draws (e.g. at mu_obs = 50) uses the reference.
        finite = [s[np.isfinite(s[:, :2]).all(1), :2] for s in (method_draws, reference)]
        bounds = np.array([np.quantile(s, [0.005, 0.995], axis=0) for s in finite if len(s)])
        low, high = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
        padding = 0.2 * np.maximum(high - low, 0.1)
        ax.set_xlim(low[0] - padding[0], high[0] + padding[0])
        ax.set_ylim(low[1] - padding[1], high[1] + padding[1])
    fig.legend(handles=_legend_handles(method), loc="outside lower center", ncol=3, frameon=False,
               fontsize=FONT_SIZE, handlelength=1.5, columnspacing=1.5, borderaxespad=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)  # no bbox_inches="tight", so the PDF keeps exactly FIGSIZE
    plt.close(fig)
