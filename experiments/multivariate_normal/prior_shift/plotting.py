"""Contour figures. Works from saved draws only, so it never needs TensorFlow or a checkpoint."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import seaborn as sns

from .config import BASELINE_COLOR, BASELINE_LABEL, MU_T, OBSERVED_MEANS


def contour_panel(ax, draws, reference, baseline, title, baseline_contour,
                  color="#2a63bb", marker_color="navy"):
    """Grey reference, method colour, red NPE only."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=13)
    sns.kdeplot(x=reference[:, 0], y=reference[:, 1], ax=ax, color="grey", levels=6,
                linewidths=1.4, alpha=0.9)
    ax.scatter(*reference[:, :2].mean(0), color="dimgrey", marker="v", zorder=120, s=20)
    draws = draws[np.isfinite(draws[:, :2]).all(1)]  # nothing is drawn if no draw is finite
    if len(draws):
        sns.kdeplot(x=draws[:, 0], y=draws[:, 1], ax=ax, color=color, levels=6,
                    alpha=0.9, linewidths=1.4)
        ax.scatter(*draws[:, :2].mean(0), color=marker_color, marker="s", zorder=100, s=20)
    ax.scatter(*baseline[:, :2].mean(0), color="#7b001b", marker="+", zorder=5, s=20)
    # The NPE-only contour is drawn only in the first (mu_obs = 0) panel.
    if baseline_contour:
        sns.kdeplot(x=baseline[:, 0], y=baseline[:, 1], ax=ax, levels=6, alpha=1,
                    color=BASELINE_COLOR, linewidths=1.4)


def plot(draws, references, baselines, method, path, title="", subtitle=""):
    """One panel per observed mean: method draws, reference draws and NPE-only draws (N_DRAWS, DIM) each."""
    fig, axes = plt.subplots(1, len(OBSERVED_MEANS), figsize=(21, 4), squeeze=False)
    for i, (ax, observed_mean, method_draws, reference, baseline) in enumerate(
            zip(axes[0], OBSERVED_MEANS, draws, references, baselines)):
        contour_panel(ax, method_draws, reference, baseline,
                      r"  $\mu_{\text{obs}}$=" + str(observed_mean), baseline_contour=i == 0,
                      color=method.color, marker_color=method.marker_color)
        ax.tick_params(axis="both", labelsize=12)
        # Zoom each panel around the central 99% of method/reference draws.
        # Distant NPE-only markers may fall outside this close-up.
        # Only finite draws count; a method with no finite draws (e.g. at mu_obs = 50) uses the reference.
        finite = [s[np.isfinite(s[:, :2]).all(1), :2] for s in (method_draws, reference)]
        bounds = np.array([np.quantile(s, [0.005, 0.995], axis=0) for s in finite if len(s)])
        low, high = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
        padding = 0.2 * np.maximum(high - low, 0.1)
        ax.set_xlim(low[0] - padding[0], high[0] + padding[0])
        ax.set_ylim(low[1] - padding[1], high[1] + padding[1])
    fig.suptitle(title + r"; reference: posterior under true target prior "
                 rf"$\mathcal{{N}}({MU_T:g}, I)$" + (f"\n{subtitle}" if subtitle else ""), fontsize=13)
    fig.legend(handles=[Patch(color=method.color, label=method.label),
                        Patch(color=BASELINE_COLOR, label=BASELINE_LABEL),
                        Patch(color="grey", label=rf"reference ($\mu_t$={MU_T:g})")],
               loc="lower right", frameon=False, ncol=3, bbox_to_anchor=(1, 0), fontsize=12)
    fig.supxlabel("dimension 1\n", fontsize=13).set_y(0.11)
    ylabel = fig.supylabel("dimension 2", fontsize=13)
    ylabel.set_x(0.05)
    ylabel.set_y(0.62)
    fig.tight_layout(rect=(0.03, 0.16, 1, 0.92 if subtitle else 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
