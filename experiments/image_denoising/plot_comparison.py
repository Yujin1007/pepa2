"""Paper figure: posterior means of all methods side by side on the same observations (the evaluation observations of
evaluate.py). Each panel shows 10 test images of one digit: rows theta, x, then one row per method.

    python plot_comparison.py            # -> outputs/figures/side_by_side_digit8_seed10_digit3_seed10.{pdf,png,npz}
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from networks import make_posterior
from utils import eval_data, restore_posterior, _sample

tf.get_logger().addFilter(lambda r: not any(s in r.getMessage() for s in (
    "could not be found in the restored object", "is being deleted with unrestored values")))

METHODS = [  # (row label, checkpoint name in checkpoints/posterior/<name>_run<k>)
    ("NPE", "npe"),
    ("NPE + SC", "npe_sc"),
    ("NEB + NPE", "neb_npe"),
    ("NEB + NPE + SC", "neb_npe_sc"),
    ("PEPA2", "pepa2"),
]

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=int, default=1, help="which training run of every method to show")
parser.add_argument("--save_path", default="./outputs/figures")
parser.add_argument("--panels", default="8:10,3:10",
                    help="digit:seed per panel (left to right); seed picks the images, as in evaluate.py's plots")
parser.add_argument("--captions", default="(a) target digit 8|(b) source digit 3", help="'|'-separated, one per panel")
parser.add_argument("--n_images", type=int, default=10)
parser.add_argument("--n_samples", type=int, default=500)
args = parser.parse_args()
os.makedirs(args.save_path, exist_ok=True)

data = eval_data()  # identical observations to evaluate.py
posteriors = []
for label, name in METHODS:
    post = make_posterior()
    restore_posterior(post, f"./checkpoints/posterior/{name}_run{args.run}", data[8][1])
    posteriors.append((label, post))


def show(ax, img):
    ax.imshow(img.reshape(28, 28), cmap="binary", vmin=-1, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


panels = [tuple(int(v) for v in p.split(":")) for p in args.panels.split(",")]
captions = args.captions.split("|")
row_names = [r"$\theta$", r"$x$"] + [label for label, _ in posteriors]
n_rows, n_cols = len(row_names), args.n_images
gap = 0.35  # width of the spacer column between panels, in image widths
ratios = []
for p in range(len(panels)):
    ratios += [1] * n_cols + ([gap] if p < len(panels) - 1 else [])
fig = plt.figure(figsize=(sum(ratios) * 1.0 + 1.8, n_rows * 1.0 + 0.9))
gs = fig.add_gridspec(n_rows, len(ratios), width_ratios=ratios, wspace=0.04, hspace=0.04)
arrays = {}
for p, ((d, seed), caption) in enumerate(zip(panels, captions)):
    theta, x = data[d]
    idx = np.random.default_rng(seed).choice(len(theta), size=n_cols, replace=False)  # same images as evaluate.py's plots
    means = {label: np.stack([_sample(post, theta[i], x[i], args.n_samples).mean(0) for i in idx]) for label, post in posteriors}
    c0 = p * (n_cols + 1)  # first grid column of this panel
    ax = np.array([[fig.add_subplot(gs[r, c0 + c]) for c in range(n_cols)] for r in range(n_rows)])
    for c, i in enumerate(idx):
        for r, img in enumerate([theta[i], x[i]] + [means[label][c] for label, _ in posteriors]):
            show(ax[r, c], img)
    if p == 0:  # row labels only on the left-most panel
        for r, name in enumerate(row_names):
            ax[r, 0].set_ylabel(name, rotation=0, fontsize=20, ha="right", va="center", labelpad=10)
    left, right = ax[-1, 0].get_position(), ax[-1, -1].get_position()
    fig.text((left.x0 + right.x1) / 2, left.y0 - 0.025, caption, ha="center", va="top", fontsize=22)
    arrays[f"digit{d}_seed{seed}_idx"] = idx
    for label, _ in posteriors:
        arrays[f"digit{d}_seed{seed}_mean_{label}"] = means[label]
f = os.path.join(args.save_path, "side_by_side_" + "_".join(f"digit{d}_seed{s}" for d, s in panels))
fig.savefig(f + ".png", dpi=200, bbox_inches="tight")
fig.savefig(f + ".pdf", bbox_inches="tight")
plt.close(fig)
np.savez(f + ".npz", **arrays)  # posterior means shown in the figure
print("saved", f + ".png/.pdf/.npz")
