import os
import numpy as np
import tensorflow as tf
import bayesflow as bf
from tensorflow_probability import distributions as tfd
from scipy.ndimage import gaussian_filter
from skimage.util import random_noise
import matplotlib.pyplot as plt
from experiments.image_denoising_v5.configurator import grayscale_camera, configurator
from scipy.stats import mode


def create_mean_std_plots_random(conf, amortized_posterior, seed=42, filename=None, n_samples=500, n_images=5):
    # Get posterior inputs (assumed shapes:
    #   parameters: (N, 16*16) and summary_conditions: (N, 16,16,1) )
    parameters = conf["posterior_inputs"]["parameters"]  # shape: (N, 16*16)
    summary_conditions = conf["posterior_inputs"]["summary_conditions"]  # shape: (N, 16,16,1)

    N = parameters.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.choice(N, size=n_images, replace=False)

    fig, axarr = plt.subplots(4, n_images, figsize=(n_images * 2, 8))

    # Define row labels
    row_labels = [
        "Ground truth",
        "Blurred",
        "Mean of samples",
        "Standard deviation"
    ]

    for i, idx in enumerate(indices):
        # Prepare input dict for sampling (using a single image)
        inp = {
            "parameters": parameters[idx:idx+1],
            "summary_conditions": summary_conditions[idx:idx+1],
        }
	# Obtain samples from the amortized posterior network
        samples = amortized_posterior.sample(inp, n_samples)
        samples = np.clip(samples, a_min=-1.01, a_max=1.01)

        # Plot ground truth parameters (reshape from (16*16) to (16,16,1))
        axarr[0, i].imshow(inp["parameters"].reshape(28, 28, 1), cmap="binary")
        # Plot summary conditions (reshape to (16,16,1))
        axarr[1, i].imshow(inp["summary_conditions"].reshape(28, 28, 1), cmap="binary")
        # Plot mean of samples (reshape to (16,16,1))
        axarr[2, i].imshow(samples.mean(0).reshape(28, 28, 1), cmap="binary")
        # Plot standard deviation (reshape to (16,16,1))
        axarr[3, i].imshow(samples.std(0).reshape(28, 28, 1), cmap="binary")

        axarr[0, i].set_title(f"Idx {idx}", fontsize=10)

    # Set row labels on the left side of the first column
    for row in range(4):
        axarr[row, 0].set_ylabel(row_labels[row], rotation=0, labelpad=15, fontsize=12)

    # Remove axes and spines for a cleaner look
    for ax in axarr.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.tight_layout()
    if filename is not None:
        out_path = os.path.join("./figures/", f"{filename}.pdf")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved mean/std plot to {out_path}")
    return fig

def show_imgs(imgs, filename, ncols=4):
    nimgs = imgs.shape[0]
    nrows = (nimgs + ncols - 1) // ncols
    plt.figure(figsize=(ncols * 3, nrows * 3))
    for i in range(nimgs):
        plt.subplot(nrows, ncols, i + 1)
        plt.imshow(imgs[i].reshape(28, 28), cmap="viridis")
        plt.axis("off")
    plt.tight_layout()
    if filename is not None:
        out_path = os.path.join("./figures/", f"{filename}.pdf")
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved mean/std plot to {out_path}")
    return plt
