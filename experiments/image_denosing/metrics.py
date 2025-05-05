import os
import numpy as np
import tensorflow as tf
import bayesflow as bf
import math
from tensorflow_probability import distributions as tfd
from scipy.ndimage import gaussian_filter
from skimage.util import random_noise
import matplotlib.pyplot as plt
from experiments.image_denoising_v5.configurator import grayscale_camera, configurator
from skimage.metrics import structural_similarity as ssim

def compute_mean_mse_random(amortized_posterior, conf, seed=42, n_samples=500, n_images=5):
    # Get posterior inputs (assumed shapes:
    #   parameters: (N, 16*16) and summary_conditions: (N, 16,16,1) )
    parameters = conf["posterior_inputs"]["parameters"]  # shape: (N, 16*16)
    summary_conditions = conf["posterior_inputs"]["summary_conditions"]  # shape: (N, 16,16,1)

    N = parameters.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.choice(N, size=n_images, replace=False)

    mse_list = []

    for idx in indices:
        # Prepare input dictionary for sampling (using a single image)
        inp = {
            "parameters": parameters[idx:idx+1],
            "summary_conditions": summary_conditions[idx:idx+1],
        }
        # Obtain samples from the amortized posterior network
        samples = amortized_posterior.sample(inp, n_samples)
        samples = np.clip(samples, a_min=-1, a_max=1)

        # Compute mean of the samples
        samples_mean = samples.mean(0)

        # Reshape ground truth and predicted mean to (28, 28, 1)
        gt = inp["parameters"].reshape(28, 28, 1)
        pred = samples_mean.reshape(28, 28, 1)
        
        # Normalize the ground truth to [-1, 1] if needed (assuming original range [0,255])
        if gt.max() > 1.2 or gt.min() < -1.2:
            gt = -1.0 + (gt * 2.0) / 255.0

        # Compute MSE for this image
        mse = np.mean((gt - pred) ** 2)
        mse_list.append(mse)

    # Compute the average MSE across all sampled images
    mean_mse = np.mean(mse_list)
    return mean_mse



def compute_mean_ssim_random(amortized_posterior, conf, seed=42, n_samples=500, n_images=5):
    # Get posterior inputs (assumed shapes:
    #   parameters: (N, 16*16) and summary_conditions: (N, 16,16,1) )
    parameters = conf["posterior_inputs"]["parameters"]  # shape: (N, 16*16)
    summary_conditions = conf["posterior_inputs"]["summary_conditions"]  # shape: (N, 16,16,1)

    N = parameters.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.choice(N, size=n_images, replace=False)

    ssim_list = []

    for idx in indices:
        # Prepare input dictionary for sampling (using a single image)
        inp = {
            "parameters": parameters[idx:idx+1],
            "summary_conditions": summary_conditions[idx:idx+1],
        }
        # Obtain samples from the amortized posterior network
        samples = amortized_posterior.sample(inp, n_samples)
        samples = np.clip(samples, a_min=-1, a_max=1)

        # Compute the mean of the samples
        samples_mean = samples.mean(0)

        # Reshape ground truth and predicted mean to (28, 28, 1)
        gt = inp["parameters"].reshape(28, 28, 1)
        pred = samples_mean.reshape(28, 28, 1)
        
        # Ensure the ground truth is normalized to [-1,1]
        if gt.max() > 1.2 or gt.min() < -1.2:
            gt = -1.0 + (gt * 2.0) / 255.0

        # Convert images from [-1, 1] to [0, 1] for SSIM calculation.
        gt_norm = (gt + 1) / 2
        pred_norm = (pred + 1) / 2

        # Compute SSIM (squeeze to remove channel dimension)
        ssim_score = ssim(gt_norm.squeeze(), pred_norm.squeeze(), data_range=1.0)
        ssim_list.append(ssim_score)

    # Compute the average SSIM over all sampled images
    mean_ssim = np.mean(ssim_list)
    return mean_ssim
