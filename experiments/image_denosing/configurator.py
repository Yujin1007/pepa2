import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.util import random_noise

def grayscale_camera(
    theta, noise="poisson", psf_width=2.5, noise_scale=0.05, noise_gain=0.02
):
    """Creates a noisy blurred image, normalized to [-1, 1].

    Parameters:
    ----------
    theta       : input image in [-1, 1]
    noise       : noise type
    psf_width   : width of point-spread function
    noise_scale : scale for noise distribution
    noise_gain  : gain for noise distribution
    """

    theta_255 = ((theta + 1) / 2.0) * 255.0
    theta_255 = np.clip(theta_255, 0, 255)

    image1 = noise_gain * random_noise(noise_scale * theta_255, mode=noise)
    image2 = gaussian_filter(image1, sigma=psf_width)

    #image2_scaled = -1.0 + (image2 * 2) / 255.0

    return image2


def configurator(f):
    out = {"likelihood_inputs": {}, "posterior_inputs": {}}
    
    B, H, W, C = f["prior_draws"].shape
    
    p = f["prior_draws"].reshape((B, H * W)).astype(np.float32)
    
    blurred = np.stack([grayscale_camera(f["sim_data"][b]) for b in range(B)]).astype(np.float32)

    # Set up likelihood inputs:
    out["likelihood_inputs"]["summary_conditions"] = p.reshape((B, H, W, 1))
    out["likelihood_inputs"]["parameters"] = blurred.reshape((B, H * W)) + 1e-3 * np.random.normal(size=(B, H * W))
    
    # Set up posterior inputs:
    out["posterior_inputs"]["parameters"] = p + 1e-3 * np.random.normal(size=p.shape)
    out["posterior_inputs"]["summary_conditions"] = blurred
    
    return out
