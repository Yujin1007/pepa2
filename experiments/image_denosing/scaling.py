import numpy as np

def min_max_scale_to_minus1_1(images):
    # images: shape [batch_size, num_pixels]
    min_vals = np.min(images, axis=1, keepdims=True)  # shape: [batch_size, 1]
    max_vals = np.max(images, axis=1, keepdims=True)  # shape: [batch_size, 1]
    scaled = (images - min_vals) / (max_vals - min_vals + 1e-8)  # Normalize to [0, 1]
    scaled = scaled * 2.0 - 1.0  # Scale to [-1, 1]
    return scaled

def clip_norm(img, lo=-1, hi=1):

    clipped = np.clip(img, lo, hi)
    return clipped

def percentile_clip_norm(img, lo_pct=0.5, hi_pct=99.5):
    """
    img    : np.ndarray, your image array
    lo_pct : lower percentile (e.g. 1)
    hi_pct : upper percentile (e.g. 99)
    """

    # 1) find clip thresholds
    lo, hi = np.percentile(img, [lo_pct, hi_pct])

    # 2) clip
    clipped = np.clip(img, lo, hi)

    # 3) linear map [lo, hi] → [-1, 1]
    return 2.0 * (clipped - lo) / (hi - lo + 1e-8) - 1.0


def clip_255(img):

    image = -1.0 + (img * 2) / 255.0
    return image
