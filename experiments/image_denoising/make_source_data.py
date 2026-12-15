"""Source training set: 12,000 real MNIST *train* images of digits 0/3/6/9, scaled to [-1, 1] and blurred once.

The 12k images are a random subset (np.random.default_rng(42) permutation of all 23,921 train 0/3/6/9 images).

    python make_source_data.py            # -> sim_data/source_0369_12k.npz (train_images, labels)
"""
import argparse
import os
import numpy as np
import tensorflow as tf
from utils import apply_blur

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="./sim_data/source_0369_12k.npz")
parser.add_argument("--digits", default="0,3,6,9")
parser.add_argument("--n", type=int, default=12000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

(images, labels), _ = tf.keras.datasets.mnist.load_data()
idx = np.where(np.isin(labels, [int(d) for d in args.digits.split(",")]))[0]
idx = idx[np.random.default_rng(args.seed).permutation(len(idx))[:args.n]]
theta = apply_blur((images[idx].astype(np.float32) / 127.5 - 1.0)[..., None], n_blurs=1)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
np.savez(args.out, train_images=theta, labels=labels[idx])
print(f"saved {args.out}: {theta.shape}, digit counts {dict(zip(*np.unique(labels[idx], return_counts=True)))}")
