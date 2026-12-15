"""Source prior p_eta(theta): an unconditional flow (networks.make_prior) trained on all MNIST *train* images of the
source digits 0/3/6/9 (23,921 images), scaled to [-1, 1] and blurred once.

    python train_prior.py --save ./checkpoints/prior/source_0369          # 120 epochs, batch 32, lr 1e-3
"""
import argparse
import os
import numpy as np
import tensorflow as tf
import bayesflow as bf
from networks import make_prior
from utils import apply_blur

parser = argparse.ArgumentParser()
parser.add_argument("--save", default="./checkpoints/prior/source_0369")
parser.add_argument("--digits", default="0,3,6,9")
parser.add_argument("--epochs", type=int, default=120)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
args = parser.parse_args()
if os.path.exists(args.save):
    parser.error(f"{args.save} already exists")

digits = [int(d) for d in args.digits.split(",")]
(x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()
prep = lambda imgs: apply_blur((imgs.astype(np.float32) / 127.5 - 1.0)[..., None], n_blurs=1)
train = prep(x_tr[np.isin(y_tr, digits)])
val = prep(x_te[np.isin(y_te, digits)])[np.random.default_rng(42).permutation(np.isin(y_te, digits).sum())[:200]]


def configurator(f):
    theta = f["sim_data"].reshape(len(f["sim_data"]), 784).astype(np.float32)
    theta = theta + 1e-6 * np.random.normal(size=theta.shape).astype(np.float32)  # dequantisation noise
    return {"parameters": theta, "direct_conditions": np.zeros_like(theta)}


trainer = bf.trainers.Trainer(amortizer=make_prior(), checkpoint_path=args.save, configurator=configurator,
                              default_lr=args.lr, memory=False, max_to_keep=1)
trainer.train_offline({"sim_data": train}, epochs=args.epochs, batch_size=args.batch_size, validation_sims={"sim_data": val})
