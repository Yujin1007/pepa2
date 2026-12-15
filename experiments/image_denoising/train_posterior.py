"""Posterior q(theta | x) for the camera x = blur(theta) + sigma * noise: NPE, optionally + self-consistency (SC).

NPE: theta from --train_data, x simulated fresh in every batch with the exact camera.
SC (--sc_prior given): adds lambda(step) * SC loss on the unlabelled target observations (the first 400 MNIST test
images of --sc_digit through the camera), using the prior flow --sc_prior as p(theta) and the exact likelihood.
lambda ramps linearly from 0 at step --sc_start to --sc_lambda at step --sc_full.

    # NPE on the source images
    python train_posterior.py --train_data ./sim_data/source_0369_12k.npz --save ./checkpoints/posterior/npe_run1 --seed 1
    # PEPA2 posterior stage: NPE on the PEPA2 data + SC with the PEPA2 prior
    python train_posterior.py --train_data ./sim_data/pepa2_train_12k.npz --sc_prior ./checkpoints/prior/pepa2 \
        --sc_lambda 1e-3 --save ./checkpoints/posterior/pepa2_run1 --seed 1
"""
import argparse
import os
import numpy as np
import tensorflow as tf
import bayesflow as bf
from amortizers import AmortizedPosteriorSC
from networks import make_posterior, make_prior, prior_log_prob
from optimizers import SkipNonFiniteAdam
from schedules import BatchCyclingSchedule, RampSchedule
from utils import apply_blur, camera_matrix, restore_prior

parser = argparse.ArgumentParser()
parser.add_argument("--train_data", required=True, help="npz with train_images = theta (N, 28, 28, 1)")
parser.add_argument("--save", required=True, help="checkpoint folder (must not exist)")
parser.add_argument("--sigma", type=float, default=0.05, help="observation noise")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-4, help="initial learning rate (cosine decay to 5 %%)")
parser.add_argument("--seed", type=int, default=None, help="numpy / tensorflow seed")
parser.add_argument("--sc_prior", default=None, help="prior flow checkpoint for the SC loss; plain NPE if not given")
parser.add_argument("--sc_lambda", type=float, default=None, help="max SC weight (required with --sc_prior)")
parser.add_argument("--sc_digit", type=int, default=8, help="digit of the unlabelled SC observations")
parser.add_argument("--sc_start", type=int, default=8000, help="step where the SC weight starts ramping up")
parser.add_argument("--sc_full", type=int, default=15000, help="step where the SC weight reaches --sc_lambda")
args = parser.parse_args()
if os.path.exists(args.save):
    parser.error(f"{args.save} already exists")
if (args.sc_prior is None) != (args.sc_lambda is None):
    parser.error("give both --sc_prior and --sc_lambda for SC, or neither for plain NPE")
if args.seed is not None:
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

A = camera_matrix()


def camera(theta):
    """blur + noise: the only place where x is simulated (training and SC observations)"""
    return (theta.reshape(-1, 784) @ A + args.sigma * np.random.normal(size=(len(theta), 784))).astype(np.float32)


def configurator(f):
    theta = f["prior_draws"].reshape(-1, 784).astype(np.float32)
    return {"parameters": theta + 1e-5 * np.random.normal(size=theta.shape).astype(np.float32),  # dequantisation noise
            "summary_conditions": camera(theta).reshape(-1, 28, 28, 1)}


if args.sc_prior is None:
    amortizer = make_posterior()
else:
    prior = make_prior()
    restore_prior(prior, args.sc_prior)
    A_tf = tf.constant(A)

    def log_likelihood(x, theta):  # exact Gaussian camera likelihood (up to a constant)
        return -tf.reduce_sum((tf.reshape(x, (-1, 784)) - theta @ A_tf) ** 2, axis=-1) / (2 * args.sigma**2)

    _, (images, labels) = tf.keras.datasets.mnist.load_data()
    theta_sc = apply_blur((images[labels == args.sc_digit][:400].astype(np.float32) / 127.5 - 1)[..., None], 1)
    amortizer = make_posterior(
        AmortizedPosteriorSC,
        log_prior=lambda theta: prior_log_prob(prior, theta),
        log_likelihood=log_likelihood,
        real_data=BatchCyclingSchedule(camera(theta_sc).reshape(-1, 28, 28, 1), batch_size=16, steps_per_batch=64,
                                       init_steps=args.sc_start),
        lambda_schedule=RampSchedule(init_step=args.sc_start, max_steps=args.sc_full, max_val=args.sc_lambda))

train_images = np.load(args.train_data)["train_images"]
steps = args.epochs * int(np.ceil(len(train_images) / args.batch_size))
optimizer = SkipNonFiniteAdam(tf.keras.optimizers.schedules.CosineDecay(args.lr, steps, alpha=0.05), global_clipnorm=1.0)
trainer = bf.trainers.Trainer(amortizer=amortizer, checkpoint_path=args.save, configurator=configurator,
                              memory=False, max_to_keep=3)
trainer.train_offline({"prior_draws": train_images, "sim_data": train_images}, epochs=args.epochs,
                      batch_size=args.batch_size, optimizer=optimizer)
