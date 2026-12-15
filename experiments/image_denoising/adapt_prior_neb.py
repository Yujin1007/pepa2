"""Prior adaptation with (pathwise) neural empirical Bayes, NEB (Vandegar et al. 2021, arXiv:2011.05836).

Fine-tunes the source prior flow p_eta on the unlabelled target observations x_i (the first 400 MNIST test images of
--target_digit, observed through the camera) by maximising
    sum_i log p_eta(x_i) ~= sum_i log 1/K sum_k p(x_i | theta_k),   theta_k ~ p_eta   (reparameterised through the flow)
with the exact Gaussian camera likelihood. Then writes the training set of the NEB methods: 12k - n_adapted source
images + n_adapted samples of the adapted prior.

    python adapt_prior_neb.py --save_prior ./checkpoints/prior/neb --out ./sim_data/neb_train_12k.npz
"""
import argparse
import json
import os
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from networks import make_prior, prior_log_prob, prior_sample
from utils import apply_blur, camera_matrix, restore_prior

parser = argparse.ArgumentParser()
parser.add_argument("--prior", default="./checkpoints/prior/source_0369", help="source prior (train_prior.py)")
parser.add_argument("--save_prior", required=True)
parser.add_argument("--out", required=True, help="npz with train_images for train_posterior.py --train_data")
parser.add_argument("--source_data", default="./sim_data/source_0369_12k.npz")
parser.add_argument("--target_digit", type=int, default=8, help="unlabelled observations: the first 400 MNIST test images")
parser.add_argument("--n_adapted", type=int, default=2400, help="adapted-prior samples in the 12k training set")
parser.add_argument("--sigma", type=float, default=0.05)
parser.add_argument("--K", type=int, default=512, help="prior samples per Monte Carlo estimate of log p(x)")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
if os.path.exists(args.save_prior):
    parser.error(f"{args.save_prior} already exists")

rng = np.random.default_rng(args.seed)
A = tf.constant(camera_matrix())
_, (images, labels) = tf.keras.datasets.mnist.load_data()
pp = lambda d, s: apply_blur((images[labels == d][s].astype(np.float32) / 127.5 - 1)[..., None], 1).reshape(-1, 784)
theta_target = pp(args.target_digit, slice(0, 400))
x_target = (theta_target @ A.numpy() + args.sigma * rng.normal(size=theta_target.shape)).astype(np.float32)

gen = make_prior()
restore_prior(gen, args.prior)
history = {"args": vars(args), "checks": []}


def check(step, loss):  # does the adapted prior now prefer held-out target images over source ones?
    lp = {d: prior_log_prob(gen, tf.constant(pp(d, slice(400, 500)))).numpy() for d in (0, 3, 6, 9, args.target_digit)}
    src = np.concatenate([lp[d] for d in (0, 3, 6, 9)])
    auc = roc_auc_score(np.r_[np.zeros_like(src), np.ones(100)], np.r_[src, lp[args.target_digit]])
    print(f"step {step}: -log p(x) {loss:.0f}, mean log p_eta(theta): source {src.mean():.0f} "
          f"target {lp[args.target_digit].mean():.0f}, AUROC(target > source) {auc:.2f}", flush=True)
    history["checks"].append({"step": step, "loss": loss, "log_prior_source": float(src.mean()),
                              "log_prior_target": float(lp[args.target_digit].mean()), "auroc": float(auc)})


optimizer = tf.keras.optimizers.Adam(args.lr, global_clipnorm=1.0)


@tf.function
def train_step(x):
    with tf.GradientTape() as tape:
        theta = prior_sample(gen, args.K)  # (K, 784), pathwise gradient through the flow
        log_lik = -tf.reduce_sum((x[:, None] - (theta @ A)[None]) ** 2, axis=-1) / (2 * args.sigma**2)  # (B, K)
        loss = -tf.reduce_mean(tf.reduce_logsumexp(log_lik, axis=1) - np.log(args.K))
    grads = tape.gradient(loss, gen.trainable_variables)
    optimizer.apply_gradients(zip(grads, gen.trainable_variables))
    return loss


check(0, float("nan"))
losses = []
for step in range(1, args.steps + 1):
    losses.append(float(train_step(tf.constant(x_target[rng.choice(400, args.batch_size, replace=False)]))))
    if step % 500 == 0 or step == args.steps:
        check(step, float(np.mean(losses[-500:])))
os.makedirs(args.save_prior, exist_ok=True)
tf.train.Checkpoint(model=gen).save(os.path.join(args.save_prior, "ckpt"))
with open(os.path.join(args.save_prior, "log.json"), "w") as f:
    json.dump(history, f, indent=1)

adapted = np.clip(np.asarray(gen.sample({"direct_conditions": np.zeros((1, 784), np.float32)}, args.n_adapted)).reshape(-1, 784), -1, 1)
source = np.load(args.source_data)["train_images"].reshape(-1, 784)[:12000 - args.n_adapted]
train = np.concatenate([source, adapted])[rng.permutation(12000)].reshape(-1, 28, 28, 1).astype(np.float32)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
np.savez(args.out, train_images=train)
fig, ax = plt.subplots(3, 12, figsize=(12, 3.3))
for i, a in enumerate(ax.flat):
    a.imshow(adapted[i].reshape(28, 28), cmap="gray_r", vmin=-1, vmax=1); a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(args.save_prior, "samples.png"), dpi=120)
print("saved", args.out, "and", args.save_prior)
