"""PEPA2 prior adaptation: posterior-guided NEB with adaptive mixture importance sampling.

Same objective as adapt_prior_neb.py (maximise sum_i log p_eta(x_i) over the unlabelled target observations x_i), but
the marginal likelihood is estimated with the proposal

    r_alpha(theta | x) = (1 - alpha) p_eta(theta) + alpha q_phi_s(theta | x)

where q_phi_s is the source posterior (NPE trained on the source images, kept fixed). Per observation, K samples are
drawn stratified: n_q = alpha K from q(.|x) and n_p = K - n_q from p_eta (shared across the batch), and

    log p_hat(x) = log 1/K sum_k p(x | theta_k) p_eta(theta_k) / r_alpha(theta_k | x)        (deterministic-mixture IS)

Samples and r_alpha are held fixed (stop_gradient), so the gradient is the self-normalised IS estimate of
grad log p_eta(x) = E_{p_eta(theta|x)}[grad log p_eta(theta)].
alpha = 0 is conventional NEB (prior sampling), alpha = 1 posterior-guided NEB. With --alpha=adaptive (default), alpha
is re-chosen every --adapt_every steps on a grid: the alpha with the largest effective sample size (ESS) of the
importance weights, or, if every ESS is below --min_ess (degenerate weights), the alpha with the largest log p_hat(x).

Writes the adapted prior (checkpoint + log.json with the alpha / ESS history) and the training set of PEPA2:
12k - n_adapted source images + n_adapted samples of the adapted prior.

    python adapt_prior_pepa2.py --posterior ./checkpoints/posterior/npe_run1 \
        --save_prior ./checkpoints/prior/pepa2 --out ./sim_data/pepa2_train_12k.npz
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
from networks import make_posterior, make_prior, prior_log_prob, prior_sample
from optimizers import SkipNonFiniteAdam
from utils import apply_blur, camera_matrix, restore_posterior, restore_prior

parser = argparse.ArgumentParser()
parser.add_argument("--prior", default="./checkpoints/prior/source_0369", help="source prior (train_prior.py)")
parser.add_argument("--posterior", default="./checkpoints/posterior/npe_run1",
                    help="source posterior q_phi_s: NPE on the source images (train_posterior.py without SC)")
parser.add_argument("--save_prior", required=True)
parser.add_argument("--out", required=True, help="npz with train_images for train_posterior.py --train_data")
parser.add_argument("--source_data", default="./sim_data/source_0369_12k.npz")
parser.add_argument("--target_digit", type=int, default=8, help="unlabelled observations: the first 400 MNIST test images")
parser.add_argument("--n_adapted", type=int, default=2400, help="adapted-prior samples in the 12k training set")
parser.add_argument("--sigma", type=float, default=0.05)
parser.add_argument("--K", type=int, default=512, help="importance samples per observation")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--alpha", default="adaptive", help="'adaptive' or a fixed mixing weight in [0, 1]")
parser.add_argument("--alpha_grid", default="0,0.125,0.25,0.375,0.5,0.625,0.75,0.875,1")
parser.add_argument("--adapt_every", type=int, default=250, help="steps between alpha updates (adaptive)")
parser.add_argument("--adapt_batch", type=int, default=64, help="target observations used to choose alpha")
parser.add_argument("--min_ess", type=float, default=1.5,
                    help="if the best mean ESS is below this (weights degenerate for every alpha), choose alpha by the "
                         "mean log p_hat(x) instead, i.e. the tightest importance-weighted bound")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
if os.path.exists(args.save_prior):
    parser.error(f"{args.save_prior} already exists")

tf.random.set_seed(args.seed)
rng = np.random.default_rng(args.seed)
D, K, s2 = 784, args.K, args.sigma ** 2
grid = [float(a) for a in args.alpha_grid.split(",")]
n_q_of = lambda a: int(round(a * K))  # stratified: n_q samples from q, K - n_q from the prior
os.makedirs(args.save_prior)
log_path = os.path.join(args.save_prior, "log.json")

# ----------------------------------------------------------------------------- data
A = tf.constant(camera_matrix())
_, (images, labels) = tf.keras.datasets.mnist.load_data()
pp = lambda d, s: apply_blur((images[labels == d][s].astype(np.float32) / 127.5 - 1)[..., None], 1).reshape(-1, D)
theta_target = pp(args.target_digit, slice(0, 400))
x_target = (theta_target @ A.numpy() + args.sigma * rng.normal(size=theta_target.shape)).astype(np.float32)
theta_heldout = pp(args.target_digit, slice(400, 500))  # never used for training: evaluation of log p_hat(x)
x_heldout = (theta_heldout @ A.numpy() + args.sigma * rng.normal(size=theta_heldout.shape)).astype(np.float32)

# ----------------------------------------------------------------------------- models
gen = make_prior()  # prior flow p_eta, initialised at the source prior
restore_prior(gen, args.prior)
post = make_posterior()  # source posterior q_phi_s (fixed)
restore_posterior(post, args.posterior, x_target[:1].reshape(1, 28, 28, 1))
post.trainable = False


def log_prior(theta):  # (..., D) -> (...)
    shape = tf.shape(theta)[:-1]
    flat = tf.reshape(theta, (-1, D))
    lp = prior_log_prob(gen, flat)
    return tf.reshape(lp, shape)


def sample_prior(n):
    return prior_sample(gen, n)


def summary(x):  # (B, D) -> (B, C)
    return post.summary_net(tf.reshape(x, (-1, 28, 28, 1)), training=False)


def log_q(theta, cond):  # theta (B, M, D), cond (B, C) -> (B, M)
    c = tf.repeat(cond[:, None], tf.shape(theta)[1], axis=1)
    z, log_det_J = post.inference_net.forward(theta, c, training=False)
    return post.latent_dist.log_prob(z) + log_det_J


def sample_q(cond, m):  # (B, m, D)
    z = post.latent_dist.sample((tf.shape(cond)[0], m))
    return post.inference_net.inverse(z, tf.repeat(cond[:, None], m, axis=1), training=False)


def log_lik(x, theta):  # x (B, D), theta (B, M, D) -> (B, M), exact Gaussian camera likelihood (with normalisation)
    r = x[:, None] - tf.einsum("bmd,de->bme", theta, A)
    return -tf.reduce_sum(r ** 2, axis=-1) / (2 * s2) - 0.5 * D * np.log(2 * np.pi * s2)


def log_r(alpha, lp, lq):  # log[(1 - alpha) p + alpha q], alpha python float
    if alpha == 0.0:
        return lp
    if alpha == 1.0:
        return lq
    return tf.reduce_logsumexp(tf.stack([np.log1p(-alpha) + lp, np.log(alpha) + lq]), axis=0)


def finite(t):
    return tf.where(tf.math.is_finite(t), t, -np.inf * tf.ones_like(t))


def lse(a, axis):
    m = a.max(axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.exp(a - m).sum(axis, keepdims=True))).squeeze(axis)


# ----------------------------------------------------------------------------- training step
optimizer = SkipNonFiniteAdam(args.lr, global_clipnorm=1.0)


@tf.function
def train_step(x, n_q, alpha):
    """n_q, alpha are python numbers (one trace per grid value)."""
    B, n_p = tf.shape(x)[0], K - n_q
    cond = summary(x)
    parts = []
    if n_p > 0:
        parts.append(tf.tile(sample_prior(n_p)[None], [B, 1, 1]))  # prior samples, shared across the batch
    if n_q > 0:
        parts.append(sample_q(cond, n_q))
    theta = tf.stop_gradient(tf.concat(parts, axis=1))  # (B, K, D)
    lq = tf.stop_gradient(log_q(theta, cond))
    ll = log_lik(x, theta)
    with tf.GradientTape() as tape:
        lp = log_prior(theta)
        log_w = finite(ll + lp - tf.stop_gradient(log_r(alpha, lp, lq)))  # (B, K)
        log_ml = tf.reduce_logsumexp(log_w, axis=1) - np.log(K)
        loss = -tf.reduce_mean(log_ml)
    grads = tape.gradient(loss, gen.trainable_variables)
    optimizer.apply_gradients(zip(grads, gen.trainable_variables))
    ess = tf.exp(2 * tf.reduce_logsumexp(log_w, 1) - tf.reduce_logsumexp(2 * log_w, 1))
    return loss, tf.reduce_mean(ess)


# ----------------------------------------------------------------------------- choosing alpha
@tf.function
def pool_terms(x, theta_p, cond):
    """log-lik, log prior, log q of a shared prior pool theta_p (K, D) and a per-x posterior pool, for every x."""
    B = tf.shape(x)[0]
    theta_q = sample_q(cond, K)  # (B, K, D)
    tp = tf.tile(theta_p[None], [B, 1, 1])
    lp_p = tf.tile(log_prior(theta_p)[None], [B, 1])
    lp_q = log_prior(theta_q)
    return (log_lik(x, tp), lp_p, log_q(tp, cond)), (log_lik(x, theta_q), lp_q, log_q(theta_q, cond))


def alpha_table(x, chunk=16):
    """For every alpha in the grid: mean ESS (in samples, out of K) and mean log p_hat(x) of the stratified
    mixture estimator on observations x, all alphas evaluated on the same sample pools."""
    theta_p = sample_prior(K)
    terms = [pool_terms(tf.constant(x[i:i + chunk]), theta_p, summary(x[i:i + chunk])) for i in range(0, len(x), chunk)]
    (ll_p, lp_p, lq_p), (ll_q, lp_q, lq_q) = [[np.concatenate([t[j][k].numpy() for t in terms]) for k in range(3)] for j in range(2)]
    table = {}
    for a in grid:
        n_q = n_q_of(a)
        ll = np.concatenate([ll_p[:, :K - n_q], ll_q[:, :n_q]], 1)
        lp = np.concatenate([lp_p[:, :K - n_q], lp_q[:, :n_q]], 1)
        lq = np.concatenate([lq_p[:, :K - n_q], lq_q[:, :n_q]], 1)
        with np.errstate(divide="ignore"):
            lr = lse(np.stack([np.log1p(-a) + lp if a < 1 else np.full_like(lp, -np.inf),
                               np.log(a) + lq if a > 0 else np.full_like(lq, -np.inf)]), 0)
        log_w = ll + lp - lr
        log_w = np.where(np.isfinite(log_w), log_w, -np.inf)
        ess = np.exp(2 * lse(log_w, 1) - lse(2 * log_w, 1))
        table[a] = {"ess": float(np.nanmean(ess)), "log_ml": float(np.mean(lse(log_w, 1) - np.log(K))),
                    "frac_weight_on_q": float(np.mean(np.exp(lse(log_w[:, K - n_q:], 1) - lse(log_w, 1)))) if n_q else 0.0}
    return table


def choose_alpha(table):
    best = max(table, key=lambda a: table[a]["ess"])
    if table[best]["ess"] < args.min_ess:
        return max(table, key=lambda a: table[a]["log_ml"]), "log_ml (ESS degenerate)"
    return best, "ess"


def print_table(tag, table):
    print(f"  [{tag}] alpha:  " + " ".join(f"{a:>8.3f}" for a in table))
    print(f"  [{tag}] ESS:    " + " ".join(f"{t['ess']:>8.2f}" for t in table.values()))
    print(f"  [{tag}] logp^:  " + " ".join(f"{t['log_ml']:>8.0f}" for t in table.values()))
    print(f"  [{tag}] w on q: " + " ".join(f"{t['frac_weight_on_q']:>8.2f}" for t in table.values()), flush=True)


def check(step, loss):  # does the adapted prior now prefer held-out target images over source ones?
    lp = {d: log_prior(tf.constant(pp(d, slice(400, 500)))).numpy() for d in (0, 3, 6, 9, args.target_digit)}
    src = np.concatenate([lp[d] for d in (0, 3, 6, 9)])
    auc = roc_auc_score(np.r_[np.zeros_like(src), np.ones(100)], np.r_[src, lp[args.target_digit]])
    print(f"step {step}: loss {loss:.0f}, mean log p_eta(theta): source {src.mean():.0f} target {lp[args.target_digit].mean():.0f}, "
          f"AUROC(target > source) {auc:.2f}", flush=True)
    return {"step": step, "loss": loss, "log_prior_source": float(src.mean()),
            "log_prior_target": float(lp[args.target_digit].mean()), "auroc": float(auc)}


# ----------------------------------------------------------------------------- run
history = {"args": vars(args), "checks": [], "alpha": [], "tables": [], "heldout": {}}
history["checks"].append(check(0, float("nan")))
t0 = alpha_table(x_heldout)
print_table("held-out, before", t0)
history["heldout"]["before"] = {str(a): v for a, v in t0.items()}

alpha = None if args.alpha == "adaptive" else float(args.alpha)
losses, esss = [], []
for step in range(1, args.steps + 1):
    if args.alpha == "adaptive" and (step - 1) % args.adapt_every == 0:
        table = alpha_table(x_target[rng.choice(400, args.adapt_batch, replace=False)])
        alpha, why = choose_alpha(table)
        print(f"step {step}: alpha <- {alpha:.3f} (by {why})")
        print_table("train", table)
        history["tables"].append({"step": step, "alpha": alpha, "by": why, "table": {str(a): v for a, v in table.items()}})
    history["alpha"].append(alpha)
    loss, ess = train_step(tf.constant(x_target[rng.choice(400, args.batch_size, replace=False)]), n_q_of(alpha), alpha)
    losses.append(float(loss)); esss.append(float(ess))
    if step % 500 == 0 or step == args.steps:
        c = check(step, float(np.mean(losses[-500:])))
        c.update(alpha=alpha, train_ess=float(np.mean(esss[-500:])))
        print(f"  alpha {alpha:.3f}, mean ESS (train batches) {c['train_ess']:.2f} / {K}", flush=True)
        history["checks"].append(c)
        with open(log_path, "w") as f:
            json.dump(history, f, indent=1)

t1 = alpha_table(x_heldout)
print_table("held-out, after", t1)
history["heldout"]["after"] = {str(a): v for a, v in t1.items()}
with open(log_path, "w") as f:
    json.dump(history, f, indent=1)
tf.train.Checkpoint(model=gen).save(os.path.join(args.save_prior, "ckpt"))

adapted = np.clip(np.asarray(gen.sample({"direct_conditions": np.zeros((1, D), np.float32)}, args.n_adapted)).reshape(-1, D), -1, 1)
source = np.load(args.source_data)["train_images"].reshape(-1, D)[:12000 - args.n_adapted]
train = np.concatenate([source, adapted])
train = train[rng.permutation(len(train))].reshape(-1, 28, 28, 1).astype(np.float32)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
np.savez(args.out, train_images=train)
fig, ax = plt.subplots(3, 12, figsize=(12, 3.3))
for i, a in enumerate(ax.flat):
    a.imshow(adapted[i].reshape(28, 28), cmap="gray_r", vmin=-1, vmax=1); a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(args.save_prior, "samples.png"), dpi=120)
print("saved", args.out, "and", args.save_prior)
