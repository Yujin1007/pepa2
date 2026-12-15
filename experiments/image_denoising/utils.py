"""Shared helpers.

* blur / camera: grayscale_camera, apply_blur, camera_matrix (x = A theta + sigma * noise)
* data:          load_test_theta, eval_data (the fixed evaluation observations)
* checkpoints:   restore_posterior, restore_prior
* evaluation:    plots, metrics (RMSE, SSIM, PSNR, LPIPS, MNIST-classifier accuracy), run_evaluation

`python utils.py` trains the MNIST classifier used for evaluation (it is also trained automatically when missing).
"""
import os
import json
import warnings
import numpy as np
from scipy.ndimage import gaussian_filter


# =========================================================================== blur
def grayscale_camera(theta, psf_width=1.0):
    return gaussian_filter(theta, sigma=(psf_width, psf_width, 0))


def apply_blur(images, n_blurs, psf_width=1.0):
    result = images.copy()

    for _ in range(n_blurs):
        result = np.stack([
            grayscale_camera(img, psf_width=psf_width)
            for img in result
        ])

    return result.astype(np.float32)


def camera_matrix():
    """A (784, 784) with blur(theta).ravel() = theta.ravel() @ A: the linear part of the camera."""
    return np.stack([grayscale_camera(e.reshape(28, 28, 1)).reshape(784) for e in np.eye(784)]).astype(np.float32)


HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CLASSIFIER_PATH = os.path.join(HERE, "checkpoints", "mnist_classifier.keras")


# =========================================================================== CLI / data / checkpoints
def add_eval_args(parser):
    parser.add_argument("--digits", type=str, default="0,3,6,9,8",
                        help="comma-separated test digits (metrics are reported per digit). Keep the default order: "
                             "the observation noise is drawn digit by digit, so it fixes the observations.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="checkpoint folder of train_posterior.py (latest checkpoint is used)")
    parser.add_argument("--save_path", type=str, required=True, help="folder for the figures and evaluation.json")
    parser.add_argument("--skip_first", type=int, default=400,
                        help="drop the first N test images of every digit (the SC loss uses the first 400)")
    parser.add_argument("--n_samples", type=int, default=500, help="posterior samples per test image")
    parser.add_argument("--n_metric_samples", type=int, default=50,
                        help="samples per image used for the per-sample SSIM/PSNR/LPIPS")
    parser.add_argument("--classifier_path", type=str, default=DEFAULT_CLASSIFIER_PATH,
                        help="MNIST classifier for evaluation (trained automatically if missing)")
    parser.add_argument("--no_lpips", action="store_true", help="skip LPIPS")
    parser.add_argument("--no_plots", action="store_true", help="only compute metrics")
    parser.add_argument("--sigma", type=float, default=0.05, help="observation noise (as in training)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the observation noise")
    return parser


def parse_digits(s):
    digits = [int(d) for d in str(s).replace(" ", "").split(",") if d != ""]
    if not digits or any(d < 0 or d > 9 for d in digits):
        raise ValueError(f"invalid digit list: {s!r}")
    return digits


def load_test_theta(digit, n_blurs, skip_first=400):
    """MNIST test images of one digit in [-1, 1], blurred n_blurs times: (N, 28, 28, 1)."""
    import tensorflow as tf
    _, (images, labels) = tf.keras.datasets.mnist.load_data()
    images = (images[labels == digit].astype(np.float32) / 127.5 - 1.0)[..., None]
    return apply_blur(images, n_blurs=n_blurs)[skip_first:]


def eval_data(digits=(0, 3, 6, 9, 8), sigma=0.05, seed=0, skip_first=400):
    """The fixed evaluation set: {digit: (theta (N, 784), x (N, 28, 28, 1))} with x = A theta + sigma * noise.
    MNIST test images skip_first+ of each digit (the first 400 test 8s are the unlabelled SC / NEB observations).
    The noise is drawn with np.random.seed(seed) digit by digit, so the same (digits, seed) give the same x."""
    A = camera_matrix()
    np.random.seed(seed)
    data = {}
    for d in digits:
        theta = load_test_theta(d, 1, skip_first).reshape(-1, 784).astype(np.float32)
        x = theta @ A + sigma * np.random.normal(size=theta.shape)
        data[d] = (theta, x.reshape(-1, 28, 28, 1).astype(np.float32))
    return data


def restore_prior(prior, checkpoint_path):
    """Restores the prior flow (networks.make_prior) from a checkpoint of train_prior.py or adapt_prior_*.py."""
    import tensorflow as tf
    from networks import prior_log_prob
    path = tf.train.latest_checkpoint(checkpoint_path) if os.path.isdir(checkpoint_path) else checkpoint_path
    if path is None:
        raise FileNotFoundError(f"no checkpoint in {checkpoint_path}")
    status = tf.train.Checkpoint(model=prior).restore(path)
    prior_log_prob(prior, tf.zeros((1, 784)))  # creates all variables (deferred restore assigns them)
    status.assert_existing_objects_matched()  # every variable of the flow was found in the checkpoint
    status.expect_partial()  # the optimizer state of a training checkpoint is not needed
    print(f"Restored prior from {path}")
    return path


def restore_posterior(amortized_posterior, checkpoint_path, x_example):
    """Restores the posterior network from a checkpoint of train_posterior.py (BayesFlow Trainer, model/...).
    Extra objects in the checkpoint (optimizer, SC step counter, ...) are ignored, but every
    variable of the posterior must be found in the checkpoint (otherwise an error is raised).
    """
    import tensorflow as tf
    path = tf.train.latest_checkpoint(checkpoint_path) if os.path.isdir(checkpoint_path) else checkpoint_path
    if path is None:
        raise FileNotFoundError(f"no checkpoint in {checkpoint_path}")
    ckpt = tf.train.Checkpoint(model=amortized_posterior)
    # deferred restore (as in bf.trainers.Trainer): values are assigned when the variables are created
    ckpt.restore(path).expect_partial()
    amortized_posterior.sample({"summary_conditions": x_example[:1]}, 1)  # creates all posterior variables
    _verify_restore(ckpt, path)
    print(f"Restored posterior from {path}")
    return path


def _verify_restore(ckpt, path, show=15):
    """Saves the restored network and checks every variable against the source checkpoint
    (same key, same shape, same value). Raises with the offending keys otherwise."""
    import tempfile
    import tensorflow as tf
    src = tf.train.load_checkpoint(path)
    src_shapes = src.get_variable_to_shape_map()
    # ignore_cleanup_errors: on NFS (e.g. TMPDIR=/share/...) the just-closed reader can leave .nfs* files behind
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        own = tf.train.load_checkpoint(ckpt.write(os.path.join(tmp, "own")))
        own_shapes = own.get_variable_to_shape_map()
        # model/step: the SC step counter of AmortizedPosteriorSC, not a network weight
        own_keys = [k for k in own_shapes if k.startswith("model/") and "OPTIMIZER_SLOT" not in k
                    and not k.startswith("model/step/")]
        missing, wrong_shape, wrong_value = [], [], []
        for k in sorted(own_keys):
            if k not in src_shapes:
                missing.append(k)
            elif list(src_shapes[k]) != list(own_shapes[k]):
                wrong_shape.append(f"{k}: checkpoint {src_shapes[k]} vs network {own_shapes[k]}")
            elif not np.array_equal(src.get_tensor(k), own.get_tensor(k)):
                wrong_value.append(k)
        del own  # close the reader before the folder is removed
    if missing or wrong_shape or wrong_value:
        msg = [f"Posterior was NOT restored correctly from {path} ({len(own_keys)} variables checked)"]
        for title, items in (("not in checkpoint", missing), ("shape mismatch", wrong_shape),
                             ("value differs (not restored)", wrong_value)):
            if items:
                msg.append(f"  {len(items)} {title}:")
                msg += [f"    {s}" for s in items[:show]] + ([f"    ... {len(items) - show} more"] if len(items) > show else [])
        raise RuntimeError("\n".join(msg))
    print(f"  verified {len(own_keys)} posterior variables against the checkpoint")


def _sample(amortized_posterior, theta_i, x_i, n_samples):
    inp = {"parameters": theta_i.reshape(1, -1), "summary_conditions": x_i[None]}
    samples = np.asarray(amortized_posterior.sample(inp, n_samples)).reshape(n_samples, 784)
    return np.clip(samples, -1.01, 1.01)


# =========================================================================== plots
def plot_mean_std(amortized_posterior, theta, x, label, seed=42, n_samples=500, n_images=10):
    """Rows: theta, observation x, posterior mean, posterior std for n_images random test images."""
    import matplotlib.pyplot as plt
    idx_all = np.random.default_rng(seed).choice(len(theta), size=min(n_images, len(theta)), replace=False)
    n = len(idx_all)
    left_margin = 0.10
    fig, axarr = plt.subplots(4, n, figsize=(n * 2, 8), squeeze=False)
    fig.subplots_adjust(left=left_margin, wspace=0.05, hspace=0.05)
    row_labels = [r"Parameter ($\theta$)", r"Observation ($x$)", f"Mean\n({label})", f"Std Dev\n({label})"]

    for col, idx in enumerate(idx_all):
        samples = _sample(amortized_posterior, theta[idx], x[idx], n_samples)
        axarr[0, col].imshow(theta[idx].reshape(28, 28), cmap="binary", vmin=-1, vmax=1)
        axarr[1, col].imshow(x[idx].reshape(28, 28), cmap="binary", vmin=-1, vmax=1)
        axarr[2, col].imshow(samples.mean(0).reshape(28, 28), cmap="binary", vmin=-1, vmax=1)
        axarr[3, col].imshow(samples.std(0).reshape(28, 28), cmap="binary", vmin=0, vmax=samples.std())

    for ax in axarr.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for row in range(4):
        pos = axarr[row, 0].get_position()
        fig.text(left_margin / 2.0, pos.y0 + 0.5 * pos.height, row_labels[row], ha="center", va="center", fontsize=18)
    return fig


def plot_posterior_samples(amortized_posterior, theta, x, label, seed=42, n_images=7, n_samples=10):
    """One row per test image: theta | n_samples posterior samples."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    idx_all = np.random.default_rng(seed).choice(len(theta), size=min(n_images, len(theta)), replace=False)
    n_rows, n_cols = len(idx_all), 1 + n_samples
    fig, axarr = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.5, n_rows * 1.5), squeeze=False,
                              gridspec_kw={"wspace": 0.02, "hspace": 0.02})
    fig.subplots_adjust(left=0.15, top=0.85)

    for row, idx in enumerate(idx_all):
        axarr[row, 0].imshow(theta[idx].reshape(28, 28), cmap="binary", vmin=-1, vmax=1)
        samples = _sample(amortized_posterior, theta[idx], x[idx], n_samples).reshape(n_samples, 28, 28)
        for col in range(1, n_cols):
            axarr[row, col].imshow(samples[col - 1], cmap="binary", vmin=-1, vmax=1)
    for ax in axarr.flat:
        ax.axis("off")

    pos0 = axarr[0, 0].get_position()
    fig.text(pos0.x0 + pos0.width / 2, 0.87, r"Parameter ($\theta$)", ha="center", va="bottom", fontsize=16)
    pos1, pos_last = axarr[0, 1].get_position(), axarr[0, -1].get_position()
    fig.text((pos1.x0 + pos_last.x0 + pos_last.width) / 2, 0.87, f"Posterior samples ({label})",
             ha="center", va="bottom", fontsize=16)
    y_top = axarr[0, 0].get_position().y1
    y_bottom = axarr[-1, 0].get_position().y0
    fig.add_artist(Line2D([pos1.x0, pos1.x0], [y_bottom, y_top], transform=fig.transFigure,
                          linestyle="--", color="black", linewidth=1))
    return fig


# =========================================================================== MNIST classifier
def _tf_blur(x, sigma=1.0, truncate=4.0):
    """TF version of scipy gaussian_filter(sigma=(s, s, 0)) with mode='reflect' (= grayscale_camera)."""
    import tensorflow as tf
    r = int(truncate * sigma + 0.5)
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    g = (g / g.sum()).astype(np.float32)
    x = tf.pad(x, [[0, 0], [r, r], [r, r], [0, 0]], mode="SYMMETRIC")
    x = tf.nn.conv2d(x, g.reshape(-1, 1, 1, 1), 1, "VALID")
    return tf.nn.conv2d(x, g.reshape(1, -1, 1, 1), 1, "VALID")


def _build_classifier():
    import tensorflow as tf
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Input((28, 28, 1)),
        L.Conv2D(32, 3, activation="relu", padding="same"), L.Conv2D(32, 3, activation="relu", padding="same"),
        L.MaxPooling2D(),
        L.Conv2D(64, 3, activation="relu", padding="same"), L.Conv2D(64, 3, activation="relu", padding="same"),
        L.MaxPooling2D(),
        L.Flatten(), L.Dropout(0.3), L.Dense(128, activation="relu"), L.Dropout(0.3), L.Dense(10),
    ])


def train_classifier(path=DEFAULT_CLASSIFIER_PATH, epochs=4, max_blurs=2, seed=0):
    """10-class MNIST CNN on [-1, 1] images; each training image gets 0..max_blurs blurs at random,
    so that it also works on the blurred thetas / observations of these experiments."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()
    x_tr = (x_tr.astype(np.float32) / 127.5 - 1.0)[..., None]
    x_te = (x_te.astype(np.float32) / 127.5 - 1.0)[..., None]

    def augment(x, y):  # blur on the fly (memory-light)
        n_blur = tf.random.uniform((tf.shape(x)[0], 1, 1, 1), 0, max_blurs + 1, dtype=tf.int32)
        out, xb = x, x
        for k in range(1, max_blurs + 1):
            xb = _tf_blur(xb)
            out = tf.where(n_blur == k, xb, out)
        return out, y

    ds = (tf.data.Dataset.from_tensor_slices((x_tr, y_tr))
          .shuffle(60000, seed=seed).batch(256).map(augment).prefetch(2))
    model = _build_classifier()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    model.fit(ds, epochs=epochs, validation_data=(x_te, y_te), verbose=2)

    report = {}
    for k in range(0, max_blurs + 2):
        x_k = x_te if k == 0 else apply_blur(x_te, n_blurs=k)
        report[f"test_acc_blur{k}"] = float(model.evaluate(x_k, y_te, verbose=0)[1])
    print("Classifier test accuracy:", report)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path.replace(".keras", ".tmp.keras")
    model.save(tmp)
    os.replace(tmp, path)  # atomic, in case several jobs train at the same time
    with open(path.replace(".keras", "_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return model


def load_classifier(path=DEFAULT_CLASSIFIER_PATH, train_if_missing=True):
    import tensorflow as tf
    if os.path.exists(path):
        return tf.keras.models.load_model(path)
    if not train_if_missing:
        raise FileNotFoundError(f"No MNIST classifier at {path}; run `python utils.py` first.")
    print(f"No MNIST classifier at {path}, training one ...")
    return train_classifier(path)


def _predict_probs(classifier, images):
    import tensorflow as tf
    probs = [tf.nn.softmax(classifier(b.reshape(-1, 28, 28, 1), training=False)).numpy()
             for b in np.array_split(images, max(1, int(np.ceil(len(images) / 1024))))]
    return np.concatenate(probs)


# =========================================================================== LPIPS
def load_lpips(net="alex"):
    """LPIPS model, or None if torch/lpips are not installed."""
    try:
        import torch  # noqa: F401
        import lpips
    except ImportError:
        warnings.warn("lpips/torch not installed -> LPIPS skipped (pip install lpips)")
        return None
    return lpips.LPIPS(net=net, verbose=False).eval()


def _lpips_distance(model, a, b, size=64):
    """a, b in [-1, 1], (n, 784). The digits are replicated to 3 channels and upsampled, since the
    ImageNet backbone of LPIPS is too deep for 28x28 inputs. Returns (n,) distances."""
    import torch
    import torch.nn.functional as F

    def to_t(x):
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 1, 28, 28))
        return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)

    with torch.no_grad():
        return model(to_t(a), to_t(b)).flatten().cpu().numpy()


# =========================================================================== metrics
def _ssim(a, b):
    from skimage.metrics import structural_similarity
    return structural_similarity(a.reshape(28, 28), b.reshape(28, 28), data_range=2.0)


def _psnr(a, b):
    from skimage.metrics import peak_signal_noise_ratio
    return peak_signal_noise_ratio(b.reshape(28, 28), a.reshape(28, 28), data_range=2.0)


def evaluate_posterior(amortized_posterior, theta, x, true_label, n_samples=500, n_metric_samples=50,
                       classifier=None, lpips_model=None):
    """Metrics averaged over the test images of one digit.

    theta: (N, 784) true parameters, x: (N, 28, 28, 1) observations.
    "_mean" = computed on the posterior mean, "_samples" = averaged over individual posterior samples,
    "_observation" = the observation x itself compared to theta (reference).
    """
    N, k = len(theta), min(n_metric_samples, n_samples)
    theta_raw = np.asarray(theta, dtype=np.float32).reshape(N, 784)
    theta_c = np.clip(theta_raw, -1.0, 1.0)
    obs = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0).reshape(N, 784)

    mse = np.zeros(N)
    means = np.zeros((N, 784), dtype=np.float32)
    ssim_m, psnr_m, ssim_s, psnr_s, lpips_s = (np.zeros(N) for _ in range(5))
    acc_s, p_true_s, vote = np.zeros(N), np.zeros(N), np.zeros(N, dtype=bool)
    label_counts = np.zeros(10, dtype=np.int64)

    for i in range(N):
        samples = _sample(amortized_posterior, theta_raw[i], np.asarray(x[i]), n_samples)
        mse[i] = np.mean((samples.mean(0) - theta_raw[i]) ** 2)  # RMSE as before (clip at +-1.01)

        samples = np.clip(samples, -1.0, 1.0)
        means[i] = samples.mean(0)
        sub = samples[:k]
        ssim_m[i], psnr_m[i] = _ssim(means[i], theta_c[i]), _psnr(means[i], theta_c[i])
        ssim_s[i] = np.mean([_ssim(s, theta_c[i]) for s in sub])
        psnr_s[i] = np.mean([_psnr(s, theta_c[i]) for s in sub])
        if lpips_model is not None:
            lpips_s[i] = _lpips_distance(lpips_model, sub, np.repeat(theta_c[i:i + 1], k, 0)).mean()
        if classifier is not None:
            probs = _predict_probs(classifier, samples)
            pred = probs.argmax(1)
            counts = np.bincount(pred, minlength=10)
            acc_s[i], p_true_s[i], vote[i] = np.mean(pred == true_label), probs[:, true_label].mean(), counts.argmax() == true_label
            label_counts += counts
        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{N} images")

    r = {
        "n_test_images": int(N),
        "rmse": float(np.sqrt(mse.mean())),
        "rmse_per_image_mean": float(np.sqrt(mse).mean()),
        "ssim_mean": float(ssim_m.mean()),
        "ssim_samples": float(ssim_s.mean()),
        "ssim_observation": float(np.mean([_ssim(o, t) for o, t in zip(obs, theta_c)])),
        "psnr_mean": float(psnr_m.mean()),
        "psnr_samples": float(psnr_s.mean()),
        "psnr_observation": float(np.mean([_psnr(o, t) for o, t in zip(obs, theta_c)])),
    }
    if lpips_model is not None:
        r["lpips_mean"] = float(_lpips_distance(lpips_model, means, theta_c).mean())
        r["lpips_samples"] = float(lpips_s.mean())
        r["lpips_observation"] = float(_lpips_distance(lpips_model, obs, theta_c).mean())
    if classifier is not None:
        r["clf_acc_mean"] = float(np.mean(_predict_probs(classifier, means).argmax(1) == true_label))
        r["clf_acc_samples"] = float(acc_s.mean())           # fraction of samples showing the right digit
        r["clf_acc_majority_vote"] = float(vote.mean())       # per image: most frequent sample label
        r["clf_p_true_samples"] = float(p_true_s.mean())     # mean softmax prob. of the right digit
        r["clf_acc_theta"] = float(np.mean(_predict_probs(classifier, theta_c).argmax(1) == true_label))  # upper bound
        r["clf_acc_observation"] = float(np.mean(_predict_probs(classifier, obs).argmax(1) == true_label))
        r["clf_sample_label_distribution"] = (label_counts / label_counts.sum()).round(4).tolist()
    return r


def print_summary(r, tag):
    print(f"[{tag}] digit {r['digit']}: {r['n_test_images']} test images")
    print(f"  RMSE (post. mean)    : {r['rmse']:.4f}")
    print(f"  SSIM  mean / samples : {r['ssim_mean']:.4f} / {r['ssim_samples']:.4f}   (obs {r['ssim_observation']:.4f})")
    print(f"  PSNR  mean / samples : {r['psnr_mean']:.2f} / {r['psnr_samples']:.2f} dB   (obs {r['psnr_observation']:.2f})")
    if "lpips_mean" in r:
        print(f"  LPIPS mean / samples : {r['lpips_mean']:.4f} / {r['lpips_samples']:.4f}   (obs {r['lpips_observation']:.4f})")
    if "clf_acc_mean" in r:
        print(f"  Classifier acc       : mean {r['clf_acc_mean']:.3f} | samples {r['clf_acc_samples']:.3f} | "
              f"vote {r['clf_acc_majority_vote']:.3f}   (theta {r['clf_acc_theta']:.3f}, obs {r['clf_acc_observation']:.3f})")
        print("  Sample labels        : " + " ".join(f"{d}:{p:.2f}" for d, p in enumerate(r["clf_sample_label_distribution"])))


# =========================================================================== driver
def run_evaluation(args, amortized_posterior, label, prefix, extra_info=None):
    """For every digit in args.digits: plots + metrics on eval_data(). Writes {save_path}/evaluation.json."""
    import matplotlib.pyplot as plt
    digits = parse_digits(args.digits)
    os.makedirs(args.save_path, exist_ok=True)
    data = eval_data(digits, args.sigma, args.seed, args.skip_first)
    ckpt = restore_posterior(amortized_posterior, args.checkpoint, data[digits[0]][1])

    classifier = load_classifier(args.classifier_path)
    lpips_model = None if args.no_lpips else load_lpips()

    per_digit = {}
    for d in digits:
        theta_param, x = data[d]
        print(f"Digit {d}: {len(x)} test images")
        if not args.no_plots:
            for seed in (42, 10):
                fig = plot_mean_std(amortized_posterior, theta_param, x, label, seed=seed, n_samples=args.n_samples)
                fig.savefig(f"{args.save_path}/{prefix}_mean_std_seed{seed}_digit{d}.png", dpi=300, bbox_inches="tight")
                plt.close(fig)
            fig = plot_posterior_samples(amortized_posterior, theta_param, x, label, seed=42)
            fig.savefig(f"{args.save_path}/{prefix}_posterior_samples_seed42_digit{d}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

        r = evaluate_posterior(amortized_posterior, theta_param, x, true_label=d, n_samples=args.n_samples,
                               n_metric_samples=args.n_metric_samples, classifier=classifier, lpips_model=lpips_model)
        per_digit[str(d)] = {"digit": d, **r}
        print_summary(per_digit[str(d)], tag=label)

    scalar_keys = [k for k, v in next(iter(per_digit.values())).items() if isinstance(v, float)]
    results = {
        "model": label,
        "checkpoint": ckpt,
        "digits": digits,
        "sigma": args.sigma,
        "skip_first": args.skip_first,
        "n_posterior_samples": args.n_samples,
        "n_metric_samples": args.n_metric_samples,
        "classifier": args.classifier_path,
        "lpips": "alex" if lpips_model is not None else None,
        "pixel_range": [-1, 1],
        **(extra_info or {}),
        "per_digit": per_digit,
        # unweighted mean over digits
        "mean_over_digits": {k: float(np.mean([per_digit[str(d)][k] for d in digits])) for k in scalar_keys},
    }
    out = os.path.join(args.save_path, "evaluation.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out}")
    return results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Train the MNIST classifier used for evaluation.")
    p.add_argument("--path", default=DEFAULT_CLASSIFIER_PATH)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--max_blurs", type=int, default=2)
    a = p.parse_args()
    train_classifier(a.path, epochs=a.epochs, max_blurs=a.max_blurs)
