"""Target prior estimation: three ways of fitting p_eta = N(eta, I) to the unlabeled D_t.

All three start at eta = 0 (the source prior), use only the 32 observations in D_t, and use the
same optimiser (full batch, SGD with lr 0.2 for 1000 steps, eta_hat = mean of the iterates over the
last 200 steps). They differ only in how log p_eta(x) is estimated.

  A  Oracle (exact-posterior ELBO). theta_k ~ N((x + eta) / 2, I / 2), the exact current posterior,
     and the ELBO E_q[log p(x | theta) p_eta(theta) / q(theta | x)] is maximised. q is exact, so
     the ELBO is tight. This is neb_elbo.estimate_prior (16 draws per observation per step). It
     needs the analytical posterior, unavailable in realistic problems.

  B  Conventional NEB (prior sampling). theta_1..K ~ N(eta, I),
         p_hat_eta(x) = (1/K) sum_k p(x | theta_k),
     minimise -(1/n) sum_i log p_hat_eta(x_i). This is the prior-sampling NEB used for MNIST.

  C  PEPA2 (posterior-guided NEB). theta_1..K ~ r(theta | x) = (1 - alpha) N(eta, I) + alpha q_s(theta | x),
     with q_s the frozen source NPE (the NPE-only baseline),
         p_hat_{eta,alpha}(x) = (1/K) sum_k p(x | theta_k) p_eta(theta_k) / r(theta_k | x),
     minimise the same estimated negative log marginal likelihood as B. Draws are stratified
     (round(alpha K) from q_s, the rest from N(eta, I)); weights use the full mixture density.
     alpha is selected every SELECT_EVERY steps from ALPHA_GRID = {0, 0.25, 0.5, 0.75, 0.9} by mean
     ESS / K (alpha = 1 is excluded, so the current prior is never abandoned entirely); if every
     candidate has mean ESS < ESS_FALLBACK, the candidate with the highest estimated log marginal
     likelihood is chosen instead (MNIST's rule).
     B is exactly C with alpha = 0: both run through the same code.

Gradient (B and C): draws and the proposal density are held fixed within a step, so
    grad_eta log p_hat(x) = sum_k w~_k grad_eta log p_eta(theta_k) = sum_k w~_k (theta_k - eta),
with w~ the self-normalised importance weights. A's ELBO gradient is E_q[theta - eta] with exact
posterior draws. So all three take the same step eta += lr * E_post[theta - eta] (an EM step);
only the quality of the posterior draws differs: exact (A), prior importance sampling (B), or
mixture importance sampling (C).

The closed-form MLE (sample mean of D_t) and the exact log marginal likelihood
log N(x; eta, 2I) are recorded for diagnostics only, never used by B or C.
"""
import json

import numpy as np
from scipy.special import logsumexp

from .config import EPOCHS, MU_T, NOISE_STD, PRIOR_STD, Paths
from .data import target_observations
from .utils import load_json, save_json

K = 512  # importance-sampling draws per observation per step (B, C)
STEPS, LR, TAIL = 1000, 0.2, 200  # as estimate_prior (approach A)
# alpha = 1 is excluded: the proposal always keeps a (1 - alpha) >= 0.1 share of draws from the
# current prior, so the adaptive mechanism can never completely abandon it.
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 0.9)
SELECT_EVERY = 50  # 20 selection points over 1000 steps, as MNIST's 20
ESS_FALLBACK = 1.5
LOG_EVERY = 10
APPROACHES = {"A": "oracle (exact-posterior ELBO)", "B": "conventional NEB (prior sampling, alpha = 0)",
              "C": "PEPA2 (posterior-guided NEB, adaptive alpha)"}
LABELS = {"A": "oracle exact-posterior ELBO", "B": r"conventional NEB ($\alpha$=0)",
          "C": r"posterior-guided NEB ($\alpha$ adaptive)"}
# Recorded with each fit, so a cached fit is redone if the settings change.
SETTINGS = {"A": dict(method="neb_elbo.estimate_prior", seed=0),
            "B": dict(alpha=0.0, k=K, steps=STEPS, lr=LR, tail=TAIL),
            "C": dict(alpha="adaptive", alpha_grid=list(ALPHA_GRID), select_every=SELECT_EVERY,
                      ess_fallback=ESS_FALLBACK, k=K, steps=STEPS, lr=LR, tail=TAIL)}


def _normal_logpdf(x, mean, std):
    return (-0.5 * ((x - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)).sum(-1)


def proposal_weights(observations, eta, alpha, q_s, rng, k=K):
    """Draws theta (n, k, D) from the mixture proposal and their log importance weights (n, k)."""
    n, d = observations.shape
    m = int(round(alpha * k))  # draws from q_s
    theta_prior = eta + rng.normal(0.0, PRIOR_STD, (n, k - m, d))
    if m:
        draws = q_s.amortizer.sample({"direct_conditions": observations.astype(np.float32)}, n_samples=m)
        theta = np.concatenate([theta_prior, np.asarray(draws, dtype=np.float64).reshape(n, m, d)], axis=1)
    else:
        theta = theta_prior
    bad = ~np.isfinite(theta).all(-1)  # non-finite q_s draws get zero weight
    theta = np.where(bad[..., None], eta, theta)

    log_lik = _normal_logpdf(observations[:, None, :], theta, NOISE_STD)
    log_prior = _normal_logpdf(theta, eta, PRIOR_STD)
    if alpha == 0:
        log_r = log_prior  # q_s is never evaluated
    else:
        conditions = np.repeat(observations, k, axis=0).astype(np.float32)
        log_q = np.asarray(q_s.amortizer.log_posterior(
            {"parameters": theta.reshape(-1, d).astype(np.float32), "direct_conditions": conditions}),
            dtype=np.float64).reshape(n, k)
        log_q = np.where(np.isfinite(log_q), log_q, -np.inf)
        log_r = log_q if alpha == 1 else np.logaddexp(np.log1p(-alpha) + log_prior, np.log(alpha) + log_q)
    with np.errstate(invalid="ignore"):
        log_w = log_lik + log_prior - log_r
    log_w = np.where(bad | ~np.isfinite(log_r) | ~np.isfinite(log_w), -np.inf, log_w)
    return theta, log_w, int(bad.sum())


def weight_stats(log_w, k=K):
    """Per-observation ESS and log p_hat(x) = log mean_k w_k."""
    log_sum = logsumexp(log_w, axis=1)
    ess = np.exp(2 * log_sum - logsumexp(2 * log_w, axis=1))
    return ess, log_sum - np.log(k)


def select_alpha(observations, eta, q_s, rng, k=K):
    candidates = []
    for alpha in ALPHA_GRID:
        _, log_w, _ = proposal_weights(observations, eta, alpha, q_s, rng, k)
        ess, log_p = weight_stats(log_w, k)
        candidates.append(dict(alpha=alpha, mean_ess=float(ess.mean()), mean_ess_over_k=float(ess.mean() / k),
                               mean_log_p_hat=float(log_p.mean())))
    if max(c["mean_ess"] for c in candidates) < ESS_FALLBACK:
        rule = "log marginal likelihood fallback"
        chosen = max(candidates, key=lambda c: c["mean_log_p_hat"])
    else:
        rule = "ESS/K"
        chosen = max(candidates, key=lambda c: c["mean_ess_over_k"])
    return chosen["alpha"], dict(rule=rule, chosen=chosen["alpha"], candidates=candidates)


def fit_importance_sampling(observations, alpha, q_s=None, seed=0, steps=STEPS, k=K):
    """Approaches B (alpha = 0) and C (alpha = "adaptive")."""
    n, d = observations.shape
    rng = np.random.default_rng(40000 + seed)
    eta = np.zeros(d)
    adaptive = alpha == "adaptive"
    current = None if adaptive else float(alpha)
    tail, trajectory, selections, nonfinite = [], [], [], 0
    for step in range(steps):
        if adaptive and step % SELECT_EVERY == 0:
            current, record = select_alpha(observations, eta, q_s, rng, k)
            selections.append(dict(step=step, **record))
        theta, log_w, bad = proposal_weights(observations, eta, current, q_s, rng, k)
        nonfinite += bad
        weights = np.exp(log_w - logsumexp(log_w, axis=1, keepdims=True))
        gradient = (weights[..., None] * (theta - eta)).sum(1).mean(0)
        if step % LOG_EVERY == 0:
            ess, log_p = weight_stats(log_w, k)
            exact = _normal_logpdf(observations, eta, np.sqrt(PRIOR_STD ** 2 + NOISE_STD ** 2))
            trajectory.append(dict(step=step, alpha=current, eta_mean=float(eta.mean()),
                                   eta_rmse_to_mu_t=float(np.sqrt(np.mean((eta - MU_T) ** 2))),
                                   mean_ess=float(ess.mean()), mean_ess_over_k=float(ess.mean() / k),
                                   log_p_hat_minus_exact=float((log_p - exact).mean())))
        if not np.isfinite(gradient).all():
            raise FloatingPointError(f"Non-finite prior gradient at step {step}")
        eta = eta + LR * gradient
        if step >= steps - TAIL:
            tail.append(eta.copy())
    return np.mean(tail, axis=0), dict(nonfinite_proposal_draws=nonfinite, alpha_selections=selections,
                                       trajectory=trajectory)


def fit(approach, observations, q_s=None, steps=STEPS, k=K):
    if approach == "A":
        from .neb_elbo import estimate_prior  # torch
        eta, mle_error = estimate_prior(observations, 0)
        return eta, dict(max_abs_difference_from_mle=mle_error)
    return fit_importance_sampling(observations, SETTINGS[approach]["alpha"], q_s, steps=steps, k=k)


def fitted_prior(approach, paths=Paths(), steps=STEPS, k=K, epochs=EPOCHS, max_sims=None):
    """Fit (or reload) eta with approach A, B or C on D_t; cached in <checkpoints>/prior_fits/<approach>.json.

    NEB + NPE and NEB + NPE + SC share the approach-B fit. Approach C loads (or trains, with
    `epochs` / `max_sims`) the NPE-only baseline as q_s.
    """
    observations = target_observations()
    settings = dict(SETTINGS[approach], **({} if approach == "A" else dict(steps=steps, k=k)))
    path = paths.prior_fits / f"{approach}.json"
    if path.exists():
        record = load_json(path)
        if record["settings"] == json.loads(json.dumps(settings)) and \
                np.allclose(record["observations"], observations):
            return record
    print(f"Fitting the target prior with approach {approach}: {APPROACHES[approach]}", flush=True)
    q_s = None
    if approach == "C":
        from . import training  # TensorFlow
        q_s = training.baseline(paths, epochs, max_sims)
    eta, diagnostics = fit(approach, observations, q_s, steps=steps, k=k)
    mle = observations.mean(0)  # diagnostic only
    record = dict(approach=approach, description=APPROACHES[approach], settings=settings,
                  eta_hat=eta.tolist(), eta_hat_minus_mu_t=(eta - MU_T).tolist(),
                  eta_hat_rmse=float(np.sqrt(np.mean((eta - MU_T) ** 2))),
                  closed_form_mle=mle.tolist(),
                  eta_hat_rmse_to_mle=float(np.sqrt(np.mean((eta - mle) ** 2))),
                  mle_rmse=float(np.sqrt(np.mean((mle - MU_T) ** 2))),
                  observations=observations.tolist(), **diagnostics)
    save_json(path, record)
    print(f"  eta_hat mean={eta.mean():.3f}, RMSE(eta_hat - mu_t)={record['eta_hat_rmse']:.3f}, "
          f"RMSE(eta_hat - MLE)={record['eta_hat_rmse_to_mle']:.3f}", flush=True)
    return record


def fit_all(paths=Paths()):
    """Fit (or reload) all three priors and print how close each gets to mu_t."""
    records = {a: fitted_prior(a, paths) for a in APPROACHES}
    print(f"\n{'approach':<52s} {'mean eta_hat':>12s} {'RMSE to mu_t':>13s} {'RMSE to MLE':>12s}")
    for a, r in records.items():
        print(f"{a}  {r['description']:<49s} {np.mean(r['eta_hat']):12.3f} {r['eta_hat_rmse']:13.3f} "
              f"{r['eta_hat_rmse_to_mle']:12.3f}")
    print(f"(closed-form MLE RMSE to mu_t: {records['A']['mle_rmse']:.3f})")
    return records
