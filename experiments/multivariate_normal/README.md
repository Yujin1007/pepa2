# Multivariate normal: prior shift (source prior N(0, I), true target prior N(10, I))

A 10-dimensional Gaussian model where simulations come from a **source prior** `p_s = N(0, I)` and real
data come from a shifted **true target prior** `p_t = N(10·1, I)`. The likelihood is `x | θ ~ N(θ, I)`.
Each method gets the 1024 source simulations `D_s` and 32 unlabeled target observations `D_t`. It is
evaluated against the exact posterior under the true target prior.

Methods that fit a target prior `N(η̂, I)` train on
**D_mix** = the first 819 pairs of `D_s` (80 %) + 205 fresh simulations from `N(η̂, I)` (20 %),
so the supervised budget stays at 1024. With SC, the SC loss is evaluated on `D_t` under `N(η̂, I)`.

| method   | label                 | supervised data | prior fit (see `prior_fit.py`)        | SC on `D_t` under |
|----------|-----------------------|-----------------|---------------------------------------|-------------------|
| (always) | NPE only (baseline)   | `D_s`           | —                                     | —                 |
| `sc`     | NPE + SC              | `D_s`           | —                                     | `N(0, I)`         |
| `neb`    | NEB + NPE             | D_mix(η_B)      | B: conventional NEB (prior sampling)  | —                 |
| `both`   | NEB + NPE + SC        | D_mix(η_B)      | B                                     | `N(η_B, I)`       |
| `pepa2`  | PEPA2                 | D_mix(η_C)      | C: posterior-guided NEB, adaptive α   | `N(η_C, I)`       |
| `oracle` | Oracle-NEB + NPE + SC | D_mix(η_A)      | A: exact-posterior ELBO (oracle)      | `N(η_A, I)`       |

## Running

From the repository root:

```bash
# Train (or reload), evaluate and plot every method, then write the summary
uv run python -m experiments.multivariate_normal run
# ... or just some methods
uv run python -m experiments.multivariate_normal run pepa2 oracle

# Redraw figures from saved draws: no training, no TensorFlow (for restyling)
uv run python -m experiments.multivariate_normal plot

# Fit (or reload) the three target priors and compare them
uv run python -m experiments.multivariate_normal fit-priors

# Re-tabulate finished methods
uv run python -m experiments.multivariate_normal summary

# Tiny end-to-end check in a temporary folder (touches no checkpoints or results)
uv run python -m experiments.multivariate_normal run --smoke-test
```

Everything is cached:
- Networks load from `checkpoints/<method>/` when their `config.json` matches the current setup.
  A checkpoint trained with a different η̂ or `D_t` raises an error rather than being reused.
  An unfinished run (weights but no `config.json`) also raises an error.
- Prior fits load from `checkpoints/prior_fits/<A|B|C>.json` when their settings match.

To retrain something, delete its folder or file.

## Layout

```
config.py       constants, the method registry (labels, colours) and the on-disk layout (Paths)
generative_model.py   prior N(0, I) and likelihood N(theta, I), with log densities (used by the SC loss)
network_config.py     the inference network (spline coupling flow) and NPE / NPE + SC trainers
amortizers.py   AmortizedPosteriorSC: NPE loss + self-consistency loss
data.py         D_s, D_mix, D_t, held-out target data and the evaluation grid (all fixed seeds)
neb_elbo.py     approach A: NEB's ELBO estimator (vendored, MIT) with the exact posterior
prior_fit.py    approaches A, B and C for fitting η̂, with caching
training.py     building / training / reloading networks; the NPE-only baseline
evaluation.py   exact target posterior, sampling and error metrics
plotting.py     contour figures (from draws only)
pipeline.py     run / replot / summarize / smoke_test
__main__.py     command line

checkpoints/    (git-ignored) npe/ baseline (also PEPA2's frozen q_s), one folder per method, prior_fits/
results/
  figures/<method>.pdf    one panel per observed mean μ_obs ∈ {0, 5, 10, 15, 20, 30, 50}
  metrics/<method>.json   held-out and per-panel errors, prior fit, figure title
  draws/<method>.npz      (git-ignored) posterior draws behind each figure
  summary.md / .json      all methods side by side
```

## Notes

- All networks work in physical coordinates and are trained from scratch: 100 epochs, lr 5e-4, batch 32.
- The reference posterior is computed per coordinate (`evaluation.target_posterior`). The upstream
  repository's `accurate_posterior` helper averaged the coordinates of a single observation into one
  mean, which distorts these metrics.
- The NPE-only baseline returns non-finite draws at μ_obs = 50. Its errors there show as `n/a`.
- Posterior sampling is not seeded, so rerunning `run` on the same checkpoints changes the metrics
  slightly (about ±0.05 in the per-panel RMSE).
