# Multivariate normal: prior shift

A 10-dimensional Gaussian benchmark for inference under **prior shift**.

- **Simulations** come from a source prior `p_s = N(0, I)`.
- **Real data** come from a shifted target prior `p_t = N(10·1, I)`.
- **Likelihood:** `x | θ ~ N(θ, I)` in both cases.

Every method gets:
- `D_s`: 1024 labelled source simulations.
- `D_t`: 32 unlabelled target observations.

Each method is scored against the exact posterior under the true target prior. That posterior is available in closed form, so the comparison is exact.

## Methods

Some methods first fit a target prior `N(η̂, I)` to `D_t`. They then train on `D_mix`, made of:
- the first 819 pairs of `D_s` (80%), and
- 205 new simulations from `N(η̂, I)` (20%).

This keeps the training budget at 1024. Methods with self-consistency (SC) apply the SC loss on `D_t`.

| name     | label                 | how `η̂` is fitted       | trained on | SC prior   |
|----------|-----------------------|--------------------------|------------|------------|
| (always) | NPE only (baseline)   | not fitted               | `D_s`      | —          |
| `sc`     | NPE + SC              | not fitted               | `D_s`      | `N(0, I)`  |
| `neb`    | NEB + NPE             | conventional NEB         | `D_mix`    | —          |
| `both`   | NEB + NPE + SC        | conventional NEB         | `D_mix`    | `N(η̂, I)` |
| `pepa2`  | PEPA2                 | posterior-guided NEB     | `D_mix`    | `N(η̂, I)` |
| `oracle` | Oracle-NEB + NPE + SC | oracle (exact posterior) | `D_mix`    | `N(η̂, I)` |

The three ways of fitting `η̂` (see `prior_fit.py`):
- **Conventional NEB** samples from the current prior guess `N(η, I)`.
- **Posterior-guided NEB** samples from a mix of that prior guess and the pretrained NPE-only network.
- **Oracle** uses the exact posterior, which is known only in this toy problem. It shows the best a prior fit can do.

The NPE-only baseline is trained once and drawn in every figure for comparison.

## Reproducing the results

### Requirements

The code was run with:

| package                | version |
|------------------------|---------|
| Python                 | 3.11    |
| bayesflow              | 1.1.6   |
| tensorflow             | 2.15.1  |
| tensorflow-probability | 0.23.0  |
| torch                  | 2.6.0   |
| numpy                  | 1.26.4  |
| scipy                  | 1.12.0  |
| matplotlib             | 3.10.0  |
| seaborn                | 0.13.2  |

### Commands

Run every command from the repository root.

```bash
# Train, evaluate and plot every method, then write the summary.
# A fresh clone has no checkpoints, so this trains all networks (100 epochs each).
python -m experiments.multivariate_normal run

# ...or only some methods
python -m experiments.multivariate_normal run pepa2 oracle

# Redraw the figures from saved draws (fast; no training, no TensorFlow)
python -m experiments.multivariate_normal plot

# Fit the target prior all three ways and compare them
python -m experiments.multivariate_normal fit-priors

# Rebuild results/summary.md from the finished methods
python -m experiments.multivariate_normal summary

# Quick end-to-end check in a temporary folder (leaves checkpoints/ and results/ alone)
python -m experiments.multivariate_normal run --smoke-test

# Appendix: Rerun everything for target prior means μ_t = 2, 5, 10 (see shift_size/README.md)
python -m experiments.multivariate_normal.shift_size run
```

### Caching and retraining

Trained networks and prior fits are saved under `checkpoints/`. Later runs reload them instead of retraining.

- If a saved network was trained with a different setup, `run` stops with an error rather than reusing it.
- To retrain a method, delete its folder in `checkpoints/`.

### How closely results reproduce

All datasets use fixed seeds. Posterior sampling does not, so rerunning gives slightly different metrics (about ±0.05 RMSE).

## Outputs

```
results/
  figures/<name>.pdf    one panel per observation x = μ_obs·1, μ_obs ∈ {0, 5, 10, 15, 20, 30, 50}
  metrics/<name>.json   held-out and per-panel errors, fitted prior, settings
  draws/<name>.npz      posterior draws behind each figure (git-ignored; used by `plot`)
  summary.md, .json     all methods side by side
checkpoints/            trained networks and prior fits (git-ignored)
shift_size/results/tables.tex   LaTeX results table for each μ_t
```

## Files

| file                  | contents |
|-----------------------|----------|
| `__main__.py`         | command line (`run`, `plot`, `fit-priors`, `summary`) |
| `pipeline.py`         | train → evaluate → save metrics and draws → plot; summary table |
| `config.py`           | all constants, the method list (labels, colours) and output paths |
| `data.py`             | `D_s`, `D_mix`, `D_t`, held-out target data and the evaluation grid |
| `prior_fit.py`        | fits the target prior `η̂` (conventional, posterior-guided, oracle) |
| `neb_elbo.py`         | NEB's ELBO estimator, used by the oracle fit (vendored, MIT licence) |
| `training.py`         | builds, trains and reloads the networks, including the NPE-only baseline |
| `network_config.py`   | network architecture (spline coupling flow) and trainers |
| `amortizers.py`       | NPE loss plus self-consistency loss |
| `generative_model.py` | source prior and likelihood |
| `evaluation.py`       | exact target posterior, posterior sampling and error metrics |
| `plotting.py`         | contour figures (size and font settings at the top) |
| `shift_size/`         | sweep over the size of the prior shift (`μ_t`) |
