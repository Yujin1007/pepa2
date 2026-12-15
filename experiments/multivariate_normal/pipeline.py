"""Train (or reload), evaluate and plot one method, re-plot from saved draws, and summarise.

  method  label                   supervised data        SC prior          SC observations
  sc      NPE + SC                D_s from N(0, I)       N(0, I) (source)  D_t
  neb     NEB + NPE               D_mix(eta_B)           --                --
  both    NEB + NPE + SC          D_mix(eta_B)           N(eta_B, I)       D_t
  pepa2   PEPA2                   D_mix(eta_C)           N(eta_C, I)       D_t
  oracle  Oracle-NEB + NPE + SC   D_mix(eta_A)           N(eta_A, I)       D_t

D_mix(eta) = 819 source pairs of D_s + 205 simulations from N(eta, I) (see data.mix_data).
eta_A / eta_B / eta_C come from prior_fit.py (A oracle ELBO, B conventional NEB, C PEPA2).
The NPE-only baseline is drawn in every figure.
"""
import tempfile

import numpy as np

from . import config, data, plotting, prior_fit
from .config import BASELINE_LABEL, METHODS, MU_T, N_HELDOUT, N_MIX_FITTED, N_MIX_SOURCE, N_TARGET, \
    OBSERVED_MEANS, Paths
from .utils import load_json, save_json


def _relative(path):
    try:
        return str(path.relative_to(config.ROOT))
    except ValueError:
        return str(path)


def _heldout_line(label, method, baseline):
    fmt = lambda m: "n/a" if m["aggregate"] is None else f"{m['aggregate']['mean_rmse']:.2f}"
    return (f"held-out target obs (n={N_HELDOUT}, x ~ N({MU_T:g}, 2I)) mean RMSE: "
            f"{label} {fmt(method)}, {BASELINE_LABEL} {fmt(baseline)}")


def run(name, paths=Paths(), epochs=config.EPOCHS, max_sims=None, steps=prior_fit.STEPS, k=prior_fit.K):
    """Train (or reload) method `name`, evaluate it, and write its draws, metrics and figure."""
    import torch  # deferred with TensorFlow so that re-plotting and summaries stay lightweight

    from . import evaluation, training

    torch.set_num_threads(1)
    method = METHODS[name]
    d_t = data.target_observations()

    if method.approach is None:  # NPE + SC: source simulations, source prior
        fit, eta_hat = None, None
        title = rf"{method.label}: SC on D$_t$ (n={N_TARGET}) under the source prior $\mathcal{{N}}(0, I)$"
    else:
        fit = prior_fit.fitted_prior(method.approach, paths, steps=steps, k=k, epochs=epochs, max_sims=max_sims)
        eta_hat = np.array(fit["eta_hat"])
        title = (rf"{method.label}: D$_{{mix}}$ with prior $\mathcal{{N}}(\hat\eta, I)$ from "
                 rf"{prior_fit.LABELS[method.approach]} on D$_t$ (n={N_TARGET}), "
                 rf"RMSE($\hat\eta-\mu_t$)={fit['eta_hat_rmse']:.2f}")

    print(f"Preparing {method.label}", flush=True)
    trainer = training.method_network(paths, name, method, d_t, eta_hat, epochs, max_sims)
    baseline = training.baseline(paths, epochs, max_sims)

    grid = data.grid_observations()
    references = [evaluation.target_reference(x) for x in grid]
    baseline_draws = [evaluation.sample(baseline, x) for x in grid]
    heldout = data.heldout_target_observations()
    baseline_heldout = evaluation.heldout_metrics(baseline, heldout)
    draws = [evaluation.sample(trainer, x) for x in grid]
    method_heldout = evaluation.heldout_metrics(trainer, heldout)
    subtitle = _heldout_line(method.label, method_heldout, baseline_heldout)

    paths.draws.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(paths.draws_file(name), method=np.stack(draws), baseline=np.stack(baseline_draws),
                        reference=np.stack([r[0] for r in references]), grid=np.stack(grid))
    save_json(paths.metrics_file(name), dict(
        method=method.label, n_obs=N_TARGET, mu_t=MU_T,
        figure=dict(title=title, subtitle=subtitle),
        reference="posterior under true target prior N(mu_t, I), computed per coordinate",
        simulations="D_s, N(0, I)" if fit is None else
        f"D_mix: {N_MIX_SOURCE} source pairs of D_s + {N_MIX_FITTED} sims from N(eta_hat, I)",
        sc=dict(prior="N(0, I) (source)" if fit is None else "N(eta_hat, I)", observations="D_t")
        if method.sc else None,
        target_observations="D_t: theta ~ N(mu_t, I), x ~ N(theta, I), seed 10000",
        target_observations_values=d_t.tolist(),
        prior_fit=None if fit is None else {k_: v for k_, v in fit.items() if k_ != "observations"},
        checkpoints={BASELINE_LABEL: _relative(paths.checkpoints / config.BASELINE),
                     method.label: _relative(paths.checkpoints / name)},
        heldout=dict(description="theta ~ N(mu_t, I), x ~ N(theta, I); vs true-target posterior",
                     observations=heldout.tolist(), **{BASELINE_LABEL: baseline_heldout, method.label: method_heldout}),
        observed_means=list(OBSERVED_MEANS), grid_observations=[x.tolist() for x in grid],
        per_panel=[{BASELINE_LABEL: evaluation.error(b, ref[1], ref[2]),
                    method.label: evaluation.error(d, ref[1], ref[2])}
                   for d, ref, b in zip(draws, references, baseline_draws)]))
    replot(name, paths)


def replot(name, paths=Paths()):
    """Redraw a method's figure from its saved draws (no TensorFlow, no checkpoint)."""
    saved = np.load(paths.draws_file(name))
    figure = load_json(paths.metrics_file(name))["figure"]
    path = paths.figure(name)
    plotting.plot(saved["method"], saved["reference"], saved["baseline"], METHODS[name], path,
                  title=figure["title"], subtitle=figure["subtitle"])
    print(f"Saved {_relative(path)}", flush=True)


def _fmt(value):
    return "  n/a" if value is None else f"{value:5.2f}"


def summarize(paths=Paths()):
    """Collect every finished method's metrics into results/summary.{json,md} and print the tables."""
    rows, npe = [], None
    for name, method in METHODS.items():
        path = paths.metrics_file(name)
        if not path.exists():
            print(f"(missing: {_relative(path)})")
            continue
        record = load_json(path)
        npe = npe or dict(label="NPE", heldout=record["heldout"][BASELINE_LABEL]["aggregate"],
                          grid=[p[BASELINE_LABEL] for p in record["per_panel"]], eta=None)
        fit = record["prior_fit"]
        rows.append(dict(label=method.label, heldout=record["heldout"][method.label]["aggregate"],
                         grid=[p[method.label] for p in record["per_panel"]],
                         eta=None if fit is None else dict(mean=float(np.mean(fit["eta_hat"])),
                                                           rmse=fit["eta_hat_rmse"])))
    if npe is None:
        return None
    rows = [npe] + rows

    columns = ["method", "eta_hat mean", "eta_hat RMSE", "held-out"] + [f"mu_obs={m}" for m in OBSERVED_MEANS]
    markdown = ["# Multivariate normal prior shift: summary", "",
                f"Error vs the posterior under the true target prior N({MU_T:g}, I); "
                f"n = {N_TARGET} unlabeled target observations. `n/a`: the network returned non-finite draws."]
    for key, heading in (("mean_rmse", "Posterior mean RMSE"), ("sd_rmse", "Posterior SD RMSE")):
        markdown += ["", f"## {heading}", "", "| " + " | ".join(columns) + " |",
                     "|" + "|".join(["---"] + ["---:"] * (len(columns) - 1)) + "|"]
        print(f"\n{heading.lower()} vs the true-target posterior (n = {N_TARGET} target obs)")
        print(f"{'method':<24s} {'eta_hat':>7s} {'RMSE':>5s}  held-out" +
              "".join(f"  mu{m:<3d}" for m in OBSERVED_MEANS))
        for r in rows:
            eta = ["-", "-"] if r["eta"] is None else [f"{r['eta']['mean']:.2f}", f"{r['eta']['rmse']:.2f}"]
            held = None if r["heldout"] is None else r["heldout"][key]
            cells = [_fmt(held)] + [_fmt(p[key]) for p in r["grid"]]
            print(f"{r['label']:<24s} {eta[0]:>7s} {eta[1]:>5s}     " + "  ".join(cells))
            markdown.append("| " + " | ".join([r["label"], *eta, *(c.strip() for c in cells)]) + " |")
    save_json(paths.results / "summary.json", rows)
    (paths.results / "summary.md").write_text("\n".join(markdown) + "\n")
    print(f"\nSaved {_relative(paths.results / 'summary.md')} and summary.json")
    return rows


def smoke_test(names):
    """Tiny runs in a temporary folder (1 epoch, 64 simulations, 20 prior-fit steps, K = 64), then reloads."""
    with tempfile.TemporaryDirectory(prefix="multivariate-normal-smoke-") as folder:
        paths = Paths.under(folder)
        settings = dict(epochs=1, max_sims=64, steps=20, k=64)
        for name in names:
            run(name, paths, **settings)
            record = load_json(paths.metrics_file(name))
            assert np.allclose(record["target_observations_values"], data.target_observations())
            if record["prior_fit"] is not None:
                assert np.isfinite(record["prior_fit"]["eta_hat"]).all()
            stamp = (paths.checkpoints / name / "config.json").stat().st_mtime_ns
            run(name, paths, **settings)  # reloads without retraining
            assert (paths.checkpoints / name / "config.json").stat().st_mtime_ns == stamp
            assert paths.figure(name).stat().st_size > 0
            print(f"{METHODS[name].label}: prior fit, training, evaluation, plotting and reload checks passed.")
        assert summarize(paths) is not None
