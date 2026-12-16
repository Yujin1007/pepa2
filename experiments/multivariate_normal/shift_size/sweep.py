"""Shift-size ablation: rerun the whole prior-shift experiment for several target prior means mu_t.

Only mu_t changes. Every other setting (data sizes, seeds, the observation grid, networks, prior
fits, training) is the parent experiment's own code and constants, unmodified.

How mu_t is changed: each mu_t runs in its own Python process (`worker`), which sets
`config.MU_T` before importing any other module of the parent package. Those modules read MU_T
when they are imported, so they all see the new value; `_load_pipeline` checks this.

Per mu_t, everything lives in mu_<mu_t>/ with the parent's layout (checkpoints/, results/).
- The NPE-only baseline is trained on source simulations only, so it does not depend on mu_t;
  every folder starts from a copy of the parent's checkpoints/npe.
- mu_t = 10 is the parent experiment itself, so its folder starts as a copy of the parent's
  checkpoints/ and results/, and its table reproduces the main results table.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .. import config
from ..utils import load_json

HERE = Path(__file__).resolve().parent
SHIFTS = (2, 5, 10)
METHOD_ORDER = ("sc", "neb", "both", "pepa2", "oracle")  # table rows after NPE
TABLE_LABELS = {"npe": "NPE", "sc": "NPE+SC", "neb": "NEB+NPE", "both": "NEB+NPE+SC", "pepa2": "PEPA2",
                "oracle": "Oracle-NEB+NPE+SC"}


def folder(mu_t):
    return HERE / f"mu_{mu_t:g}"


def paths_for(mu_t):
    return config.Paths.under(folder(mu_t))


# ---------------------------------------------------------------- running

def _load_pipeline(mu_t):
    """Set MU_T, then import the modules that read it. Must run before they are imported anywhere."""
    for module in ("pipeline", "data", "evaluation", "plotting", "prior_fit"):
        if f"{__package__.rsplit('.', 1)[0]}.{module}" in sys.modules:
            raise RuntimeError(f"{module} was imported before MU_T was set; run each mu_t in a fresh process")
    config.MU_T = float(mu_t)
    from .. import data, evaluation, pipeline, plotting, prior_fit
    assert all(m.MU_T == float(mu_t) for m in (data, evaluation, pipeline, plotting, prior_fit))
    return pipeline


def _prepare(mu_t):
    """Seed a new mu_t folder from the parent experiment (see the module docstring)."""
    target, parent = paths_for(mu_t), config.Paths()
    if float(mu_t) == 10.0:
        for name in ("checkpoints", "results"):
            if not (folder(mu_t) / name).exists():
                shutil.copytree(getattr(parent, name), getattr(target, name))
    elif not (target.checkpoints / config.BASELINE).exists():
        shutil.copytree(parent.checkpoints / config.BASELINE, target.checkpoints / config.BASELINE)


def worker(mu_t, paths=None, **settings):
    """Run every method for one mu_t (skipping finished ones), then write its summary."""
    pipeline = _load_pipeline(mu_t)
    if paths is None:
        _prepare(mu_t)
        paths = paths_for(mu_t)
    for name in METHOD_ORDER:
        if paths.metrics_file(name).exists():
            print(f"[mu_t={mu_t:g}] {name}: already done", flush=True)
            continue
        print(f"[mu_t={mu_t:g}] {name}: running", flush=True)
        pipeline.run(name, paths, **settings)
    pipeline.summarize(paths)


def run(shifts=SHIFTS, parallel=True):
    """One worker process per mu_t (in parallel by default), each logging to mu_<mu_t>/log.txt."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    jobs = []
    for mu_t in shifts:
        folder(mu_t).mkdir(parents=True, exist_ok=True)
        log = open(folder(mu_t) / "log.txt", "a")
        command = [sys.executable, "-m", __package__, "worker", f"{mu_t:g}"]
        print(f"mu_t={mu_t:g}: started, log in {folder(mu_t).relative_to(config.ROOT)}/log.txt", flush=True)
        job = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        jobs.append((mu_t, job, log))
        if not parallel:
            job.wait()
    failed = []
    for mu_t, job, log in jobs:
        if job.wait():
            failed.append(mu_t)
        log.close()
        print(f"mu_t={mu_t:g}: {'FAILED' if job.returncode else 'done'}", flush=True)
    if failed:
        raise SystemExit(f"Failed for mu_t = {', '.join(f'{m:g}' for m in failed)}; see their log.txt")
    print(tables())  # every finished mu_t, not only the ones just run


def smoke_test(shifts=(2, 5)):
    """Tiny end-to-end runs in a temporary folder (one process per mu_t), then a table."""
    with tempfile.TemporaryDirectory(prefix="shift-size-smoke-") as tmp:
        for mu_t in shifts:
            subprocess.run([sys.executable, "-m", __package__, "worker", f"{mu_t:g}", "--smoke-test", tmp],
                           check=True)
        print(tables(shifts, root=Path(tmp)))


# ---------------------------------------------------------------- tables

def _rows(paths):
    """Table rows for one mu_t: NPE first, then each method; None marks a failure (non-finite draws)."""
    rows = []
    for name in METHOD_ORDER:
        record = load_json(paths.metrics_file(name))
        if not rows:
            rows.append(dict(name="npe", eta=None, heldout=record["heldout"][config.BASELINE_LABEL]["aggregate"],
                             grid=[p[config.BASELINE_LABEL]["mean_rmse"] for p in record["per_panel"]]))
        label, fit = config.METHODS[name].label, record["prior_fit"]
        rows.append(dict(name=name, eta=None if fit is None else fit["eta_hat_rmse"],
                         heldout=record["heldout"][label]["aggregate"],
                         grid=[p[label]["mean_rmse"] for p in record["per_panel"]]))
    return rows


def table(mu_t, paths=None):
    """The LaTeX results table for one mu_t, in the same format as the main Gaussian table."""
    rows = _rows(paths or paths_for(mu_t))
    columns = [lambda r: r["eta"],
               lambda r: None if r["heldout"] is None else r["heldout"]["mean_rmse"],
               lambda r: None if r["heldout"] is None else r["heldout"]["sd_rmse"]]
    columns += [lambda r, i=i: r["grid"][i] for i in range(len(config.OBSERVED_MEANS))]
    digits = [3] + [2] * (len(columns) - 1)

    # Bold: the best non-oracle value in each column (ties after rounding are all bold).
    best = []
    for column, d in zip(columns, digits):
        values = [column(r) for r in rows if r["name"] != "oracle"]
        values = [round(v, d) for v in values if v is not None]
        best.append(min(values) if values else None)

    def cell(row, column, d, best_value):
        value = column(row)
        if value is None:
            return "--" if column is columns[0] else "fail"
        text = f"{value:.{d}f}"
        return rf"\textbf{{{text}}}" if row["name"] != "oracle" and round(value, d) == best_value else text

    lines = []
    for row in rows:
        label = TABLE_LABELS[row["name"]]
        if row["name"] == "oracle":
            lines.append(r"        \midrule")
            label = rf"\textit{{{label}}}"
        cells = [cell(row, c, d, b) for c, d, b in zip(columns, digits, best)]
        lines.append("        " + " & ".join([label, *cells]) + r" \\")

    n_grid = len(config.OBSERVED_MEANS)
    grid_header = " & ".join(f"${m:g}$" for m in config.OBSERVED_MEANS)
    return "\n".join([
        r"\begin{table}[t]",
        r"    \centering",
        r"    \scriptsize",
        r"    \setlength{\tabcolsep}{3.5pt}",
        rf"    \caption{{\textbf{{Multivariate Gaussian Results, $\mu_{{\mathrm{{t}}}}={mu_t:g}$.}} Posterior mean "
        r"and SD RMSE against the exact target posterior on 32 held-out target observations, and posterior mean "
        r"RMSE across the observation grid. $\mathrm{RMSE}(\widehat\eta)$ denotes the error of the estimated "
        r"prior mean.}",
        rf"    \label{{tab:gaussian-results-mu{mu_t:g}}}",
        rf"    \begin{{tabular}}{{lc cc {'c' * n_grid}}}",
        r"        \toprule",
        rf"        & & \multicolumn{{2}}{{c}}{{Held-out target}} & \multicolumn{{{n_grid}}}{{c}}{{Grid, $\mu_{{\mathrm{{obs}}}}$}} \\",
        rf"        \cmidrule(lr){{3-4}}\cmidrule(lr){{5-{4 + n_grid}}}",
        rf"        Method & $\mathrm{{RMSE}}(\widehat\eta)$ & Mean & SD & {grid_header} \\",
        r"        \midrule",
        *lines,
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ])


def tables(shifts=SHIFTS, root=None):
    """Every finished mu_t's table; written to results/tables.tex (unless `root` is a test folder)."""
    parts = []
    for mu_t in shifts:
        paths = paths_for(mu_t) if root is None else config.Paths.under(Path(root) / f"mu_{mu_t:g}")
        if not all(paths.metrics_file(n).exists() for n in METHOD_ORDER):
            print(f"(mu_t={mu_t:g}: not finished, skipped)")
            continue
        parts.append(table(mu_t, paths))
    text = "\n\n".join(parts)
    if root is None and parts:
        out = HERE / "results" / "tables.tex"
        out.parent.mkdir(exist_ok=True)
        out.write_text(text + "\n")
        print(f"Saved {out.relative_to(config.ROOT)}")
    return text
