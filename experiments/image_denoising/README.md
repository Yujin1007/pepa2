# PEPA2 on MNIST deblurring: source digits 0/3/6/9 → target digit 8

**PEPA2** = **P**osterior **E**stimation → **P**rior **A**daptation → **P**osterior **A**daptation.

This folder contains the code for the main comparison of five methods: NPE, NPE + SC, NEB + NPE, NEB + NPE + SC and
PEPA2. Results, training details and observations are in [experiment_summary.md](experiment_summary.md).

## Problem

- **Parameter θ**: an MNIST digit scaled to [−1, 1] and blurred once with a Gaussian of width 1 (784 pixels).
- **Observation x** = A θ + σ ε: the same blur (a 784×784 matrix A) plus Gaussian noise, σ = 0.05. The likelihood is
  known exactly.
- **Source data (labelled)**: 12,000 MNIST *train* images of 0/3/6/9 (θ only; x is simulated during training).
- **Target data (unlabelled)**: 400 observations x of the first 400 MNIST *test* 8s. Their θ are never used.
- **Evaluation**: MNIST test images 400+ of 0, 3, 6, 9 and 8 (574 eights), with fixed noise, identical for every
  method.

## Methods

| method | prior stage | posterior stage (`train_posterior.py`) |
|---|---|---|
| NPE | – | NPE on the 12k source images |
| NPE + SC | – | NPE on the source images + SC on the 400 target x, with the source prior (λ = 0.01) |
| NEB + NPE | pathwise NEB adaptation of the source prior (`adapt_prior_neb.py`) | NPE on 9,600 source images + 2,400 samples of the NEB prior |
| NEB + NPE + SC | as NEB + NPE | as NEB + NPE, + SC with the NEB prior (λ = 1e-3) |
| **PEPA2** | NEB with adaptive mixture importance sampling, using the source NPE as proposal (`adapt_prior_pepa2.py`) | NPE on 9,600 source images + 2,400 samples of the PEPA2 prior, + SC with the PEPA2 prior (λ = 1e-3) |

NEB + NPE + SC and PEPA2 differ only in the prior-adaptation algorithm.

## Files

| file | what it does |
|---|---|
| `make_source_data.py` | builds the 12k source training set `sim_data/source_0369_12k.npz` |
| `train_prior.py` | trains the source prior flow p_η on MNIST train 0/3/6/9 |
| `adapt_prior_neb.py` | prior adaptation with pathwise NEB; writes the adapted prior and the NEB training set |
| `adapt_prior_pepa2.py` | PEPA2 prior adaptation (adaptive mixture-IS NEB); writes the adapted prior, its α / ESS log and the PEPA2 training set |
| `train_posterior.py` | posterior training: NPE, or NPE + SC with `--sc_prior` / `--sc_lambda` |
| `evaluate.py` | metrics (RMSE, SSIM, PSNR, LPIPS, classifier accuracy) per digit and plots → `evaluation.json` |
| `make_table.py` | the main results table (mean ± std over runs) from all `evaluation.json` files |
| `plot_comparison.py` | the side-by-side figure of all methods' posterior means |
| `run_all.sh` | runs the whole pipeline as slurm jobs with dependencies |
| `networks.py` | posterior network and prior flow |
| `amortizers.py` | `AmortizedPosteriorSC`: NPE loss + self-consistency loss |
| `schedules.py`, `optimizers.py` | SC observation batches and λ ramp; Adam that skips non-finite steps |
| `utils.py` | blur / camera matrix, evaluation data, checkpoint restore, metrics; `python utils.py` trains the evaluation classifier |

## Environment

Tested with Python 3.10, TensorFlow 2.15 (GPU), TensorFlow Probability 0.23, BayesFlow 1.1.6, Keras 2.15,
NumPy 1.26, SciPy 1.12, scikit-learn, scikit-image and matplotlib. LPIPS needs `torch` and `lpips`; without them
`evaluate.py` skips LPIPS. `requirements.txt` is the export of the conda env `sc-mnist` used for all results (entries
marked `pypi_0` are pip packages and need `pip install`). This environment is separate from the `uv` project at the
repository root.

TensorFlow 2.15 needs cuDNN 8 on the library path. On our cluster it is a pip-installed cuDNN 8 outside this repository;
`run_all.sh` reads its location from `CUDNN_LIB`:

```bash
conda activate sc-mnist
export CUDNN_LIB=/home/yk826/projects/self-consistency-real/.tf_cudnn8/nvidia/cudnn/lib   # adapt to your machine
export LD_LIBRARY_PATH=$CUDNN_LIB:$LD_LIBRARY_PATH
```

Run all commands from this folder (`experiments/image_denoising`). Every training script refuses to overwrite an
existing checkpoint folder.

## Running everything

```bash
bash run_all.sh                 # runs 1-3 of every method, as slurm jobs
RUNS="1" bash run_all.sh        # one run per method
```

The script skips every step whose output already exists. Edit `SB` (sbatch options) and `ENV` (environment setup) at the
top (and `CUDNN_LIB`) for another cluster. Logs go to `slurm_logs/`. The full pipeline takes about 1.5–2 h of wall-clock time if all jobs
run in parallel, plus the source prior training if it is not there yet.

## Running the steps by hand

Approximate times are for one RTX 6000 Ada GPU.

**1. Data, source prior and evaluation classifier**

```bash
python make_source_data.py                                          # sim_data/source_0369_12k.npz, ~1 min
python train_prior.py --save ./checkpoints/prior/source_0369        # 120 epochs
python utils.py                                                     # checkpoints/mnist_classifier.keras, a few min
```

`evaluate.py` also trains the classifier automatically if it is missing.

**2. NPE (source posterior)** — about 35–50 min per run

```bash
python train_posterior.py --train_data ./sim_data/source_0369_12k.npz --seed 1 --save ./checkpoints/posterior/npe_run1
```

**3. NPE + SC** — about 1 h per run

```bash
python train_posterior.py --train_data ./sim_data/source_0369_12k.npz \
    --sc_prior ./checkpoints/prior/source_0369 --sc_lambda 0.01 --seed 1 --save ./checkpoints/posterior/npe_sc_run1
```

**4. NEB + NPE and NEB + NPE + SC**

```bash
# prior adaptation (~17 min) -> checkpoints/prior/neb, sim_data/neb_train_12k.npz
python adapt_prior_neb.py --save_prior ./checkpoints/prior/neb --out ./sim_data/neb_train_12k.npz
# NEB + NPE (~35-50 min)
python train_posterior.py --train_data ./sim_data/neb_train_12k.npz --seed 1 --save ./checkpoints/posterior/neb_npe_run1
# NEB + NPE + SC (~1 h)
python train_posterior.py --train_data ./sim_data/neb_train_12k.npz \
    --sc_prior ./checkpoints/prior/neb --sc_lambda 1e-3 --seed 1 --save ./checkpoints/posterior/neb_npe_sc_run1
```

**5. PEPA2** (needs the NPE of step 2 as its proposal)

```bash
# prior adaptation (~16 min) -> checkpoints/prior/pepa2 (+ log.json with the alpha / ESS history), sim_data/pepa2_train_12k.npz
python adapt_prior_pepa2.py --posterior ./checkpoints/posterior/npe_run1 \
    --save_prior ./checkpoints/prior/pepa2 --out ./sim_data/pepa2_train_12k.npz
# posterior adaptation: NPE on the PEPA2 data + SC with the PEPA2 prior (~1 h)
python train_posterior.py --train_data ./sim_data/pepa2_train_12k.npz \
    --sc_prior ./checkpoints/prior/pepa2 --sc_lambda 1e-3 --seed 1 --save ./checkpoints/posterior/pepa2_run1
```

For more runs, repeat the `train_posterior.py` commands with `--seed k` and `.../<method>_run<k>`. The prior adaptation
is run once and shared by all runs of a method.

**6. Evaluation, table and figure**

```bash
# one model (~12 min): metrics for digits 0, 3, 6, 9, 8 + plots
python evaluate.py --checkpoint ./checkpoints/posterior/pepa2_run1 --save_path ./outputs/eval/pepa2_run1 --label PEPA2
# main table: mean ± std over outputs/eval/<method>_run{1,2,3}
python make_table.py
# side-by-side figure of the run-1 models (target 8 | source 3)
python plot_comparison.py          # -> outputs/figures/side_by_side_digit8_seed10_digit3_seed10.{pdf,png,npz}
```

## Outputs

```
sim_data/source_0369_12k.npz              source training set (12k θ + labels)
sim_data/{neb,pepa2}_train_12k.npz        training sets of the adapted methods
checkpoints/prior/source_0369             source prior flow
checkpoints/prior/{neb,pepa2}             adapted priors (+ samples.png, log.json)
checkpoints/posterior/<method>_run<k>     posteriors; <method> in npe, npe_sc, neb_npe, neb_npe_sc, pepa2
checkpoints/mnist_classifier.keras        evaluation classifier
outputs/eval/<method>_run<k>/             evaluation.json + plots
outputs/figures/                          paper figure
```

In the working copy where the experiments were run, these folders contain the results reported in
`experiment_summary.md` (3 runs per method; for each posterior only the final checkpoint). Git tracks only the code, the
`evaluation.json` files and the figure: checkpoints and `sim_data/*.npz` are too large and are regenerated by the
scripts. Run 1 of NPE,
NPE + SC and NEB + NPE was trained without a fixed seed, and GPU training is not bit-reproducible, so re-running gives
statistically equivalent but not identical numbers.

The original NPLE / NPLE + SC code of this folder and the development runs (ablations, the no-SC control, the oracle)
are not part of this branch.
