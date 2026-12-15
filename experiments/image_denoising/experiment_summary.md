# Experiment summary: PEPA2 vs. baselines on MNIST deblurring/denoising (source 0/3/6/9 → target 8)

**PEPA2** = **P**osterior **E**stimation → **P**rior **A**daptation → **P**osterior **A**daptation.
How to run everything: [README.md](README.md). Statements marked as development runs refer to ablations that were run
during development and are not part of this repository's code.

## 1. Task

| | |
|---|---|
| Parameter θ | MNIST digit in [−1, 1], blurred once (Gaussian PSF width 1), 28×28 = 784 dims |
| Observation x | x = A θ + σ ε, A = the same Gaussian blur (784×784 matrix), σ = 0.05, ε ~ N(0, I). Exact likelihood is known |
| Source (labelled θ) | 12,000 real MNIST *train* images of digits 0/3/6/9 (`sim_data/source_0369_12k.npz`) |
| Target (unlabelled) | 400 observations x of digit 8: MNIST *test* 8s no. 0–399 (θ never used) |
| Evaluation | MNIST test images no. 400+ of each digit: 0: 580, 3: 610, 6: 558, 9: 609, **8: 574**. Fixed noise (seed 0), identical for all methods |

## 2. Main results (digit 8 = target)

Mean ± standard deviation over 3 posterior-training runs per method (best mean in bold; the oracle is a single run).
Reproduce the table with `python make_table.py`.

| method | RMSE | per-image RMSE | SSIM | PSNR | LPIPS | Acc. 8 | RMSE 0 | RMSE 3 | RMSE 6 | RMSE 9 | source mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NPE | 0.0989 ± 0.0079 | 0.0852 ± 0.0050 | 0.909 ± 0.015 | 28.49 ± 0.37 | **0.021 ± 0.002** | 0.960 ± 0.010 | **0.0535 ± 0.0028** | **0.0767 ± 0.0075** | **0.0576 ± 0.0036** | **0.0549 ± 0.0011** | **0.0607 ± 0.0031** |
| NPE + SC | 0.1227 ± 0.0162 | 0.1124 ± 0.0177 | 0.891 ± 0.021 | 25.79 ± 1.53 | 0.119 ± 0.056 | 0.960 ± 0.011 | 0.0573 ± 0.0018 | 0.0863 ± 0.0058 | 0.0604 ± 0.0016 | 0.0553 ± 0.0014 | 0.0648 ± 0.0024 |
| NEB + NPE | 0.1116 ± 0.0011 | 0.0985 ± 0.0014 | 0.897 ± 0.010 | 27.01 ± 0.12 | 0.042 ± 0.001 | 0.952 ± 0.001 | 0.0601 ± 0.0003 | 0.0870 ± 0.0040 | 0.0646 ± 0.0029 | **0.0549 ± 0.0027** | 0.0666 ± 0.0016 |
| NEB + NPE + SC | 0.1128 ± 0.0025 | 0.0989 ± 0.0023 | 0.899 ± 0.011 | 27.04 ± 0.28 | 0.063 ± 0.006 | 0.958 ± 0.009 | 0.0634 ± 0.0008 | 0.0870 ± 0.0047 | 0.0671 ± 0.0045 | 0.0592 ± 0.0003 | 0.0692 ± 0.0013 |
| **PEPA2** | **0.0936 ± 0.0023** | **0.0817 ± 0.0014** | **0.923 ± 0.003** | **28.77 ± 0.11** | 0.026 ± 0.002 | **0.968 ± 0.003** | 0.0570 ± 0.0010 | 0.0829 ± 0.0024 | 0.0592 ± 0.0039 | 0.0599 ± 0.0017 | 0.0648 ± 0.0014 |
| *oracle: NPE on real 0/3/6/8/9* | *0.0730* | *0.0600* | *0.946* | *31.77* | *0.010* | *0.976* | *0.0563* | *0.0852* | *0.0634* | *0.0545* | *0.0649* |

Digit-8 RMSE of the individual runs:

| method | run 1 | run 2 (seed 2) | run 3 (seed 3) |
|---|---|---|---|
| NPE | 0.1015 (no seed) | 0.0901 | 0.1052 |
| NPE + SC | 0.1075 (no seed) | 0.1208 | 0.1398 |
| NEB + NPE | 0.1103 (no seed) | 0.1121 | 0.1124 |
| NEB + NPE + SC | 0.1150 (seed 1) | 0.1102 | 0.1133 |
| PEPA2 | 0.0957 (seed 1) | 0.0911 | 0.0939 |

- Only the posterior stage is re-seeded. The adapted priors and their 2,400 samples are the same in all runs of a method,
  so variation in the prior-adaptation stage is not included in these error bars.
- Runs 2/3 of NPE + SC re-run the original configuration with the current script (λ_max = 0.01, the source prior);
  the original run's exact command was not saved.
- [run_all.sh](run_all.sh) trains run k with `--seed k`. Run 1 of NPE, NPE + SC and NEB + NPE was trained without a
  seed, so re-running the script does not give exactly these run-1 models (GPU training is not bit-reproducible anyway).
- Results: `checkpoints/posterior/<method>_run<k>`, `outputs/eval/<method>_run<k>/evaluation.json`.

The oracle is an upper reference, not a competitor: the same recipe as NPE, but its 12k training θ are real MNIST train
images of 0/3/6/8/9 (≈ 2.4k each, including 2,381 labelled 8s; `sim_data/real_train_images_12k_03689_blur1.npz`).
Training took 2 h 23 min on an RTX 6000 Ada. This run is a development reference and not part of this repository's pipeline.

Metrics (from `utils.evaluate_posterior`, 500 posterior samples per image, samples clipped to [−1, 1]):
- **RMSE**: sqrt of the mean over images of the per-image MSE between the posterior mean and θ (pooled).
  **per-image RMSE**: the mean over images of each image's RMSE. Pooled RMSE is dominated by a few badly reconstructed images.
- **SSIM / PSNR / LPIPS**: between the posterior mean and θ. LPIPS uses AlexNet features (lower is better).
- **Acc. 8**: fraction of posterior samples that an MNIST classifier labels as 8.
- **RMSE 0/3/6/9**: the pooled RMSE on each source digit; **source mean** is their average.

Paper figure (posterior means of the run-1 models on identical observations, target 8 | source 3):
`outputs/figures/side_by_side_digit8_seed10_digit3_seed10.pdf` ([plot_comparison.py](plot_comparison.py)).

## 3. Methods and training details

### 3.1 Shared components

**Posterior network q(θ | x)** (`networks.py`; the same for every method in the table):
- Summary net: 4 × Conv2D 3×3 (64, 64, 128, 128 filters, ReLU, He init, L2 1e-5), each followed by BatchNorm, then
  Flatten → Dense(128).
- Inference net: BayesFlow `InvertibleNetwork`, 784 dims, 12 affine coupling layers, fixed permutations, ActNorm.
  Each coupling subnet has 2 Dense(512, ReLU, L2 1e-4) layers and dropout 0.
- Latent: multivariate Student-t, df = 100, identity scale. Summary loss: BayesFlow "MMD".

**Prior flow p_η(θ)** (`networks.make_prior`, trained by `train_prior.py`, checkpoint `checkpoints/prior/source_0369`):
- Unconditional `InvertibleNetwork`: 784 dims, 12 affine coupling layers, 1 Dense(512) per subnet, dropout 0.15.
- Student-t latent (df 100). Trained on all MNIST train 0/3/6/9 images (blurred once) with lr 1e-3 and batch 32 for
  120 epochs.
- This is the source prior that every prior-adaptation method starts from. The flow's training run predates these
  experiments; its GPU and runtime were not recorded.

**NPE training recipe** (`train_posterior.py`, used by all posterior stages):
- 12,000 training θ; x simulated fresh every batch with the exact camera. 1e-5 Gaussian dequantisation noise on θ.
- Batch 32, so 375 steps per epoch; 100 epochs = 37,500 steps.
- Optimiser: Adam that skips non-finite updates, global grad-norm clip 1.0. Cosine-decay learning rate 1e-4 → 5e-6.

**SC loss** (`amortizers.AmortizedPosteriorSC`; the methods with "SC"):
- Each step takes a batch of 16 unlabelled target observations (the batch changes every 64 steps).
- Draws K = 32 samples θ ~ q(θ|x) per observation (stop-gradient, clipped to [−1, 1]).
- Loss: the mean over x of Var_k[ log p(θ_k) + log p(x|θ_k) − log q(θ_k|x) ].
- Weight λ ramps linearly from 0 at step 8,000 to λ_max at step 15,000. The SC gradient is clipped separately to norm 1e4.

**Compute**:
- All jobs ran on the `portal` slurm partition, 1 GPU each: NVIDIA RTX 6000 Ada Generation (48 GB) or RTX A6000 (48 GB).
- Training jobs got 16 CPUs and 32 GB RAM. Times below are the wall clock of the slurm job, including TF start-up.
- Evaluation of one model (5 digits, ≈ 2,900 test images, 500 samples each) takes 12–21 min.

### 3.2 Per method

| method | stages | training data of the posterior | SC | GPU | time |
|---|---|---|---|---|---|
| **NPE** | NPE on source | 12k source θ (0/3/6/9) | – | RTX 6000 Ada | 48 min |
| **NPE + SC** | NPE + SC, jointly | 12k source θ | λ_max = 0.01, unadapted source prior `prior/source_0369` | RTX 6000 Ada | 9 h 38 min ¹ |
| **NEB + NPE** | (a) pathwise NEB prior adaptation | – | – | RTX A6000 | 17 min |
| | (b) NPE on adapted-prior data | 9,600 source θ + 2,400 θ ~ adapted prior | – | RTX A6000 | 1 h 57 min ² |
| **NEB + NPE + SC** | (a) as NEB + NPE | | | | |
| | (b) NPE + SC, jointly, seed 1 | as NEB + NPE | λ_max = 1e-3, NEB prior `prior/neb` | RTX 6000 Ada | 1 h 03 min |
| **PEPA2** | (0) NPE on source = the NPE row; it is the proposal q_φs | | | | |
| | (a) adaptive mixture-IS NEB prior adaptation | – | – | RTX 6000 Ada | 16 min |
| | (b) NPE + SC, jointly, seed 1 | 9,600 source θ + 2,400 θ ~ PEPA2 prior | λ_max = 1e-3, PEPA2 prior `prior/pepa2` | RTX 6000 Ada | 1 h 04 min |

¹ This run predates the current training script. Its settings are the script defaults at the time (λ_max = 0.01 hard
coded); the exact command was not saved. The long runtime is not explained by the settings alone: the newer SC runs take
about 1 h for the same number of steps.
² A different GPU type and a possibly shared node. The same recipe takes 35–55 min on an RTX 6000 Ada.

Runs 2/3 (all on RTX 6000 Ada): NPE-only runs 35–37 min, runs with SC 1 h 04 min – 1 h 08 min. This includes NPE + SC,
which re-ran in 1 h 04 min, so the 9 h 38 min of its original run is not a property of the method.

NEB + NPE + SC and PEPA2 differ **only** in the prior-adaptation algorithm (and therefore in the 2,400 adapted samples and the
SC prior). Everything else is identical, including the seed and λ.

**Prior adaptation, both NEB variants** (`adapt_prior_neb.py`, `adapt_prior_pepa2.py`):
- Start from the source prior and fine-tune η on the 400 unlabelled 8 observations for 5,000 steps.
- Batch of 16 observations, K = 512 importance samples per observation, Adam lr 1e-5, global grad-norm clip 1.0.
- The objective is −mean_x log p̂_η(x), the Monte-Carlo marginal likelihood with the exact Gaussian likelihood.
- The adapted prior then provides 2,400 samples (clipped to [−1, 1]) that replace 2,400 of the 12k source images.
- **Pathwise NEB**: θ_k ~ p_η, reparameterised through the flow, so the gradient goes through the samples.
- **PEPA2 (adaptive mixture IS)**:
  - Proposal r_α(θ|x) = (1−α) p_η(θ) + α q_φs(θ|x), where q_φs is the frozen source NPE.
  - Stratified sampling: αK samples from q, the rest from p_η. Deterministic-mixture (balance heuristic) weights.
  - Self-normalised score-function gradient: samples and r_α are stop-gradient.
  - α is re-chosen every 250 steps on a batch of 64 observations from the grid {0, 0.125, …, 1}. The rule takes the
    α with maximal ESS; if every ESS < 1.5 it falls back to the α with maximal log p̂.

## 4. Which α did the adaptive step select?

**α = 1 at every one of the 20 adaptation points (all 5,000 steps), always through the log p̂ fallback.**

The ESS never exceeded 1.10 for any α, so it cannot distinguish proposals. In 784 dimensions with σ = 0.05 the likelihood
is so peaked that one sample takes essentially all the weight, whatever the proposal.

Marginal-likelihood estimates on held-out 8s (test images 400–499), by α:

| α | 0 | 0.125 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|---|
| log p̂(x) before adaptation | −7153 | −995 | −884 | −772 | −723 | −684 |
| log p̂(x) after adaptation | −4457 | 168 | 216 | 250 | 271 | 282 |
| ESS after adaptation | 1.00 | 1.03 | 1.07 | 1.12 | 1.08 | 1.08 |

- Every α > 0 puts 100 % of the normalised weight on samples from q (`frac_weight_on_q` = 1.0). Prior samples never
  matter once the posterior is in the mixture.
- Development runs:
  - With likelihood tempering (β₀ = 0.01) the rule picked α = 0 for steps 0–2,750, then 0.125, then α = 1 for the last
    2,000 steps. Tempering broadens the target posterior so the prior "wins" early, and the downstream result was worse
    (RMSE 0.110).
  - Fixed α = 0 (plain score-function NEB) ended at AUROC 0.34, below its starting point.

So in this setting the *adaptive* mixture reduces to **posterior-guided NEB (α = 1)**. The benefit of PEPA2 over pathwise
NEB comes from using the source posterior as the proposal, not from the adaptivity.

## 5. Observations and insights

0. **PEPA2 has the best target mean on every metric except LPIPS, and the smallest run-to-run spread.**
   - RMSE 0.0936 ± 0.0023 vs NPE 0.0989 ± 0.0079; per-image 0.0817 ± 0.0014 vs 0.0852 ± 0.0050; SSIM 0.923 vs 0.909;
     PSNR 28.77 vs 28.49; Acc. 8 0.968 vs 0.960.
   - The gain over NPE is **not statistically significant with 3 runs** (Welch t ≈ 1.1 for RMSE, ≈ 1.6 for SSIM): NPE's
     best run (0.0901) beats PEPA2's worst (0.0957).
   - PEPA2 is 3–5× more stable than NPE (std 0.0023 vs 0.0079 in RMSE, 0.003 vs 0.015 in SSIM).
   - LPIPS: NPE 0.021 ± 0.002 vs PEPA2 0.026 ± 0.002.

1. **The prior-adaptation algorithm is what makes the difference.**
   - NEB + NPE + SC and PEPA2 are identical (same data recipe, SC weight, seeds and training) except for how the prior
     is adapted.
   - NEB + NPE + SC: 0.1128 ± 0.0025. PEPA2: 0.0936 ± 0.0023. The gap is about 8 standard deviations, so this is clear.
   - The broadened pathwise-NEB prior (insight 5) hurts twice: its 2,400 samples are worse NPE training data, and as the SC
     prior it pulls the posterior toward diffuse images. NEB + NPE + SC is also the worst on the source digits (mean 0.0692).
   - Adding SC to NEB does nothing (NEB + NPE 0.1116 ± 0.0011 vs NEB + NPE + SC 0.1128 ± 0.0025).
   - In the figure, NEB + NPE + SC's 8s look noisier and less complete (e.g. the 8th image).

2. **SC needs a good prior.**
   - With the *unadapted* source prior, SC is clearly harmful: NPE + SC 0.1227 ± 0.0162 vs NPE 0.0989 ± 0.0079, with LPIPS
     5× worse (speckle artefacts).
   - With the pathwise-NEB prior, SC has no effect (insight 1).
   - PEPA2 uses SC with its own adapted prior and is the best method; the table does not separate how much of PEPA2's
     result comes from SC and how much from its training data.

Insights 3 and 4 come from development runs.

3. **The SC weight must be small.**
   - λ_max = 0.01 with an adapted prior produced salt-and-pepper artefacts: pepa2→SC RMSE 0.148, NEB→SC 0.181.
     These runs trained on source data only.
   - λ_max = 1e-3 was the best of {1e-4, 1e-3}.
   - The SC loss evaluates log p_η on the posterior's own samples. Where the flow prior assigns high density to
     non-digit images, a strong SC term drives the posterior there.

4. **SC must be trained jointly from the start, not as fine-tuning.**
   - Fine-tuning the trained PEPA2 posterior with SC made it worse even with λ = 0 (0.0951 → 0.105–0.108, at learning
     rate 1e-5 or 1e-6).
   - Within fine-tuning, SC did help relative to its own λ = 0 control (0.1054 → 0.1019).
   - The cause of the fine-tuning damage is unknown. It is not the learning rate, and not ActNorm re-initialisation:
     BayesFlow initialises ActNorm to ones/zeros, which the checkpoint restores.

5. **Two ways of adapting the prior, two different failure modes.**

   | | AUROC, 8 vs 0/3/6/9 under the prior | effect on the prior | NPE trained on its samples |
   |---|---|---|---|
   | pathwise NEB | 0.36 → 0.60 (best ranking) | log-density drops by ≈ 6,500 nats everywhere (source 4,386 → −2,271): the prior got much broader | worse than NPE (0.1103) |
   | PEPA2 | 0.36 → 0.49 | log-density level about unchanged; the 8-vs-source gap closes from 224 to 10 nats | better than NPE |

   A better *ranking* of target images does not give a better posterior. A prior that stays sharp near the data seems to
   matter more.

6. **The source-accuracy cost is mostly the shared data budget, not adaptation.**
   - Every adapted model loses accuracy on the source digits (mean 0.061 → 0.065–0.069), mostly on digit 3
     (0.077 → 0.083–0.097).
   - The oracle shows the same loss: source mean 0.0649, digit 3 0.0852, essentially the same as PEPA2 (0.0648, 0.0829).
     Giving ~20 % of a fixed 12k budget to 8s costs the source digits this much even with perfect 8 data.
   - Keeping all 12k plus the adapted samples did not fix digit 3 for PEPA2 (development run).

7. **Large gap to the oracle on the target.**
   - The oracle reaches 0.073 RMSE, SSIM 0.946, PSNR 31.8 dB and LPIPS 0.010 on 8s.
   - On 3-run means, PEPA2 closes about 20 % of the NPE → oracle gap in RMSE, 38 % in SSIM, 9 % in PSNR and 50 % in
     classifier accuracy.
   - So adaptation gets the digit *identity* largely right (Acc. 8 0.968 vs oracle 0.976), but not the fine stroke detail.
   - The limiting factor looks like the prior flow: even after adaptation it barely separates 8s from the source digits
     (AUROC ≈ 0.5).
   - A stronger or better-regularised prior is the most likely lever for both the prior stage and the SC stage.

## 6. Pending

- Error bars that include the prior-adaptation stage (re-run `adapt_prior_neb.py` / `adapt_prior_pepa2.py` with other seeds).
- Oracle with more seeds (currently a single run).
