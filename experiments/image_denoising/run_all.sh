#!/usr/bin/env bash
# Full pipeline of the main comparison (NPE, NPE + SC, NEB + NPE, NEB + NPE + SC, PEPA2), as slurm jobs with
# dependencies. Every step is one python command; see README.md for what each does and how to run it without slurm.
#
#   bash run_all.sh                # everything, runs 1-3 of every method
#   RUNS="1" bash run_all.sh       # a single run per method
#
# Steps that already have their output (checkpoint folder / data file) are skipped, so the script can be re-run to
# fill in missing parts. Adapt SB (account, partition, resources), CUDNN_LIB and ENV (environment setup) to your cluster.
set -e
cd "$(dirname "$0")"
RUNS=${RUNS:-"1 2 3"}
SB=${SB:-"sbatch --parsable --account=portal --partition=portal --qos=normal --gres=gpu:1 --mem=32G --cpus-per-task=16"}
CUDNN_LIB=${CUDNN_LIB:-/home/yk826/projects/self-consistency-real/.tf_cudnn8/nvidia/cudnn/lib}  # cuDNN 8 for TF 2.15
ENV=${ENV:-'source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate sc-mnist && export LD_LIBRARY_PATH='"$CUDNN_LIB"':$LD_LIBRARY_PATH'}
mkdir -p slurm_logs

# submit NAME TIME DEPENDENCY_JOB_IDS COMMAND  -> prints the job id (empty if skipped)
submit() {
  local name=$1 time=$2 deps=$3 cmd=$4 dep=""
  deps=$(echo $deps | xargs | tr ' ' ':')
  [ -n "$deps" ] && dep="--dependency=afterok:$deps"
  $SB --job-name=$name --time=$time --output=slurm_logs/%x-%j.out $dep --wrap "bash -c '$ENV && $cmd'"
}
exists() { [ -e "$1" ]; }

# ---- 1. data, source prior, evaluation classifier
J_DATA=""; exists sim_data/source_0369_12k.npz || J_DATA=$(submit make_source_data 00:30:00 "" "python make_source_data.py")
J_PRIOR=""; exists checkpoints/prior/source_0369 || J_PRIOR=$(submit train_prior 12:00:00 "" "python train_prior.py --save ./checkpoints/prior/source_0369")
J_CLF=""; exists checkpoints/mnist_classifier.keras || J_CLF=$(submit train_classifier 01:00:00 "" "python utils.py")

# ---- 2. posterior training + evaluation:  post METHOD RUN DEPS TRAIN_ARGS
declare -A J_POST
post() {
  local m=$1 k=$2 deps=$3 args=$4 jt="" ck=./checkpoints/posterior/${1}_run${2}
  exists $ck || jt=$(submit ${m}_run$k 12:00:00 "$deps" "python train_posterior.py $args --seed $k --save $ck")
  J_POST[${m}_run$k]=$jt
  exists outputs/eval/${m}_run$k/evaluation.json || \
    submit eval_${m}_run$k 04:00:00 "$jt $J_CLF" "python evaluate.py --checkpoint $ck --save_path ./outputs/eval/${m}_run$k --label ${m}_run$k" >/dev/null
}
for k in $RUNS; do
  post npe $k "$J_DATA" "--train_data ./sim_data/source_0369_12k.npz"
  post npe_sc $k "$J_DATA $J_PRIOR" "--train_data ./sim_data/source_0369_12k.npz --sc_prior ./checkpoints/prior/source_0369 --sc_lambda 0.01"
done

# ---- 3. prior adaptation (PEPA2 uses the source NPE of run 1 as its proposal q_phi_s)
J_NEB=""; exists checkpoints/prior/neb || J_NEB=$(submit adapt_prior_neb 06:00:00 "$J_DATA $J_PRIOR" \
  "python adapt_prior_neb.py --save_prior ./checkpoints/prior/neb --out ./sim_data/neb_train_12k.npz")
J_PEPA2=""; exists checkpoints/prior/pepa2 || J_PEPA2=$(submit adapt_prior_pepa2 06:00:00 "$J_DATA $J_PRIOR ${J_POST[npe_run1]}" \
  "python adapt_prior_pepa2.py --posterior ./checkpoints/posterior/npe_run1 --save_prior ./checkpoints/prior/pepa2 --out ./sim_data/pepa2_train_12k.npz")

# ---- 4. posterior stage of the adapted methods
for k in $RUNS; do
  post neb_npe $k "$J_NEB" "--train_data ./sim_data/neb_train_12k.npz"
  post neb_npe_sc $k "$J_NEB" "--train_data ./sim_data/neb_train_12k.npz --sc_prior ./checkpoints/prior/neb --sc_lambda 1e-3"
  post pepa2 $k "$J_PEPA2" "--train_data ./sim_data/pepa2_train_12k.npz --sc_prior ./checkpoints/prior/pepa2 --sc_lambda 1e-3"
done

# ---- 5. figure (run 1 of every method)
deps=""; for m in npe npe_sc neb_npe neb_npe_sc pepa2; do deps="$deps ${J_POST[${m}_run1]}"; done
exists outputs/figures/side_by_side_digit8_seed10_digit3_seed10.pdf || \
  submit plot_comparison 01:00:00 "$deps" "python plot_comparison.py --run 1" >/dev/null
echo "submitted; watch with: squeue -u \$USER"
