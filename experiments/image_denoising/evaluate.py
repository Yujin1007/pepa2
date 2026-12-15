"""Evaluate a posterior from train_posterior.py on the fixed test observations: metrics per digit + plots.
-> {save_path}/evaluation.json

Test set: MNIST test images 400+ of digits 0, 3, 6, 9 (source) and 8 (target), x = blur(theta) + 0.05 * noise with
noise seed 0, i.e. the same observations for every model. 500 posterior samples per image.

    python evaluate.py --checkpoint ./checkpoints/posterior/pepa2_run1 --save_path ./outputs/eval/pepa2_run1 --label PEPA2
"""
import argparse
import matplotlib
matplotlib.use("Agg")  # save figures without a display
import tensorflow as tf
from networks import make_posterior
from utils import add_eval_args, run_evaluation

tf.get_logger().addFilter(lambda r: not any(s in r.getMessage() for s in (
    "could not be found in the restored object",
    "is being deleted with unrestored values",
)))

parser = add_eval_args(argparse.ArgumentParser())
parser.add_argument("--label", type=str, default="posterior", help="name in plots / json")
args = parser.parse_args()

prefix = args.label.lower().replace(" + ", "_").replace(" ", "_")
run_evaluation(args, make_posterior(), label=args.label, prefix=prefix)
