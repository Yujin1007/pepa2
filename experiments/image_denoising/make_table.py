"""Main results table: mean ± std over the runs of every method, from outputs/eval/<method>_run<k>/evaluation.json.

    python make_table.py                 # prints the markdown table (runs 1, 2, 3)
"""
import argparse
import json
import os
import numpy as np

METHODS = [("NPE", "npe"), ("NPE + SC", "npe_sc"), ("NEB + NPE", "neb_npe"), ("NEB + NPE + SC", "neb_npe_sc"),
           ("PEPA2", "pepa2")]
TARGET = [("RMSE", "rmse", 4), ("per-image RMSE", "rmse_per_image_mean", 4), ("SSIM", "ssim_mean", 3),
          ("PSNR", "psnr_mean", 2), ("LPIPS", "lpips_mean", 3), ("Acc. 8", "clf_acc_samples", 3)]
SOURCE = (0, 3, 6, 9)

parser = argparse.ArgumentParser()
parser.add_argument("--eval_dir", default="./outputs/eval")
parser.add_argument("--runs", default="1,2,3")
parser.add_argument("--target_digit", default="8")
args = parser.parse_args()

header = [n for n, _, _ in TARGET] + [f"RMSE {d}" for d in SOURCE] + ["source mean"]
print("| method | " + " | ".join(header) + " |")
print("|---|" + "---|" * len(header))
for label, name in METHODS:
    rows = []
    for k in args.runs.split(","):
        f = os.path.join(args.eval_dir, f"{name}_run{k}", "evaluation.json")
        if not os.path.exists(f):
            continue
        pd = json.load(open(f))["per_digit"]
        src = [pd[str(d)]["rmse"] for d in SOURCE]
        rows.append([pd[args.target_digit][key] for _, key, _ in TARGET] + src + [np.mean(src)])
    if not rows:
        print(f"| {label} | " + " | ".join("–" for _ in header) + " |")
        continue
    r = np.array(rows)
    sd = r.std(0, ddof=1) if len(r) > 1 else np.full(r.shape[1], np.nan)
    digits = [p for _, _, p in TARGET] + [4] * (len(SOURCE) + 1)
    print(f"| {label} (n={len(r)}) | " + " | ".join(f"{m:.{p}f} ± {s:.{p}f}" for m, s, p in zip(r.mean(0), sd, digits)) + " |")
