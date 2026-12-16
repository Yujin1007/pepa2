"""Command line for the shift-size ablation. See README.md."""
import argparse
from pathlib import Path

from . import sweep


def main():
    parser = argparse.ArgumentParser(prog="python -m experiments.multivariate_normal.shift_size")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="train, evaluate and tabulate every method for each mu_t")
    run.add_argument("mu_t", nargs="*", type=float, default=list(sweep.SHIFTS),
                     help=f"target prior means (default: {' '.join(map(str, sweep.SHIFTS))})")
    run.add_argument("--sequential", action="store_true", help="one mu_t at a time instead of in parallel")
    run.add_argument("--smoke-test", action="store_true", help="tiny runs in a temporary folder")

    tables = commands.add_parser("tables", help="print and save the LaTeX table of each finished mu_t")
    tables.add_argument("mu_t", nargs="*", type=float, default=list(sweep.SHIFTS))

    # Internal: one mu_t in a fresh process (MU_T must be set before the experiment modules load).
    worker = commands.add_parser("worker")
    worker.add_argument("mu_t", type=float)
    worker.add_argument("--smoke-test", metavar="FOLDER")

    args = parser.parse_args()
    if args.command == "run":
        if args.smoke_test:
            sweep.smoke_test(args.mu_t if args.mu_t != list(sweep.SHIFTS) else (2, 5))
        else:
            sweep.run(args.mu_t, parallel=not args.sequential)
    elif args.command == "tables":
        print(sweep.tables(args.mu_t))
    elif args.smoke_test:
        paths = sweep.config.Paths.under(Path(args.smoke_test) / f"mu_{args.mu_t:g}")
        sweep.worker(args.mu_t, paths, epochs=1, max_sims=64, steps=20, k=64)
    else:
        sweep.worker(args.mu_t)


if __name__ == "__main__":
    main()
