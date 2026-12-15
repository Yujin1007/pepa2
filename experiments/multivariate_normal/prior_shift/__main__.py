"""Command line for the prior_shift experiment. Run from the repository root:

    uv run python -m experiments.multivariate_normal.prior_shift run [METHOD ...]
    uv run python -m experiments.multivariate_normal.prior_shift run pepa2 --smoke-test
    uv run python -m experiments.multivariate_normal.prior_shift fit-priors
    uv run python -m experiments.multivariate_normal.prior_shift plot [METHOD ...]
    uv run python -m experiments.multivariate_normal.prior_shift summary

METHOD is one of sc, neb, both, pepa2, oracle; with none given, every method is used.
"""
import argparse

from .config import METHODS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="train (or reload), evaluate and plot methods, then summarise")
    run.add_argument("methods", nargs="*", metavar="METHOD")
    run.add_argument("--smoke-test", action="store_true",
                     help="tiny run in a temporary folder; touches no checkpoints or results")

    plot = commands.add_parser("plot", help="redraw figures from saved draws (no training, no TensorFlow)")
    plot.add_argument("methods", nargs="*", metavar="METHOD")

    commands.add_parser("fit-priors", help="fit (or reload) target priors A, B and C and compare them")
    commands.add_parser("summary", help="tabulate every finished method into results/summary.{md,json}")

    args = parser.parse_args(argv)
    methods = getattr(args, "methods", None) or list(METHODS)
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        parser.error(f"unknown method(s) {', '.join(unknown)}; choose from {', '.join(METHODS)}")

    from . import pipeline

    if args.command == "run" and args.smoke_test:
        pipeline.smoke_test(methods)
    elif args.command == "run":
        for name in methods:
            pipeline.run(name)
        pipeline.summarize()
    elif args.command == "plot":
        for name in methods:
            pipeline.replot(name)
    elif args.command == "fit-priors":
        from . import prior_fit
        prior_fit.fit_all()
    else:
        pipeline.summarize()


if __name__ == "__main__":
    main()
