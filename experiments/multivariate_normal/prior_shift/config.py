"""Experiment constants, the method registry and the on-disk layout."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- problem
DIM = 10
PRIOR_STD = 1.0  # source prior p_s = N(0, PRIOR_STD^2 I); fitted priors share this SD
NOISE_STD = 1.0  # likelihood p(x | theta) = N(theta, NOISE_STD^2 I)
MU_T = 10.0  # mean of the TRUE target prior N(MU_T 1, I)

# ---------------------------------------------------------------- data
N_SOURCE = 1024  # supervised simulation budget (D_s, or D_mix of the same size)
N_TARGET = 32  # unlabeled target observations D_t
N_HELDOUT = 32  # held-out target observations for evaluation
N_DRAWS = 2000  # posterior draws per observation
OBSERVED_MEANS = (0, 5, 10, 15, 20, 30, 50)  # evaluation grid, one figure panel each
MIX_SOURCE_FRACTION = 0.8  # D_mix: 80 % source pairs, 20 % fitted-prior simulations
N_MIX_SOURCE = int(round(MIX_SOURCE_FRACTION * N_SOURCE))  # 819
N_MIX_FITTED = N_SOURCE - N_MIX_SOURCE  # 205

# ---------------------------------------------------------------- training
EPOCHS, LR, BATCH_SIZE = 100, 0.0005, 32

# ---------------------------------------------------------------- methods
BASELINE = "npe"
BASELINE_LABEL = "NPE only"
BASELINE_COLOR = "#b33b4b"


@dataclass(frozen=True)
class Method:
    label: str
    approach: str | None  # prior-fit approach (see prior_fit.py); None = no fitted prior
    sc: bool  # trained with the self-consistency loss on D_t
    color: str  # contour colour
    marker_color: str  # posterior-mean marker colour


METHODS = {
    "sc": Method("NPE + SC", None, True, "#219653", "#0f5c32"),
    "neb": Method("NEB + NPE", "B", False, "#8e44ad", "#5b2370"),
    "both": Method("NEB + NPE + SC", "B", True, "#2a63bb", "navy"),
    "pepa2": Method("PEPA2", "C", True, "#e67e22", "#9c4f0b"),
    "oracle": Method("Oracle-NEB + NPE + SC", "A", True, "#00a0a0", "#006d6d"),
}


# ---------------------------------------------------------------- layout
@dataclass(frozen=True)
class Paths:
    """Where checkpoints and results live. Redirected to a temporary folder by the smoke test.

    checkpoints/<method>/       trained networks (+ config.json once training finished)
    checkpoints/npe/            the NPE-only baseline, also the frozen q_s of PEPA2
    checkpoints/prior_fits/     fitted target priors, <approach>.json
    results/figures/<method>.pdf
    results/metrics/<method>.json
    results/draws/<method>.npz  posterior draws behind each figure (re-plot without TensorFlow)
    results/summary.{md,json}
    """

    checkpoints: Path = ROOT / "checkpoints"
    results: Path = ROOT / "results"

    @classmethod
    def under(cls, folder):
        folder = Path(folder)
        return cls(checkpoints=folder / "checkpoints", results=folder / "results")

    @property
    def prior_fits(self):
        return self.checkpoints / "prior_fits"

    @property
    def figures(self):
        return self.results / "figures"

    @property
    def metrics(self):
        return self.results / "metrics"

    @property
    def draws(self):
        return self.results / "draws"

    def figure(self, method):
        return self.figures / f"{method}.pdf"

    def metrics_file(self, method):
        return self.metrics / f"{method}.json"

    def draws_file(self, method):
        return self.draws / f"{method}.npz"
