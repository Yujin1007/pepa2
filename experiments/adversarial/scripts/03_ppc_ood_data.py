import matplotlib.pyplot as plt
import tensorflow as tf
from experiments.adversarial.generative_model import (
    PriorWithLogProb,
    SimulatorWithLogProb,
)
import numpy as np
from experiments.adversarial.paths import BASE_DIR, DATA_DIR, CHECKPOINT_DIR, PLOT_DIR
from experiments.adversarial.network_config import get_trainer, get_trainer_no_sc


def ppc_ood_data(trainer_no_sc, trainer_sc, nrows=5):
    simulator = SimulatorWithLogProb()

    fig, axarray = plt.subplots(nrows, 2, figsize=(8, 8))

    axarray[0][0].set_title("NPE only")
    axarray[0][1].set_title("NPE+SC")

    for row_idx in range(nrows):
        prior_draw = tf.random.normal((1, 7), -2, 1).numpy()

        y = simulator(prior_draw)
        x = np.linspace(0, 60, len(y[0]))

        # no SC
        posterior = trainer_no_sc.amortizer.sample(
            {"summary_conditions": y}, n_samples=200
        )
        pred = simulator(posterior).numpy()

        axarray[row_idx][0].plot(x, y[0], color="#012F47", zorder=1)
        axarray[row_idx][0].plot(x, pred.T, color="#AAAAAA", alpha=0.05, zorder=0)

        axarray[row_idx][0].spines["top"].set_visible(False)
        axarray[row_idx][0].spines["right"].set_visible(False)

        # with SC
        posterior = trainer_sc.amortizer.sample(
            {"summary_conditions": y}, n_samples=200
        )
        pred = simulator(posterior).numpy()

        axarray[row_idx][1].plot(x, y[0], color="#012F47", zorder=1)
        axarray[row_idx][1].plot(x, pred.T, color="#AAAAAA", zorder=0, alpha=0.05)
        axarray[row_idx][1].spines["top"].set_visible(False)
        axarray[row_idx][1].spines["right"].set_visible(False)

    fig.supxlabel("time [s]")
    fig.supylabel("membrane potential [V]")

    fig.tight_layout()

    return fig


if __name__ == "__main__":
    trainer_no_sc = get_trainer_no_sc(checkpoint_path=CHECKPOINT_DIR / "no_sc")
    trainer_sc = get_trainer(checkpoint_path=CHECKPOINT_DIR / "sc")
    
    fig = ppc_ood_data(trainer_no_sc, trainer_sc)
    fig.savefig(PLOT_DIR / "03_ood_data.pdf")
