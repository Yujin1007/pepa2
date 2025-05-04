import matplotlib.pyplot as plt
import tensorflow as tf
from experiments.adversarial.generative_model import (
    PriorWithLogProb,
    SimulatorWithLogProb,
)
import numpy as np


def ppc_ood_data(trainer_no_sc, trainer_sc, nrows=5):
    simulator = SimulatorWithLogProb()

    fig, axarray = plt.subplots(nrows, 2)

    for row_idx in range(nrows):
        prior_draw = tf.random.normal((1, 7), 1, 1).numpy()

        x = simulator(prior_draw)

        # no SC
        posterior = trainer_no_sc.amortizer.sample(
            {"summary_conditions": x}, n_samples=200
        )
        pred = simulator(posterior).numpy()

        axarray[row_idx][0].plot(x[0], color="#012F47", zorder=1)
        axarray[row_idx][0].plot(pred.T, color="#AAAAAA", alpha=0.05, zorder=0)
        axarray[row_idx][0].spines["top"].set_visible(False)

        # with SC
        posterior = trainer_sc.amortizer.sample(
            {"summary_conditions": x}, n_samples=200
        )
        pred = simulator(posterior).numpy()

        axarray[row_idx][1].plot(x[0], color="#012F47", zorder=1)
        axarray[row_idx][1].plot(pred.T, color="#AAAAAA", zorder=0, alpha=0.05)

    return fig
