from __future__ import annotations

import numpy as np
import tensorflow_probability as tfp
from bayesflow.simulation import GenerativeModel


def get_generative_model(
    prior: PriorWithLogProb | None = None,
    simulator: SimulatorWithLogProb | None = None,
    rng=np.random.default_rng(),
):
    if prior is None:
        prior = PriorWithLogProb(rng=rng)
    if simulator is None:
        simulator = SimulatorWithLogProb(rng=rng)

    model = GenerativeModel(
        prior=prior,
        simulator=simulator,
        prior_is_batched=False,
        simulator_is_batched=False,
    )

    return model


class SimulatorWithLogProb:
    def __init__(self, scale=1, rng=np.random.default_rng()):
        self.scale = scale
        self.rng = rng

    def __call__(self, theta):
        y1 = self.rng.normal(loc=theta[0], scale=self.scale)
        y2 = self.rng.normal(loc=theta[1], scale=self.scale)

        x = np.array([y1, y2])

        return x

    def log_prob(self, theta, x):
        dist = tfp.distributions.Independent(
            tfp.distributions.Normal(loc=theta, scale=[self.scale, self.scale]),
            reinterpreted_batch_ndims=1,
        )

        return dist.log_prob(x)


class PriorWithLogProb:
    def __init__(self, loc=0, scale=1, rng=np.random.default_rng()):
        self.loc = loc
        self.scale = scale
        self.rng = rng

    def __call__(self):
        y1 = self.rng.normal(loc=self.loc, scale=self.scale)
        y2 = self.rng.normal(loc=self.loc, scale=self.scale)

        theta = np.array([y1, y2])

        return theta

    def log_prob(self, theta):
        dist = tfp.distributions.Independent(
            tfp.distributions.Normal(
                loc=[self.loc, self.loc], scale=[self.scale, self.scale]
            ),
            reinterpreted_batch_ndims=1,
        )

        return dist.log_prob(theta)
