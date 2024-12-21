import numpy as np
import tensorflow_probability as tfp
from bayesflow.simulation import GenerativeModel


def get_generative_model(rng=np.random.default_rng()):
    prior = PriorWithLogProb(rng=rng)
    simulator = SimulatorWithLogProb(rng=rng)

    model = GenerativeModel(
        prior=prior,
        simulator=simulator,
        prior_is_batched=False,
        simulator_is_batched=False,
    )

    return model


class SimulatorWithLogProb:
    def __init__(self, rng=np.random.default_rng()):
        self.rng = rng

    def __call__(self, theta):
        y1 = self.rng.normal(loc=theta[0], scale=1)
        y2 = self.rng.normal(loc=theta[1], scale=1)

        x = np.array([y1, y2])

        return x

    def log_prob(self, theta, x):
        dist = tfp.distributions.Independent(
            tfp.distributions.Normal(loc=theta, scale=[1, 1]),
            reinterpreted_batch_ndims=1,
        )

        return dist.log_prob(x)


class PriorWithLogProb:
    def __init__(self, rng=np.random.default_rng()):
        self.rng = rng

    def __call__(self):
        y1 = self.rng.normal(loc=0, scale=1)
        y2 = self.rng.normal(loc=0, scale=1)

        theta = np.array([y1, y2])

        return theta

    def log_prob(self, theta):
        dist = tfp.distributions.Independent(
            tfp.distributions.Normal(loc=[0, 0], scale=[1, 1]),
            reinterpreted_batch_ndims=1,
        )

        return dist.log_prob(theta)
