import torch
from bayesflow.simulation import GenerativeModel

from .hudgkin_huxley import HudgkinHuxleyTask


def get_generative_model():
    prior = PriorWithLogProb()
    simulator = SimulatorWithLogProb()

    model = GenerativeModel(
        prior=prior,
        simulator=simulator,
        prior_is_batched=False,
        simulator_is_batched=False,
    )

    return model


class SimulatorWithLogProb:
    def __init__(self):
        self.task = HudgkinHuxleyTask()

    def __call__(self, theta):
        simulator = self.task.get_simulator()

        return simulator(torch.tensor(theta)).cpu().numpy()[0]

    def log_prob(self, theta, x):
        dist = self.task.get_loglikelihood_fn()(torch.tensor(theta))

        return dist.log_prob(torch.tensor(x)).cpu().numpy().item()


class PriorWithLogProb:
    def __init__(self):
        self.task = HudgkinHuxleyTask()

    def __call__(self):
        dist = self.task.get_prior()

        return dist.sample().cpu().numpy()

    def log_prob(self, theta):
        dist = self.task.get_prior()

        return dist.log_prob(torch.tensor(theta)).cpu().numpy()
