import torch
import tensorflow as tf
import numpy as np
from torch.distributions.gamma import Gamma
from torch.distributions.normal import Normal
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

        return simulator(torch.tensor(theta)).cpu().numpy()

    def log_prob(self, theta, x):
        def process_last_dim(theta, x):
            theta = theta.numpy()
            x = x.numpy()
            dist = self.task.get_loglikelihood_fn()(torch.from_numpy(theta))

            return dist.log_prob(torch.from_numpy(x)).cpu().numpy().item()

        if type(theta) is np.ndarray:
            theta = torch.tensor(theta)

        if type(x) is np.ndarray:
            x = torch.tensor(x)

        output_shape = tuple(x.shape[:-1])
        result = np.empty(output_shape)

        for idx in np.ndindex(output_shape):
            result[idx] = process_last_dim(theta[idx], x[idx])

        return result


class PriorWithLogProb:
    def __init__(self):
        self.task = HudgkinHuxleyTask()

    def __call__(self):
        p_1 = Gamma(2, 0.07).sample()
        p_2 = Gamma(1, 1.2).sample()
        p_3 = Gamma(2, 15).sample()
        p_4 = Normal(1.05, 0.05).sample()
        p_5 = Normal(-65, 5).sample()
        p_6 = Gamma(8, 0.2).sample()
        p_7 = Normal(-105, 5).sample()

        return (
            torch.stack([p_1, p_2, p_3, p_4, p_5, p_6, p_7]).numpy().astype(np.float32)
        )

    def log_prob(self, theta):
        if type(theta) is list:
            theta = torch.tensor(theta)

        if type(theta) is np.ndarray:
            theta = torch.from_numpy(theta)

        theta = theta.numpy()
        theta = torch.from_numpy(theta)
        theta = torch.clamp(
            theta,
            min=torch.Tensor(
                [0.001, 0.001, 0.001, -torch.inf, -torch.inf, 0, -torch.inf]
            ),
            max=torch.Tensor([torch.inf] * 7),
        )

        print(theta)

        p_1 = Gamma(2, 0.07).log_prob(theta[..., 0])
        p_2 = Gamma(1, 1.2).log_prob(theta[..., 1])
        p_3 = Gamma(2, 15).log_prob(theta[..., 2])
        p_4 = Normal(1.05, 0.05).log_prob(theta[..., 3])
        p_5 = Normal(-65, 5).log_prob(theta[..., 4])
        p_6 = Gamma(8, 0.2).log_prob(theta[..., 5])
        p_7 = Normal(-105, 5).log_prob(theta[..., 6])

        sum = p_1 + p_2 + p_3 + p_4 + p_5 + p_6 + p_7

        return sum.numpy().astype(np.float32)
