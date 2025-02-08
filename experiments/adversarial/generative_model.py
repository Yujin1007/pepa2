import torch
import tensorflow as tf
import numpy as np
import tensorflow_probability as tfp
from torch.distributions.gamma import Gamma
from torch.distributions.normal import Normal
from bayesflow.simulation import GenerativeModel
from .hodgkin_huxley import HodgkinHuxleyTask
from .hodgkin_huxley_2 import HodgkinHuxleyODE


def get_generative_model():
    prior = PriorWithLogProb()
    simulator = SimulatorWithLogProb()

    model = GenerativeModel(
        prior=prior,
        simulator=simulator,
        prior_is_batched=False,
        simulator_is_batched=True,
    )

    return model


class SimulatorWithLogProb:
    def __init__(self):
        self.ode = HodgkinHuxleyODE()

    def __call__(self, theta):
        result = self.ode.solve_ode(theta)
        dist = tfp.distributions.StudentT(df=10, loc=result, scale=1)

        y = np.expand_dims(dist.sample().numpy(), axis=1)

        return y

    def log_prob(self, theta, x):
        g_Na, g_K, g_M, C, E_leak, E_Na, E_K = tf.unstack(theta, axis=-1)
        g_Na = tf.where(g_Na < 0, 1e-3, g_Na)
        g_K = tf.where(g_K < 0, 1e-3, g_K)
        g_M = tf.where(g_M < 0, 1e-3, g_M)
        E_Na = tf.where(E_Na < 0, 1e-3, E_Na)

        y = self.ode.solve_ode(
            tf.stack([g_Na, g_K, g_M, C, E_leak, E_Na, E_K], axis=-1)
        )
        print(y[2])
        dist = tfp.distributions.StudentT(df=10, loc=y, scale=1)

        return tf.reduce_mean(dist.log_prob(x), axis=-1)


class PriorWithLogProb:
    def __call__(self):
        p_1 = tfp.distributions.Gamma(2, 0.07).sample()
        p_2 = tfp.distributions.Gamma(1, 1.2).sample()
        p_3 = tfp.distributions.Gamma(2, 15).sample()
        p_4 = tfp.distributions.Normal(1.05, 0.05).sample()
        p_5 = tfp.distributions.Normal(-65, 5).sample()
        p_6 = tfp.distributions.Gamma(8, 0.2).sample()
        p_7 = tfp.distributions.Normal(-105, 5).sample()

        return tf.stack([p_1, p_2, p_3, p_4, p_5, p_6, p_7], axis=-1)

    def log_prob(self, theta):
        theta = tf.where(theta < 0, 1e-7, theta)

        p_1 = tfp.distributions.Gamma(2, 0.07).log_prob(
            tf.where(theta[..., 0] < 0, 1e-7, theta[..., 0])
        )
        p_2 = tfp.distributions.Gamma(1, 1.2).log_prob(
            tf.where(theta[..., 1] < 0, 1e-7, theta[..., 1])
        )
        p_3 = tfp.distributions.Gamma(2, 15).log_prob(
            tf.where(theta[..., 2] < 0, 1e-7, theta[..., 2])
        )
        p_4 = tfp.distributions.Normal(1.05, 0.05).log_prob(theta[..., 3])
        p_5 = tfp.distributions.Normal(-65, 5).log_prob(theta[..., 4])
        p_6 = tfp.distributions.Gamma(8, 0.2).log_prob(
            tf.where(theta[..., 5] < 0, 1e-7, theta[..., 5])
        )
        p_7 = tfp.distributions.Normal(-105, 5).log_prob(theta[..., 6])

        sum = p_1 + p_2 + p_3 + p_4 + p_5 + p_6 + p_7

        return sum
