"""Approach A of prior_fit.py: fit eta of N(eta, I) by maximising NEB's ELBO with the exact posterior.

The recognition conditional is the exact current posterior N((x + eta) / 2, I / 2), so the ELBO is
tight at every step. Optimiser: full batch (D_t repeated 16 times), SGD with lr 0.2 for 1000 steps,
eta_hat = mean of the iterates over the last 200 steps. The closed-form MLE is used only as a
convergence check.
"""
import math

import numpy as np
import torch
from torch.distributions import MultivariateNormal

from .config import DIM, NOISE_STD, PRIOR_STD

# Vendored unchanged computations from https://github.com/MaximeVandegar/NEB:
# inference/neb/elbo.py (blob 995e53440c6736f49ac900ead92acd4c44764d4e),
# ElboEstimator.compute_estimator, and utils/noise_distribution.py.
# Imports and comments consolidated; infer() replaced by Gaussian-specific EM.
# MIT License
# Copyright (c) 2022 Maxime Vandegar
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
class GaussianDistribution:
    @staticmethod
    def sample(size, dim=2):
        means = torch.zeros(size, dim)
        cov = torch.eye(dim)
        m = MultivariateNormal(means, cov)
        return m.sample()

    @staticmethod
    def log_pdf(z):
        return -.5 * (torch.log(torch.tensor([math.pi * 2], device=z.device)) + z ** 2).sum(1)


class ElboEstimator:
    @staticmethod
    def compute_estimator(minibatch, device, source_data_dim, prior_network,
                          recognition_network, log_likelihood_fct):
        z = GaussianDistribution.sample(minibatch.shape[0], dim=source_data_dim).to(device)
        x, log_jacobian = recognition_network.forward_and_compute_log_jacobian(z, minibatch.to(device))
        log_posterior = GaussianDistribution.log_pdf(z) - log_jacobian
        log_y_likelihood = log_likelihood_fct(minibatch.to(device), x)
        log_prior, _ = prior_network.compute_ll(x)
        kl_divergence = log_posterior - log_prior
        elbo = (log_y_likelihood - kl_divergence).sum()
        return elbo
# End of vendored NEB code.


class EBPrior(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = torch.nn.Parameter(torch.zeros(DIM))

    def compute_ll(self, theta):
        return torch.distributions.Normal(self.mean, PRIOR_STD).log_prob(theta).sum(-1), None


class EBRecognition:
    """Exact posterior of the Gaussian model under the current prior."""

    def __init__(self, prior):
        self.prior = prior

    def forward_and_compute_log_jacobian(self, z, x):
        weight = PRIOR_STD ** 2 / (PRIOR_STD ** 2 + NOISE_STD ** 2)
        variance = weight * NOISE_STD ** 2
        mean = weight * x + (1 - weight) * self.prior.mean.detach()
        return mean + math.sqrt(variance) * z, z.new_full((len(z),), .5 * DIM * math.log(variance))


def estimate_prior(observations, seed):
    """Only observations are supplied; no target mean or latent target theta."""
    torch.manual_seed(seed)
    prior = EBPrior()
    recognition = EBRecognition(prior)
    batch = torch.as_tensor(observations, dtype=torch.float32).repeat(16, 1)
    optimizer = torch.optim.SGD(prior.parameters(), lr=.2)
    tail = []

    def log_likelihood(x, theta):
        return torch.distributions.Normal(theta, NOISE_STD).log_prob(x).sum(-1)

    for step in range(1000):
        optimizer.zero_grad()
        loss = -ElboEstimator.compute_estimator(batch, batch.device, DIM, prior,
                                                recognition, log_likelihood) / len(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("NEB ELBO is nonfinite")
        loss.backward()
        optimizer.step()
        if step >= 800:
            tail.append(prior.mean.detach().numpy().copy())
    estimate = np.mean(tail, axis=0)
    mle_error = float(np.max(np.abs(estimate - observations.mean(0))))
    if mle_error > .1:
        raise RuntimeError(f"NEB estimate failed convergence check: max MLE difference {mle_error}")
    return estimate, mle_error
