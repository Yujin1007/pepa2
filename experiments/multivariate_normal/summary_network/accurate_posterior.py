import logging
from pathlib import Path

from bayesflow.amortizers import AmortizedLikelihood, AmortizedPosteriorLikelihood
import numpy as np
from cmdstanpy import CmdStanModel
from scipy.stats import multivariate_normal
from bayesflow.trainers import Trainer
from bayesflow.computational_utilities import maximum_mean_discrepancy
from experiments.multivariate_normal.accurate_posterior import analytic_posterior
from src.self_consistency_real.amortizers.amortized_posterior_likelihood_sc import (
    AmortizedPosteriorLikelihoodSC,
)
