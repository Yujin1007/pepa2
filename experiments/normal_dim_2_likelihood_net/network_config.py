import bayesflow as bf
from bayesflow.trainers import Trainer
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from scipy.stats import multivariate_normal

from experiments.normal_dim_2_likelihood_net import generative_model
from .generative_model import get_generative_model
from src.self_consistency_real.amortizers import AmortizedPosteriorLikelihoodSC
from bayesflow.amortizers import (
    AmortizedPosterior,
    AmortizedLikelihood,
    AmortizedPosteriorLikelihood,
)


def get_inference_network():
    network = bf.networks.InvertibleNetwork(
        num_params=2,
        num_coupling_layers=5,
        coupling_design="interleaved",
        permutation="learnable",
    )

    return network


def get_likelihood_network():
    network = bf.networks.InvertibleNetwork(
        num_params=2,
        num_coupling_layers=5,
        coupling_design="spline",
        coupling_settings={
            "dense_args": dict(units=128),
            "kernel_regularizer": tf.keras.regularizers.l2(1e-4),
        },
    )

    return network


def configurator(forward_dict):
    input_dict = {}
    posterior_inputs = {}
    likelihood_inputs = {}

    posterior_inputs["parameters"] = forward_dict["prior_draws"].astype(np.float32)
    posterior_inputs["direct_conditions"] = forward_dict["sim_data"].astype(np.float32)

    likelihood_inputs["conditions"] = forward_dict["prior_draws"].astype(np.float32)
    likelihood_inputs["observables"] = forward_dict["sim_data"].astype(np.float32)

    input_dict["posterior_inputs"] = posterior_inputs
    input_dict["likelihood_inputs"] = likelihood_inputs

    return input_dict


def get_amortized_likelihood():
    network = get_likelihood_network()
    amortizer = AmortizedLikelihood(
        network,
        latent_dist=tfp.distributions.MultivariateStudentTLinearOperator(
            df=50, loc=[0.0] * 2, scale=tf.linalg.LinearOperatorDiag([1.0] * 2)
        ),
    )

    return amortizer


def get_amortized_posterior():
    network = get_inference_network()
    amortizer = AmortizedPosterior(network)

    return amortizer


def get_amortizer(
    rng=np.random.default_rng(),
):
    model = get_generative_model(rng=rng)
    prior = model.prior.prior

    real_data = multivariate_normal([2.5, 2.5]).rvs(size=32, random_state=rng)

    amortizer = AmortizedPosteriorLikelihoodSC(
        prior=prior,
        real_data=real_data,
        amortized_posterior=get_amortized_posterior(),
        amortized_likelihood=get_amortized_likelihood(),
    )

    return amortizer


def get_trainer(rng=np.random.default_rng(), **kwargs):
    amortizer = get_amortizer(rng=rng)

    trainer = bf.trainers.Trainer(
        amortizer=amortizer,
        generative_model=get_generative_model(rng=rng),
        configurator=configurator,
        **kwargs,
    )

    return trainer


def get_trainer_no_sc(rng=np.random.default_rng(), **kwargs):
    amortizer = AmortizedPosteriorLikelihood(
        amortized_posterior=get_amortized_posterior(),
        amortized_likelihood=get_amortized_likelihood(),
    )

    trainer = bf.trainers.Trainer(
        amortizer=amortizer,
        generative_model=get_generative_model(rng=rng),
        configurator=configurator,
        **kwargs,
    )

    return trainer
