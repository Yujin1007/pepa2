import bayesflow as bf
import numpy as np
from scipy.stats import multivariate_normal
from .generative_model import get_generative_model
from src.self_consistency_real.amortizers import AmortizedPosteriorSC
from bayesflow.amortizers import AmortizedPosterior


def get_inference_network():
    network = bf.networks.InvertibleNetwork(
        num_params=2,
        num_coupling_layers=5,
        coupling_design="interleaved",
        permutation="learnable",
    )

    return network


def configurator(forward_dict):
    input_dict = {}

    input_dict["parameters"] = forward_dict["prior_draws"].astype(np.float32)
    input_dict["direct_conditions"] = forward_dict["sim_data"].astype(np.float32)

    return input_dict


def get_amortizer(
    rng=np.random.default_rng(),
):
    model = get_generative_model(rng=rng)
    inference_net = get_inference_network()

    simulator = model.simulator.simulator
    prior = model.prior.prior

    real_data = multivariate_normal([2.5, 2.5]).rvs(size=32, random_state=rng)

    amortizer = AmortizedPosteriorSC(
        prior=prior,
        simulator=simulator,
        real_data=real_data,
        inference_net=inference_net,
    )

    return amortizer


def get_trainer(rng=np.random.default_rng(), **kwargs):
    generative_model = get_generative_model(rng=rng)
    amortizer = get_amortizer(rng=rng)

    trainer = bf.trainers.Trainer(
        amortizer=amortizer,
        generative_model=generative_model,
        configurator=configurator,
        **kwargs,
    )

    return trainer


def get_trainer_no_sc(rng=np.random.default_rng(), **kwargs):
    generative_model = get_generative_model(rng=rng)
    inference_net = get_inference_network()

    amortizer = AmortizedPosterior(inference_net=inference_net)

    trainer = bf.trainers.Trainer(
        amortizer=amortizer,
        generative_model=generative_model,
        configurator=configurator,
        **kwargs,
    )

    return trainer
