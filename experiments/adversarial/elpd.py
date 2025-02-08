from .run import train_model, train_model_no_sc
from .generative_model import get_generative_model
import numpy as np
import tensorflow as tf


def elpd():
    lpd_i = []
    lpd_i_no_sc = []

    model = get_generative_model()
    trainer = train_model(rerun=False)
    trainer_no_sc = train_model_no_sc(rerun=False)
    simulator = trainer.amortizer.simulator

    forward_dict = model(32)
    input_dict = trainer.configurator(forward_dict)
    data = input_dict["summary_conditions"]
    print("created_data")

    posterior = trainer.amortizer.sample(input_dict, 2000)
    print("first posterior_samples")
    lpd_i = np.sum(
        simulator.log_prob(
            tf.convert_to_tensor(posterior),
            tf.convert_to_tensor(data),
        ),
        axis=-1,
    )
    print("computed logliks")

    posterior_no_sc = trainer_no_sc.amortizer.sample(input_dict, 2000)

    lpd_i_no_sc = np.sum(
        simulator.log_prob(
            tf.convert_to_tensor(posterior_no_sc),
            tf.convert_to_tensor(data),
        ),
        axis=-1,
    )

    return lpd_i, lpd_i_no_sc
