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

    forward_dict = model(30)
    input_dict = trainer.configurator(forward_dict)
    data = input_dict["summary_conditions"][:, :, 0, :]
    print("created_data")

    posterior = np.stack([trainer.amortizer.sample(input_dict, 1) for _ in range(1000)])
    print("first posterior_samples")
    posterior_samples = np.swapaxes(posterior, 0, 1)[:, :, 0, :]
    lpd_i = np.sum(
        simulator.log_prob(
            tf.convert_to_tensor(posterior_samples),
            tf.convert_to_tensor(data),
        ),
        axis=-1,
    )
    print("computed logliks")

    posterior_no_sc = np.stack(
        [trainer_no_sc.amortizer.sample(input_dict, 1) for _ in range(1000)]
    )
    print("second posterior_samples")
    posterior_samples_no_sc = np.swapaxes(posterior_no_sc, 0, 1)[:, :, 0, :]
    lpd_i_no_sc = np.sum(
        simulator.log_prob(
            tf.convert_to_tensor(posterior_samples_no_sc),
            tf.convert_to_tensor(data),
        ),
        axis=-1,
    )

    return lpd_i, lpd_i_no_sc
