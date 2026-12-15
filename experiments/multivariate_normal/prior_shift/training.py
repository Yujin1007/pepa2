"""Building, training and reloading the networks (all in physical coordinates, trained from scratch)."""
import json

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from experiments.multivariate_normal.network_config import get_trainer, get_trainer_no_sc

from .config import BASELINE, BATCH_SIZE, DIM, EPOCHS, LR, N_TARGET, PRIOR_STD
from .data import mix_data, training_data
from .utils import save_json


class FittedPrior:
    """N(eta, PRIOR_STD^2 I) with a vector mean: the prior inside the SC loss."""

    def __init__(self, eta):
        self.distribution = tfp.distributions.Independent(
            tfp.distributions.Normal(loc=np.asarray(eta, dtype=np.float32), scale=np.float32(PRIOR_STD)),
            reinterpreted_batch_ndims=1)

    def log_prob(self, theta):
        return self.distribution.log_prob(theta)


def npe_trainer(path, eta_hat=None):
    """NPE on D_s (eta_hat None) or on D_mix(eta_hat). No SC."""
    data, rng = training_data() if eta_hat is None else mix_data(eta_hat)
    return get_trainer_no_sc(dimension=DIM, rng=rng, checkpoint_path=str(path)), data


def sc_trainer(sc_observations, path, eta_hat=None):
    """NPE + SC: supervised data D_s (eta_hat None) or D_mix(eta_hat); SC on `sc_observations` under
    the source prior N(0, I) (eta_hat None) or the fitted prior N(eta_hat, I).

    get_trainer draws its own SC observations; they are replaced by the given ones and, for a
    fitted prior, so is the SC prior.
    """
    data, rng = training_data() if eta_hat is None else mix_data(eta_hat)
    trainer = get_trainer(dimension=DIM, dataset_size=N_TARGET, dataset_mean=0.0, rng=rng,
                          checkpoint_path=str(path))
    trainer.amortizer.real_data = tf.convert_to_tensor(np.asarray(sc_observations), dtype=tf.float32)
    if eta_hat is not None:
        trainer.amortizer.prior = FittedPrior(eta_hat)
    return trainer, data


def load_or_train(make_trainer, folder, config, epochs=EPOCHS, max_sims=None):
    """Load a finished checkpoint from `folder`, or train into it.

    config.json is written only after training finishes and must match `config`, so a checkpoint
    from an unfinished run, or one trained with a different eta / D_t, is never reused.
    """
    record = folder / "config.json"
    config = json.loads(json.dumps(dict(config, epochs=epochs, max_sims=max_sims)))
    if record.exists() and json.loads(record.read_text()) != config:
        raise RuntimeError(f"{folder} was trained with a different configuration; delete it to retrain")
    folder.mkdir(parents=True, exist_ok=True)
    trainer, data = make_trainer(folder)
    if trainer.loss_history.latest != 0 and not record.exists():
        raise RuntimeError(f"{folder} holds an unfinished training run; wait for it or delete it")
    if trainer.loss_history.latest == 0:
        if max_sims is not None:
            data = {k: None if v is None else v[:max_sims] for k, v in data.items()}
        trainer.train_offline(data, epochs=epochs, lr=LR, batch_size=BATCH_SIZE)
        save_json(record, config)
    return trainer


def baseline(paths, epochs=EPOCHS, max_sims=None):
    """NPE only on D_s: the baseline in every figure and the frozen source posterior q_s of PEPA2."""
    return load_or_train(lambda path: npe_trainer(path), paths.checkpoints / BASELINE,
                         dict(eta_hat=None, mix=False), epochs, max_sims)


def method_network(paths, name, method, d_t, eta_hat, epochs=EPOCHS, max_sims=None):
    """The network of one method: NPE + SC (method.sc) or NPE, on D_s or D_mix(eta_hat)."""
    folder = paths.checkpoints / name
    eta = None if eta_hat is None else np.asarray(eta_hat).tolist()
    if method.sc:
        return load_or_train(lambda path: sc_trainer(d_t, path, eta_hat), folder,
                             dict(eta_hat=eta, sc_observations=np.asarray(d_t).tolist(), mix=eta_hat is not None),
                             epochs, max_sims)
    return load_or_train(lambda path: npe_trainer(path, eta_hat), folder,
                         dict(eta_hat=eta, mix=True), epochs, max_sims)
