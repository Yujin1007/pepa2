import pickle
import tensorflow as tf
from pathlib import Path

from experiments.adversarial.generative_model import get_generative_model
from experiments.adversarial.network_config import get_trainer, get_trainer_no_sc
from src.self_consistency_real.utils import delete_checkpoints


def get_training_data():
    file_path = Path(__file__).parents[0] / "data" / "training_data.pkl"

    if not file_path.exists():
        model = get_generative_model()
        forward_dict = model(1024)

        with open(file_path, "wb") as file:
            pickle.dump(forward_dict, file)

    with open(file_path, "rb") as file:
        forward_dict = pickle.load(file)

    return forward_dict


def train_model(rerun=True):
    tf.config.run_functions_eagerly(True)
    checkpoint_dir = Path(__file__).parents[0] / "checkpoints" / "npe_with_sc"

    train_data = get_training_data()

    trainer = get_trainer(checkpoint_path=checkpoint_dir)
    if rerun or trainer.loss_history.latest == 0:
        delete_checkpoints(checkpoint_dir)
        trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)

    return trainer


def train_model_no_sc(rerun=True):
    tf.config.run_functions_eagerly(False)
    checkpoint_dir = Path(__file__).parents[0] / "checkpoints" / "npe_no_sc"

    train_data = get_training_data()

    trainer = get_trainer_no_sc(checkpoint_path=checkpoint_dir)
    if rerun or trainer.loss_history.latest == 0:
        delete_checkpoints(checkpoint_dir)
        trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)

    return trainer


if __name__ == "__main__":
    train_model(rerun=False)
    train_model_no_sc(rerun=False)
