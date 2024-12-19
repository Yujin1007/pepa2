import numpy as np
from pathlib import Path
from src.self_consistency_real.utils import delete_checkpoints
from experiments.normal_dim_2.generative_model import get_generative_model
from experiments.normal_dim_2.network_config import get_trainer


def train_model(rng=np.random.default_rng(), rerun=True):
    checkpoint_dir = Path(__file__).parent / "checkpoints"

    generative_model = get_generative_model(rng=rng)
    train_data = generative_model(1024)

    trainer = get_trainer(rng=rng, checkpoint_path=checkpoint_dir)
    if rerun or trainer.loss_history.latest == 0:
        delete_checkpoints(checkpoint_dir)
        trainer.train_offline(train_data, epochs=50, lr=0.0005, batch_size=32)

    return trainer


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    model = train_model(rng=rng, rerun=True)
