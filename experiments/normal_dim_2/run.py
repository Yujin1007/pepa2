import numpy as np

from experiments.normal_dim_2.generative_model import get_generative_model
from experiments.normal_dim_2.network_config import get_trainer


def train_model(rng=np.random.default_rng):
    trainer = get_trainer(rng=rng)
    generative_model = get_generative_model(rng=rng)
    train_data = generative_model(1024)

    trainer.train_offline(train_data, epochs=50, lr=0.0005, batch_size=32)

    return trainer


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    model = train_model(rng=rng)
