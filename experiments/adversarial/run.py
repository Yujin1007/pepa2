# import pickle
# import tensorflow as tf
# from pathlib import Path
#
# from experiments.adversarial.generative_model import get_generative_model
# from experiments.adversarial.network_config import get_trainer, get_trainer_no_sc
# from src.self_consistency_real.utils import delete_checkpoints
# from experiments.adversarial.network_config import get_training_data
#
#
# def train_model(rerun=True):
#     checkpoint_dir = Path(__file__).parents[0] / "checkpoints" / "npe_with_sc"
#
#     train_data = get_training_data()
#
#     trainer = get_trainer(checkpoint_path=checkpoint_dir)
#     if rerun or trainer.loss_history.latest == 0:
#         delete_checkpoints(checkpoint_dir)
#         trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)
#
#     return trainer
#
#
# def train_model_no_sc(rerun=True):
#     checkpoint_dir = Path(__file__).parents[0] / "checkpoints" / "npe_no_sc"
#
#     train_data = get_training_data()
#
#     trainer = get_trainer_no_sc(checkpoint_path=checkpoint_dir)
#     if rerun or trainer.loss_history.latest == 0:
#         delete_checkpoints(checkpoint_dir)
#         trainer.train_offline(train_data, epochs=100, lr=0.0005, batch_size=32)
#
#     return trainer
#
#
# if __name__ == "__main__":
#     train_model(rerun=False)
#     train_model_no_sc(rerun=False)
