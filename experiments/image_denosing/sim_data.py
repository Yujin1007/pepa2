import os
import numpy as np
import tensorflow as tf
import bayesflow as bf
from prior_gen_zero import amortized_generator

np.random.seed(42)
tf.random.set_seed(42)

input_dict = {
    "parameters": tf.zeros([1, 784]),
    "direct_conditions": tf.zeros([1, 784])
}

train_images = amortized_generator.sample(input_dict=input_dict, n_samples=1000).reshape(-1, 28, 28)
train_images_2k = amortized_generator.sample(input_dict=input_dict, n_samples=2000).reshape(-1, 28, 28)
train_images_4k = amortized_generator.sample(input_dict=input_dict, n_samples=4000).reshape(-1, 28, 28)
test_images = amortized_generator.sample(input_dict=input_dict, n_samples=1000).reshape(-1, 28, 28)

train_images = train_images[..., tf.newaxis]  # shape becomes (num_samples, 28, 28, 1)
train_images_2k = train_images_2k[..., tf.newaxis]
train_images_4k = train_images_4k[..., tf.newaxis]
test_images = test_images[..., tf.newaxis]

data_dir = "./sim_data"
os.makedirs(data_dir, exist_ok=True)

np.savez_compressed(f"{data_dir}/train_images_1k.npz", train_images=train_images)
np.savez_compressed(f"{data_dir}/train_images_2k.npz", train_images=train_images_2k)
np.savez_compressed(f"{data_dir}/train_images_4k.npz", train_images=train_images_4k)
np.savez_compressed(f"{data_dir}/test_images_1k.npz", test_images=test_images)
