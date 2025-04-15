import matplotlib.pyplot as plt
import tensorflow as tf


def lineplot(x: tf.Tensor):
    data = tf.squeeze(x).numpy()
    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(data)
    fig.tight_layout()

    return fig
