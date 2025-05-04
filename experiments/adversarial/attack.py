import tensorflow as tf


def best_perturbation(trainer, theta, x, delta=4):
    # used to constrain epsilon between [-delta, +delta]
    def epsilon_from_z(z):
        return delta * tf.tanh(z)

    optimizer = tf.optimizers.Adam(learning_rate=0.1)

    z = tf.Variable(
        tf.zeros(tf.shape(x[0]))
        + tf.random.uniform(tf.shape(x[0]), minval=-delta, maxval=delta)
    )

    for _ in range(100):
        with tf.GradientTape() as tape:
            tape.watch(z)

            epsilon = epsilon_from_z(z)
            y = -kl_divergence(trainer, theta, x, epsilon, n_samples=15000)
            print(-y / 15000)

        grads = tape.gradient(y, [z])
        optimizer.apply_gradients(zip(grads, [z]))

    return epsilon_from_z(z).numpy()


def kl_divergence(trainer, theta, x, epsilon, n_samples=15000):
    log_prob_orig = trainer.amortizer.log_prob(
        {
            "summary_conditions": tf.repeat(x, n_samples, axis=0),
            "parameters": theta,
        },
        to_numpy=False,
    )
    log_prob_pert = trainer.amortizer.log_prob(
        {
            "summary_conditions": tf.repeat(x + epsilon, n_samples, axis=0),
            "parameters": theta,
        },
        to_numpy=False,
    )
    kl_divergence = tf.reduce_sum(log_prob_orig - log_prob_pert)

    return kl_divergence
