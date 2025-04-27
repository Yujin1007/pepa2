import tensorflow as tf


def best_perturbation(trainer, x, delta=4):
    # used to constrain epsilon between [-delta, +delta]
    def epsilon_from_z(z):
        return delta * tf.tanh(z)

    optimizer = tf.optimizers.SGD(learning_rate=0.01)
    z = tf.Variable(tf.zeros(tf.shape(x[0])))

    for _ in range(100):
        with tf.GradientTape() as tape:
            tape.watch(z)
            epsilon = epsilon_from_z(z)
            y = -kl_divergence(trainer, x, epsilon, n_samples=15000)
            print(-y / 15000)

        grads = tape.gradient(y, [z])
        optimizer.apply_gradients(zip(grads, [z]))

    return epsilon_from_z(z).numpy()


def kl_divergence(trainer, x, epsilon, n_samples=15000):
    theta_orig = trainer.amortizer.sample(
        {"summary_conditions": x}, n_samples=n_samples, to_numpy=False
    )
    log_prob_orig = trainer.amortizer.log_prob(
        {
            "summary_conditions": tf.repeat(x, n_samples, axis=0),
            "parameters": theta_orig,
        },
        to_numpy=False,
    )

    theta_pert = trainer.amortizer.sample(
        {"summary_conditions": x + epsilon}, n_samples=n_samples, to_numpy=False
    )
    log_prob_pert = trainer.amortizer.log_prob(
        {
            "summary_conditions": tf.repeat(x + epsilon, n_samples, axis=0),
            "parameters": theta_pert,
        },
        to_numpy=False,
    )

    kl_divergence = tf.reduce_sum(log_prob_orig - log_prob_pert)

    return kl_divergence
