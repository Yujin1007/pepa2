"""NPE + self-consistency (SC) amortizer.

Loss = NPE loss on simulated (theta, x) + lambda(step) * SC loss on unlabelled real observations x, where
SC loss = mean over x of Var_k[ log p(theta_k) + log p(x | theta_k) - log q(theta_k | x) ],  theta_k ~ q(. | x).
For the true posterior the term inside the variance is log p(x) for every theta_k, so the variance is zero.
"""
import tensorflow as tf
from bayesflow.amortizers import AmortizedPosterior


class AmortizedPosteriorSC(AmortizedPosterior):
    """NPE loss plus a self-consistency loss with given log_prior(theta) and log_likelihood(x, theta)."""

    def __init__(self, *args, log_prior, log_likelihood, real_data, lambda_schedule,
                 n_consistency_samples=32, sc_clipnorm=1e4, theta_clip=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_prior, self.log_likelihood = log_prior, log_likelihood
        self.real_data, self.lambda_schedule = real_data, lambda_schedule
        self.n_consistency_samples, self.sc_clipnorm, self.theta_clip = n_consistency_samples, sc_clipnorm, theta_clip
        self.step = tf.Variable(0, trainable=False, dtype=tf.int32)

    def compute_loss(self, input_dict, **kwargs):
        self.step.assign_add(1)
        lambda_ = self.lambda_schedule(self.step)
        npe_loss = super().compute_loss(input_dict, **kwargs)
        sc_loss = tf.cond(lambda_ > 0.0, lambda: lambda_ * self.sc_loss(), lambda: 0.0)
        return {"Post.Loss": npe_loss, "SC.Loss": self.clip_gradient(sc_loss)}

    def sc_loss(self):
        x = self.real_data(self.step)
        K, B = self.n_consistency_samples, x.shape[0]
        z = self.latent_dist.sample((K, B))
        condition = tf.repeat(self.summary_net(x)[None], K, axis=0)
        theta = self.inference_net.inverse(z, condition, training=False)
        theta = tf.stop_gradient(tf.reshape(tf.clip_by_value(theta, -self.theta_clip, self.theta_clip), (K * B, -1)))
        x = tf.tile(x, [K, 1, 1, 1])
        log_post = self.log_posterior({"parameters": theta, "summary_conditions": x}, to_numpy=False)
        log_ml = self.log_prior(theta) + self.log_likelihood(x, theta) - log_post
        return tf.reduce_mean(tf.math.reduce_variance(tf.reshape(log_ml, (K, B)), axis=0))

    def clip_gradient(self, loss):
        """Same value as loss, but its gradient is clipped on its own so it cannot drown out the NPE gradient."""
        variables = self.trainable_variables
        grads = tf.gradients(loss, variables, unconnected_gradients="zero")
        grads, _ = tf.clip_by_global_norm(grads, self.sc_clipnorm)
        surrogate = tf.add_n([tf.reduce_sum(tf.stop_gradient(g) * v) for g, v in zip(grads, variables)])
        return tf.stop_gradient(loss - surrogate) + surrogate
