"""Networks: the posterior q(theta | x) and the prior flow p_eta(theta) used by every method."""
import tensorflow as tf
import bayesflow as bf
from tensorflow_probability import distributions as tfd

D = 28 * 28

# Student-t latent (df = 100) for both flows
latent_dist = tfd.MultivariateStudentTLinearOperator(df=100, loc=[0.0] * D, scale=tf.linalg.LinearOperatorDiag([1.0] * D))


def make_summary_net():
    """4 conv layers (64, 64, 128, 128), each followed by BatchNorm, then Flatten + Dense(128)."""
    conv = lambda filters, **kw: tf.keras.layers.Conv2D(filters, (3, 3), activation="relu", kernel_initializer="he_normal",
                                                       kernel_regularizer=tf.keras.regularizers.l2(1e-5), **kw)
    return tf.keras.models.Sequential([
        conv(64, input_shape=(28, 28, 1)), tf.keras.layers.BatchNormalization(),
        conv(64), tf.keras.layers.BatchNormalization(),
        conv(128), tf.keras.layers.BatchNormalization(),
        conv(128), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Flatten(), tf.keras.layers.Dense(128),
    ])


def make_invertible_net(dropout, num_dense):
    """12 affine coupling layers over the 784 pixels; each coupling subnet has num_dense Dense(512) layers."""
    coupling_settings = {
        "dense_args": dict(units=512, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        "num_dense": num_dense,
        "dropout_prob": dropout,
    }
    return bf.networks.InvertibleNetwork(num_params=D, num_coupling_layers=12, coupling_settings=coupling_settings)


def make_posterior(amortizer_cls=bf.amortizers.AmortizedPosterior, **kwargs):
    """Posterior q(theta | x): conv summary net + flow with 2 dense layers per coupling subnet, no dropout.
    amortizer_cls=amortizers.AmortizedPosteriorSC (with its kwargs) adds the self-consistency loss."""
    return amortizer_cls(make_invertible_net(dropout=0.0, num_dense=2), summary_net=make_summary_net(),
                         latent_dist=latent_dist, summary_loss_fun="MMD", **kwargs)


def make_prior():
    """Unconditional prior flow p_eta(theta) (conditioned on zeros): 1 dense layer per subnet, dropout 0.15."""
    return bf.amortizers.AmortizedPosterior(make_invertible_net(dropout=0.15, num_dense=1), summary_net=None,
                                            latent_dist=latent_dist)


def prior_log_prob(prior, theta):
    """log p_eta(theta) for theta (N, 784), as a tensor."""
    return prior.log_prob({"parameters": theta, "direct_conditions": tf.zeros_like(theta)}, to_numpy=False)


def prior_sample(prior, n):
    """n samples (n, 784) from p_eta, as a tensor (differentiable w.r.t. the flow weights)."""
    z = latent_dist.sample(n)
    return prior.inference_net.inverse(z, tf.zeros_like(z), training=False)
