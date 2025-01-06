import tensorflow as tf
from bayesflow.amortizers import AmortizedPosterior
from bayesflow.default_settings import DEFAULT_KEYS
import numpy as np

from ..schedules import ConstantSchedule


class AmortizedPosteriorSC(AmortizedPosterior):
    def __init__(
        self,
        prior,
        simulator,
        real_data,
        lambda_schedule=ConstantSchedule(1.0),
        n_consistency_samples=10,
        theta_clip_value_min=-float("inf"),
        theta_clip_value_max=float("inf"),
        output_numpy=False,
        mode="sc",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.prior = prior
        self.simulator = simulator
        self.real_data = tf.convert_to_tensor(real_data, dtype=tf.float32)
        self.step = tf.Variable(0, trainable=False, dtype=tf.int32)
        self.lambda_schedule = lambda_schedule
        self.n_consistency_samples = n_consistency_samples
        self.output_numpy = output_numpy
        self.theta_clip_value_min = theta_clip_value_min
        self.theta_clip_value_max = theta_clip_value_max
        self.mode = mode

    def compute_loss(self, input_dict, **kwargs):
        self.step.assign_add(1)
        lamda = self.lambda_schedule(self.step)

        # Get amortizer outputs
        net_out, sum_out = self(input_dict, return_summary=True, **kwargs)
        z, log_det_J = net_out

        # Case summary loss should be computed
        if self.summary_loss is not None:
            sum_loss = self.summary_loss(sum_out)
        # Case no summary loss, simply add 0 for convenience
        else:
            sum_loss = 0.0

        # Case dynamic latent space - function of summary conditions
        if self.latent_is_dynamic:
            logpdf = self.latent_dist(sum_out).log_prob(z)
        # Case _static latent space
        else:
            logpdf = self.latent_dist.log_prob(z)

        # Compute and return total posterior loss
        posterior_loss = tf.reduce_mean(-logpdf - log_det_J) + sum_loss

        # SELF CONSISTENCY LOSS

        if tf.shape(input_dict[DEFAULT_KEYS["parameters"]])[0] == tf.shape(
            self.real_data
        )[0] and tf.greater(lamda, 0.0):
            x = self.real_data

            # Note from Daniel: This shouldn't be sum_out, correct?
            # If self.summary_net is None we should compute summary statistics
            # for x and use these instead. sum_out is based on the training data
            condition = x if self.summary_net is None else sum_out

            # Note from Daniel: We can get rid of theta_true, correct?
            # This is not used anywhere and was only relevant when computing
            # the SC loss on training data.
            theta_true = input_dict[DEFAULT_KEYS["parameters"]]
            batch_size, *param_dim = theta_true.shape
            # batch_size = self.real_data.shape[0]
            n_consistency_samples = self.real_data.shape[0]

            z = self.latent_dist.sample((batch_size, n_consistency_samples))

            theta = tf.stop_gradient(
                self.inference_net.inverse(z, condition, training=False)
            )

            theta = tf.clip_by_value(
                theta,
                clip_value_min=self.theta_clip_value_min,
                clip_value_max=self.theta_clip_value_max,
            )

            log_prior = self.prior.log_prob(
                theta
            )  # dim = (batch_size, n_consistency_samples)

            if self.output_numpy:
                theta = tf.make_ndarray(theta)
                log_lik = np.empty((batch_size, n_consistency_samples))
                for i in range(n_consistency_samples):
                    th = theta[:, i, :]
                    log_lik[:, i] = self.simulator.log_prob(th, x)
                log_lik = tf.convert_to_tensor(log_lik, dtype=tf.float32)

            else:
                log_lik = tf.vectorized_map(
                    lambda th: self.simulator.log_prob(th, x),
                    tf.transpose(theta, [1, 0, 2]),
                )
                log_lik = tf.transpose(log_lik, [1, 0])

            updated_dict = input_dict.copy()
            updated_dict[DEFAULT_KEYS["parameters"]] = theta
            updated_dict[DEFAULT_KEYS["direct_conditions"]] = x
            log_post = self.log_posterior(updated_dict, to_numpy=False)

            log_ml = log_prior + log_lik - log_post

            if self.mode == "sc":
                log_ml_var = tf.math.reduce_variance(log_ml, axis=1)
                sc_loss = tf.math.reduce_mean(
                    log_ml_var
                )  # should the weight of SC loss be increased?
            else:
                raise ValueError(f"Mode {self.mode} not recognized.")
        else:
            sc_loss = tf.constant(0.0)

        return {"Post.Loss": posterior_loss, "SC.Loss": lamda * sc_loss}
