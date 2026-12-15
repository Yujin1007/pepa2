import tensorflow as tf


class SkipNonFiniteAdam(tf.keras.optimizers.Adam):
    """Adam that leaves the weights untouched when any gradient is NaN/Inf.

    Gradient clipping does not help here: a non-finite global norm turns every gradient into NaN, so one
    bad self-consistency batch would destroy all networks. Training stops after `max_consecutive_skips`
    bad steps in a row, since the networks are then not going to recover.
    """

    def __init__(self, *args, max_consecutive_skips=50, **kwargs):
        super().__init__(*args, **kwargs)
        self._max_consecutive_skips = max_consecutive_skips
        self._skips = tf.Variable(0, trainable=False, dtype=tf.int32)

    def apply_gradients(self, grads_and_vars, *args, **kwargs):
        grads_and_vars = [(g, v) for g, v in grads_and_vars if g is not None]
        finite = tf.reduce_all([tf.reduce_all(tf.math.is_finite(g)) for g, _ in grads_and_vars])
        # Create the Adam slots outside of tf.cond
        if hasattr(self, "build"):
            with tf.init_scope():
                self.build([v for _, v in grads_and_vars])

        def apply():
            self._skips.assign(0)
            super(SkipNonFiniteAdam, self).apply_gradients(grads_and_vars, *args, **kwargs)
            return tf.constant(0)

        def skip():
            n = self._skips.assign_add(1)
            tf.print("Non-finite gradient: step skipped (", n, "in a row )")
            with tf.control_dependencies([
                tf.debugging.assert_less(n, self._max_consecutive_skips, "too many consecutive non-finite gradients")
            ]):
                return tf.constant(0)

        return tf.cond(finite, apply, skip)
