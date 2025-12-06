"""
Custom regularization techniques for neural networks.

This module provides implementations of neural survival regularization and other custom regularization methods.
"""

import tensorflow as tf
from tensorflow.keras.regularizers import l2


@tf.function
def survival_function(x, threshold=0.0):
    return tf.where(x <= threshold, threshold - x, 0.0)


@tf.keras.utils.register_keras_serializable(package='Custom', name='survival_regularization')
class NeuralSurvivalRegularization(tf.keras.regularizers.Regularizer):
    def __init__(self, survival_threshold, survival_strength):
        self.survival_threshold = survival_threshold
        self.survival_strength = survival_strength

    def __call__(self, x):
        return self.survival_strength * \
        tf.reduce_sum(survival_function(tf.norm(
            tf.reshape(x, shape=[-1, x.shape[-1]]), axis=0),
            threshold=self.survival_threshold))

    def get_config(self):
        return {'Neural_survival_threshold': float(self.survival_threshold),
                'Neural_survival_strength': float(self.survival_strength)}


@tf.keras.utils.register_keras_serializable(package='Custom', name='survival_regularization_l2')
class NeuralSurvival_L2_lRegularization(tf.keras.regularizers.Regularizer):
    def __init__(self, l2, survival_threshold, survival_strength):
        self.l2 = l2
        self.survival_threshold = survival_threshold
        self.survival_strength = survival_strength

    def __call__(self, x):
        return self.l2 * tf.reduce_sum(tf.math.square(x)) + \
               self.survival_strength * \
               tf.reduce_sum(survival_function(tf.norm(
                   tf.reshape(x, shape=[-1, x.shape[-1]]), axis=0),
                   self.survival_threshold))

    def get_config(self):
        return {'l2': float(self.l2),
                'Neural_survival_threshold': float(self.survival_threshold),
                'Neural_survival_strength': float(self.survival_strength)}


def estimate_survival_l2_losses(model, wd=0.0, strength=0.0, threshold=0.0):
    """
    Estimate L2 and neural survival losses for a model.

    Args:
        model: TensorFlow/Keras model.
        wd: L2 regularization weight decay.
        strength: Neural survival regularization strength.
        threshold: Neural survival threshold.

    Returns:
        Tuple of L2 loss and neural survival loss.
    """
    # Define regularizers
    myl2 = l2(wd)
    NS = NeuralSurvivalRegularization(survival_strength=strength, survival_threshold=threshold)
    # Compute losses across layers (One loss for each term)
    l2_loss = tf.add_n([myl2(layer.weights[0]) for layer in model.layers if 'conv' in layer.name])
    NS_loss = tf.add_n([NS(layer.weights[0]) for layer in model.layers if 'conv' in layer.name])
    return l2_loss, NS_loss