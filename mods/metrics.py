import tensorflow as tf
import numpy as np
import pandas as pd


class Metrics:
    def __init__(self, metrics_to_log, filter_survival_threshold=1e-15):
        self.metrics_to_log = metrics_to_log
        self.tb_plots = ['Total loss', 'Cross-entropy loss', 'Regularization loss', 'Neural survival loss',
                         'L2 loss', 'Accuracy']
        # Metrics for tensorboard
        self.tf_metrics = {metric: tf.keras.metrics.SparseCategoricalAccuracy(name=metric) if 'accuracy' in metric else
        tf.keras.metrics.Mean(name=metric)
                           for metric in metrics_to_log}
        # Metrics to save on disk
        self.history = {metric: list() for metric in metrics_to_log}
        self.history['step'] = list()
        self.history['learning_rate'] = list()
        self.history['filter_survival'] = list()

        self.filter_survival = 0.0
        self.filter_survival_threshold = filter_survival_threshold

    def get(self, metric):
        return self.tf_metrics[metric].result()

    def put(self, metric, value):
        self.tf_metrics[metric](value)

    def put_acc(self, metric, label, pred):
        self.tf_metrics[metric](label, pred)

    def reset_metrics(self):
        [metric.reset_states() for metric in self.tf_metrics.values()]

    def update_filter_survival(self, model):
        self.filter_survival = self.get_filter_survival(model)

    def write_tboard(self, model_tb, step, lr=0.0):
        model_tb.write_train({'Total loss': self.tf_metrics['train_loss'].result(),
                                 'Cross-entropy loss': self.tf_metrics['train_ce_loss'].result(),
                                 'Regularization loss': self.tf_metrics['train_regularization_loss'].result(),
                                 'L2 loss': self.tf_metrics['train_l2_loss'].result(),
                                 'Neural survival loss': self.tf_metrics['train_survival_loss'].result(),
                                 'Accuracy': self.tf_metrics['train_accuracy'].result()}, step=step)
        model_tb.write_test({'Total loss': self.tf_metrics['test_loss'].result(),
                                'Cross-entropy loss': self.tf_metrics['test_ce_loss'].result(),
                                'Regularization loss': self.tf_metrics['test_regularization_loss'].result(),
                                'L2 loss': self.tf_metrics['test_l2_loss'].result(),
                                'Neural survival loss': self.tf_metrics['test_survival_loss'].result(),
                                'Accuracy': self.tf_metrics['test_accuracy'].result()}, step=step)
        model_tb.write_lr({'Learning rate': lr}, step=step)
        model_tb.write_filter_survival({'Filter survival': self.filter_survival}, step=step)

    def write_history(self, step, lr=0.0):
        self.history['step'].append(step)
        self.history['learning_rate'].append(lr)
        self.history['filter_survival'] = self.filter_survival
        for metric in self.metrics_to_log:
            self.history[metric].append(self.tf_metrics[metric].result().numpy())

    def dump_history(self, filename):
        pd.DataFrame(self.history).to_csv(filename + '.csv')

    def get_filter_survival(self, model):
        # Retrieve only convolutional layers
        conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
        # Get total number of filters
        num_total_filters = np.sum([layer.weights[0].numpy().shape[3] for layer in conv_layers])
        layer_survival = list()
        for mod in conv_layers:
            num_filters = mod.weights[0].numpy().shape[3]
            layer_survival.append(
                np.sum([np.linalg.norm(mod.weights[0].numpy()[:, :, :, i]) < self.filter_survival_threshold
                        for i in range(num_filters)]))

        return np.sum(np.array(layer_survival), axis=0) / num_total_filters
