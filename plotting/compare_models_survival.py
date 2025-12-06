import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import pickle
from absl import app, flags

from mods.utils import check_gpus, limit_gpu_memory, allow_memory_growth


def define_app_flags():
    flags.DEFINE_string(name='first_model', default=None, help='Path to the first iteration model')
    flags.DEFINE_string(name='second_model', default=None, help='Path to the second iteration model')
    flags.DEFINE_string(name='output_path', default=None, help='Path to the output folder')
    flags.DEFINE_string(name='layers_file', default=None, help='File containing layers of interest')
    flags.DEFINE_boolean(name='limit_gpu_memory', default=False, help='Option to limit GPU memory use in half.')


def load_models(models_path_to_compare):
    return {key: tf.keras.models.load_model(os.path.join(val, 'saved_model/saved'))
            for key, val in models_path_to_compare.items()}


def get_filter_survival(model):
    # Create axis
    axis = np.logspace(-20, 3, 100)
    # Retrieve only convolutional layers
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
    num_total_filters = np.sum([layer.weights[0].numpy().shape[3] for layer in conv_layers])

    layer_survival = list()
    for mod in conv_layers:
        num_filters = mod.weights[0].numpy().shape[3]
        layer_survival.append([
            np.sum([np.linalg.norm(mod.weights[0].numpy()[:, :, :, i]) < val for i in range(num_filters)])
            for val in axis])

    return {'axis': axis, 'filter_survival': np.sum(np.array(layer_survival), axis=0) / num_total_filters}

    # fig, ax = plt.subplots(figsize=(12, 8))
    # layer_index = 0
    # for key, val in layer_survival.items():
    #     c = None
    #     if colors is not None:
    #         c = colors[layer_index]
    #     ax.semilogx(axis, val, label=key, lw=2.5, color=c)
    #     layer_index += 1
    #
    #
    #
    # for model_name, model_data in models_to_compare.items():
    #     layer_data = model_data.get_layer(layer_name)
    #     num_filters = layer_data.weights[0].numpy().shape[3]
    #     layer_survival = [
    #         np.sum([np.linalg.norm(layer_data.weights[0].numpy()[:, :, :, i]) < val for i in
    #                 range(num_filters)]) / num_filters
    #         for val in axis]
    #     ax.semilogx(axis, layer_survival, label=model_name, lw=2.5)
    #


def plot_filter_comparison(model_survival, output_path, models_path_to_compare):

    fig, ax = plt.subplots(figsize=(12, 8))
    for model_name, data in model_survival.items():
        ax.semilogx(data['axis'], data['filter_survival'], lw=3, label=model_name)
    ax.legend(loc='best', fontsize=26)
    ax.set_xlabel('Filter norm', fontsize=26)
    ax.set_ylabel('Survival percentage (%)', fontsize=26)
    ax.tick_params(labelsize=28)
    # ax.plot([tau, tau], [0.0, 1.0], 'r-.')
    # ax.set_title(layer_name, fontsize=26)
    filename = [os.path.basename(val) for val in models_path_to_compare.values()]
    fig_output_path = os.path.join(output_path, 'filters_survival_{}_vs_{}.png'.format(filename[0], filename[1]))
    plt.savefig(fig_output_path, dpi=200)
    plt.close()
    # logging.info('Saved layer {} at {}'.format(layer_name, fig_output_path))


def main(argv):
    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Comparing models for neural death')
    logging.info('=' * 80)

    # Check if GPUs are available
    logging.info('Checking GPU availability...')
    check_gpus()
    allow_memory_growth()
    if FLAGS.limit_gpu_memory:
        # Use only half of the  GPU memory (around 7 Gb by default)
        limit_gpu_memory()
    # Check if eager execution is enabled
    logging.info('Execution eagerly: {}'.format(tf.executing_eagerly()))

    if not os.path.exists(FLAGS.output_path):
        os.makedirs(FLAGS.output_path)

    models_path_to_compare = {os.path.basename(FLAGS.first_model): FLAGS.first_model,
                              os.path.basename(FLAGS.second_model): FLAGS.second_model}
    models_to_compare = load_models(models_path_to_compare)

    logging.info('Getting filter survival of each model...')
    model_survival = dict()
    for model_name, model in models_to_compare.items():
        logging.info('Getting filter survival for model ' + model_name)
        model_survival[model_name] = get_filter_survival(model)

    logging.info('Dumping data to disk...')
    pickle.dump(model_survival, open(os.path.join(FLAGS.output_path, 'data.pkl'), 'wb'))
    logging.info('Plotting comparison...')
    plot_filter_comparison(model_survival, FLAGS.output_path, models_path_to_compare)

    logging.info('-' * 80)
    logging.info(' ' * 20 + 'Comparison finished')
    logging.info('-' * 80)


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    sns.set()
    define_app_flags()
    app.run(main)
