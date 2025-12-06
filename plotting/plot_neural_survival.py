"""
Script for plotting neural survival analysis.

This script generates plots to analyze the survival of neural network weights and filters during training.
"""

import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import pickle
from scipy.spatial.distance import pdist
from absl import app, flags
from tqdm import tqdm
import pandas as pd
import json

from mods.utils import check_gpus, limit_gpu_memory, allow_memory_growth


def define_app_flags():
    flags.DEFINE_string(name='model_folder', default=None, help='Path to the model to be evaluated')
    flags.DEFINE_string(name='output_folder', default=None, help='Path in which save the output')
    flags.DEFINE_boolean(name='save_data', default=False, help='Option to whether save data to disk')
    flags.DEFINE_string(name='layers_file', default=None, help='File that stores layers of interest')
    flags.DEFINE_boolean(name='limit_gpu_memory', default=False, help='Option to limit GPU memory use in half.')


def get_weight_survival(model, output_folder, save_data=False):
    """
    Plot the survival of weights in a model.

    Args:
        model: Trained TensorFlow/Keras model.
        output_folder: Directory to save the plots.
        save_data: Whether to save the survival data to disk.

    Returns:
        None. Saves the plot and optionally the data.
    """
    # Check out what is the total number of layers
    num_layers = len(model.layers)
    num_total_weights = np.sum([mod.weights[0].numpy().size for mod in model.layers if 'conv' in mod.name])
    logging.info('Total number of convolutional weights: {}'.format(num_total_weights))

    # Get only convolutional layers
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
    # Create axis for plot
    axis = np.logspace(-4, 2, 20)

    weight_survival = np.zeros(axis.size)
    for indx, val in enumerate(axis):
        weight_survival[indx] = np.sum(
            [np.sum(mod.weights[0].numpy() < val) for mod in conv_layers]) / num_total_weights

    # Actual plot the analysis
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.semilogx(axis, weight_survival * 100, lw=2.5)
    ax.set_xlabel('Weight value', fontsize=26)
    ax.set_ylabel('Weight percentage (%)', fontsize=26)
    ax.tick_params(labelsize=28)
    plt.savefig(os.path.join(output_folder, 'weight_survival_' + os.path.basename(output_folder) + '.png'), dpi=200)

    # Save arrays
    if save_data is True:
        logging.info('Saving weight survival data')
        np.save(os.path.join(output_folder, 'weight_survival' +
                             os.path.basename(output_folder) + '.npy'), [axis, weight_survival])


def get_filter_survival_by_layers(model, layers_of_interset, output_folder, tau=None, colors=None):
    """
    Plot the survival of filters by layers in a model.

    Args:
        model: Trained TensorFlow/Keras model.
        layers_of_interset: List of layer names of interest.
        output_folder: Directory to save the plots.
        tau: Threshold value for plotting.
        colors: List of colors for the plot lines.

    Returns:
        None. Saves the plot.
    """
    output_layers = os.path.join(output_folder, 'layers_of_interest')
    if not os.path.exists(output_layers):
        os.makedirs(output_layers)

    # Check out what is the total number of layers
    num_layers = len(model.layers)
    logging.info('Total number of layers: {}'.format(num_layers))
    num_total_weights = np.sum([mod.weights[0].numpy().size for mod in model.layers if 'conv' in mod.name])
    logging.info('Total number of convolutional weights: {}'.format(num_total_weights))
    # Create axis for plot
    axis = np.logspace(-4, 3, 50)
    # axis = np.arange(-10, 20, 5)
    conv_layers = [layer for layer in model.layers if layer.name in layers_of_interset]
    for mod in conv_layers:
        num_filters = mod.weights[0].numpy().shape[3]
        layer_survival = [
            np.sum([np.linalg.norm(mod.weights[0].numpy()[:, :, :, i]) < val for i in range(num_filters)]) / num_filters
            for val in axis]

        plt.cla()
        plt.close()
        fig, ax = plt.subplots(figsize=(12, 8))
        layer_index = 0
        c = None
        if colors is not None:
            c = colors[layer_index]
        ax.semilogx(axis, layer_survival, label=mod.name, lw=2.5, color=c)
        layer_index += 1

        ax.set_title(mod.name, fontsize=26)
        ax.set_xlabel('Filter norm', fontsize=26)
        ax.set_ylabel('Filter percentage (%)', fontsize=26)
        ax.tick_params(labelsize=28)
        ax.plot([tau, tau], [0.0, 1.0], 'r-.')
        plt.savefig(os.path.join(output_layers, 'filter_survival_{}.png'.format(mod.name)), dpi=200)
        plt.close()
        plt.cla()


def get_filter_survival(model, output_folder, save_data=False, tau=None, colors=None):
    """
    Plot the survival of filters in a model.

    Args:
        model: Trained TensorFlow/Keras model.
        output_folder: Directory to save the plots.
        save_data: Whether to save the survival data to disk.
        tau: Threshold value for plotting.
        colors: List of colors for the plot lines.

    Returns:
        None. Saves the plot and optionally the data.
    """
    # Check out what is the total number of layers
    num_layers = len(model.layers)
    logging.info('Total number of layers: {}'.format(num_layers))
    num_total_weights = np.sum([mod.weights[0].numpy().size for mod in model.layers if 'conv' in mod.name])
    logging.info('Total number of convolutional weights: {}'.format(num_total_weights))
    # Create axis for plot
    axis = np.logspace(-25, 3, 50)
    # axis = np.arange(-10, 20, 5)
    # Get only convolutional layers
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]

    # data = []
    # for mod in conv_layers:
    #     num_filters = mod.weights[0].numpy().shape[3]
    #     d = []
    #     for i in range(num_filters):
    #         norm_i = np.linalg.norm(mod.weights[0].numpy()[:, :, :, i])
    #         d.append(norm_i)
    #
    #     data.append([mod.name, d])
    #
    # df = pd.DataFrame(data, columns=['LAYER_NAME', 'NORM_FILTERS'])

    layer_survival = {}
    for mod in conv_layers:
        num_filters = mod.weights[0].numpy().shape[3]
        layer_survival[mod.name] = [
            np.sum([np.linalg.norm(mod.weights[0].numpy()[:, :, :, i]) < val for i in range(num_filters)]) / num_filters
            for val in axis]

    # Save
    pickle.dump({'axis': axis, 'layer_survival': layer_survival},
                open(os.path.join(output_folder, 'layer_survival.pkl'), 'wb'))

    fig, ax = plt.subplots(figsize=(12, 8))
    layer_index = 0
    for key, val in layer_survival.items():
        c = None
        if colors is not None:
            c = colors[layer_index]
        ax.semilogx(axis, val, label=key, lw=2.5, color=c)
        layer_index += 1

    # [ax.plot(axis, val, label=key, lw=2.5) for key, val in layer_survival.items()]
    # [ax.semilogx(axis,val, lw=2.5, label=key, marker='o') for key, val in layer_survival.items()]
    # ax.legend(loc='best', ncol=3)
    # ax.set_xlim(1e-6, 1e1)
    ax.set_xlabel('Filter norm', fontsize=26)
    ax.set_ylabel('Filter percentage (%)', fontsize=26)
    ax.tick_params(labelsize=28)
    ax.plot([tau, tau], [0.0, 1.0], 'r-.')
    plt.savefig(os.path.join(output_folder, 'filter_survival_' + os.path.basename(output_folder) + '.png'), dpi=200)
    plt.close()
    plt.cla()
    # Save arrays
    if save_data is True:
        logging.info('Saving filter survival data')
        layer_survival['axis'] = axis
        pickle.dump(layer_survival, open(os.path.join(output_folder, 'filter_survival_' +
                                                      os.path.basename(output_folder) + '.pkl'), 'wb'))


def compute_redundancy_in_layer(mod, symmetric=False):
    x = mod.weights[0].numpy().reshape([-1, mod.weights[0].numpy().shape[-1]]).transpose()
    layer_dist = pdist(x, metric='cosine')
    num_filters_unique_comparisons = len(layer_dist)
    layer_dist = 1 - layer_dist
    if symmetric:
        layer_dist = abs(layer_dist)
        axis = np.arange(1.00, -0.02, -0.2)
    else:
        axis = np.arange(1.00, -1.02, -0.2)
    filters_over = []
    thresholds = []
    for thr in axis:
        indx = np.where(layer_dist > thr)[0]
        p_filters_over_th = float(len(indx)) / float(num_filters_unique_comparisons) * 100
        filters_over.append(p_filters_over_th)
        thresholds.append(thr)
    return [mod.name, filters_over, thresholds]


def generate_heatmap_colors(total_colors, H=1.0, S=1.0):
    colors_rgb = []
    step = 1.0 / float(total_colors)
    for v in np.arange(0, 1.0 + step, step):
        colors_rgb.append([v, 0.0, 0.0])

    return colors_rgb


def bar_plot(bar_heights, bar_names, x_label=None, y_label=None, title=None, out='', colors=None):
    plt.close()
    barlist = plt.bar(range(len(bar_names)), bar_heights)
    if colors is not None:
        for i in range(len(barlist)):
            barlist[i].set_color(colors[i])

    plt.xticks(range(len(bar_names)), bar_names, rotation=90)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out)
    logging.info('Bar plot saved at {}'.format(out))
    plt.close()


def line_plot_by_layer(df, x_label='', y_label='', title='', out='', reverse_x_axis=False, x_log=False, colors=None):
    plt.cla()
    plt.close()
    layer_names = df['LAYER_NAME'].unique()
    for i, layer in enumerate(layer_names):

        x_axis = df.query('LAYER_NAME == "{}"'.format(layer))['THRESHOLDS'].values[0]
        y_axis = df.query('LAYER_NAME == "{}"'.format(layer))['PERCENTAGE_FILTERS'].values[0]

        if reverse_x_axis:
            x_ticks = list(map(lambda x: '{:.2f}'.format(x), x_axis))
            x_axis = 1 - np.array(x_axis)
        if x_log:
            plt.semilogx(x_axis, y_axis, 'o-', label=layer)
        else:
            if colors is not None:
                plt.plot(x_axis, y_axis, 'o-', color=colors[i], label=layer)
            else:
                plt.plot(x_axis, y_axis, 'o-', label=layer)

    if reverse_x_axis:
        plt.xticks(x_axis, x_ticks)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title('{}'.format(title))
    # plt.legend(loc='upper left', bbox_to_anchor=(0.9, 1.0), ncol=2, fontsize=6)
    plt.legend(loc='best', ncol=2, fontsize=8)
    plt.savefig(out)
    logging.info('Line plot saved at {}'.format(out))
    plt.close()
    return colors


def get_redundancy_per_layer(model, symmetric=True):
    # Get only convolutional layers
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
    data_redundancy_symm = []
    for mod in tqdm(conv_layers):
        data_redundancy_layer_symm = compute_redundancy_in_layer(mod, symmetric=symmetric)
        data_redundancy_symm.append(data_redundancy_layer_symm)

    redundancy_model_symm_df = pd.DataFrame(data_redundancy_symm,
                                            columns=['LAYER_NAME', 'PERCENTAGE_FILTERS', 'THRESHOLDS'])
    return redundancy_model_symm_df


def get_filters_per_layer(model, output_folder, colors=None):
    logging.info('Generating bar plot for number of filters per layer')

    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
    data = []
    for layer in tqdm(conv_layers):
        num_filters = layer.kernel.numpy().shape[-1]
        name_layer = layer.name
        data.append([name_layer, num_filters])

    df = pd.DataFrame(data, columns=['LAYER_NAME', 'NUM_FILTERS'])
    bar_plot(bar_heights=df['NUM_FILTERS'].values, bar_names=df['LAYER_NAME'].values, y_label='Num. filters',
             title='Num filters per layer', out=os.path.join(output_folder, 'filters_per_layer.png'), colors=colors)


def get_redundant_line_plot(model, output_folder, symmetric=True, colors=None):
    logging.info('Generating redundant line plot')
    redundancy_model_symm_df = get_redundancy_per_layer(model, symmetric=symmetric)
    line_plot_by_layer(redundancy_model_symm_df, x_label='Cosine similarity threshold (symmetric)',
                       y_label='Duplicates percentage (%)', title='Redundancy_symmetric',
                       out=os.path.join(output_folder, 'layers_redundancy_symmetric.png'),
                       reverse_x_axis=True, colors=colors)


def get_redundant_histogram(model, output_folder):
    out_redundancy_hist = os.path.join(output_folder, 'layer_redundancy_histogram')
    if not os.path.exists(out_redundancy_hist):
        os.makedirs(out_redundancy_hist)

    # Check out what is the total number of layers
    num_layers = len(model.layers)
    logging.info('Total number of layers: {}'.format(num_layers))
    num_total_weights = np.sum([mod.weights[0].numpy().size for mod in model.layers if 'conv' in mod.name])
    logging.info('Total number of convolutional weights: {}'.format(num_total_weights))

    # Get only convolutional layers
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]

    dist_mat = {}
    for mod in conv_layers:
        x = mod.weights[0].numpy().reshape([-1, mod.weights[0].numpy().shape[-1]]).transpose()
        dist_mat[mod.name] = pdist(x, metric='cosine')

    for key, val in dist_mat.items():
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.hist(val, bins=20, label=key)
        ax.legend(loc=2, ncol=2)
        ax.set_xlim(0, 2)
        ax.set_xlabel('Cosine distance', fontsize=26)
        ax.set_ylabel('Counts', fontsize=26)
        ax.tick_params(labelsize=28)
        plt.savefig(os.path.join(out_redundancy_hist,
                                 'redundant_hist_' + os.path.basename(output_folder) + '_' + key + '.png'), dpi=200)
        plt.close(fig=fig)


def get_tau_from_name(model_folder):
    model_name = os.path.basename(model_folder)
    t = float(model_name.split('_')[-1])
    return t


def main(argv):
    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Plot Neural survival')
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

    # Check parameters
    if FLAGS.output_folder is None:
        FLAGS.output_folder = FLAGS.model_folder

    try:
        tau = get_tau_from_name(FLAGS.model_folder)
        logging.info('Recovered tau from model name: {}'.format(tau))
    except:
        # tau=1.0
        pass
    tau = None
    output_folder = os.path.join(FLAGS.output_folder, 'plots')
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Load model
    logging.info('Loading model...')
    model_path = os.path.join(FLAGS.model_folder, 'saved_model/saved')
    model = tf.keras.models.load_model(model_path)

    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
    colors = generate_heatmap_colors(len(conv_layers))

    try:
        with open(FLAGS.layers_file, 'r') as f:
            list_of_filters = json.load(f)

        layers_of_interset = list(list_of_filters.keys())
    except:
        layers_of_interset = None

    # Make analysis
    # logging.info('Plotting weight survival')
    # get_weight_survival(model, output_folder, save_data=FLAGS.save_data)
    logging.info('Plotting filter survival')
    get_filter_survival(model, output_folder, save_data=FLAGS.save_data, tau=tau, colors=colors)
    # logging.info('Plotting filter of interest survival')
    # get_filter_survival_by_layers(model, layers_of_interset, output_folder, tau=tau, colors=colors)

    # logging.info('Plotting redundant filter analysis')
    # # # get_redundant_histogram(model, output_folder)
    # get_redundant_line_plot(model, output_folder, symmetric=True, colors=colors)
    # get_filters_per_layer(model, output_folder, colors=colors)

    logging.info('-' * 80)
    logging.info(' ' * 20 + 'Plotting finished')
    logging.info('-' * 80)


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    sns.set()
    define_app_flags()
    app.run(main)
