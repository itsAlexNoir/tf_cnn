import os
import sys
from glob import glob
import tensorflow as tf
import numpy as np
from matplotlib import cm
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import pickle
from scipy.spatial.distance import pdist, squareform
from absl import app, flags
import pandas as pd
from tqdm import tqdm
import json

from mods.utils import check_gpus, limit_gpu_memory, allow_memory_growth


def define_app_flags():
    flags.DEFINE_string(name='model_folder', default=None, help='Path to the first iteration model')
    flags.DEFINE_string(name='output_path', default=None, help='Path to the output folder')
    flags.DEFINE_boolean(name='limit_gpu_memory', default=False, help='Option to limit GPU memory use in half.')


def get_filter_evolution(model_folder, format='hdf5', threshold=1e-15):
    model_path = os.path.join(model_folder, 'saved_model/saved')
    logging.info("Loading model from " + model_path)
    model = tf.keras.models.load_model(model_path)

    # Retrieve only convolutional layers
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
    # Get total number of filters
    num_total_filters = np.sum([layer.weights[0].numpy().shape[3] for layer in conv_layers])
    # Get h5 evolution files
    filter_survival = list()

    # Get evolution files
    if format == 'pb':
        h5_over_time = glob(os.path.join(model_folder, 'pb_ckpts', 'model_step_*'))
    elif format == 'hdf5':
        h5_over_time = glob(os.path.join(model_folder, 'h5_ckpts', '*.h5'))
    else:
        logging.error('Format not supported!')
        sys.exit(-1)

    time = np.array([int(os.path.basename(file).split('.')[0].split('_')[-1]) for file in h5_over_time])
    if not os.path.exists(os.path.join(model_folder, 'cubeta_1')):
        os.makedirs(os.path.join(model_folder, 'cubeta_1'))

    for file in h5_over_time:
        logging.info('Loading snapshot ' + os.path.basename(file))
        if format == 'pb':
            model_in = tf.keras.models.load_model(file)
            model_in.save_weights(os.path.join('cubeta_1', os.path.basename(file)))
            model.load_weights(os.path.join('cubeta_1', os.path.basename(file)))
        elif format == 'hdf5':
            model.load_weights(file, by_name=True)
        else:
            logging.error('Format not supported!')
            sys.exit(-1)

        layer_survival = list()
        for mod in conv_layers:
            num_filters = mod.weights[0].numpy().shape[3]
            layer_survival.append(
                np.sum([np.linalg.norm(mod.weights[0].numpy()[:, :, :, i]) < threshold
                        for i in range(num_filters)]))

        filter_survival.append(np.sum(np.array(layer_survival), axis=0) / num_total_filters)

    return time, np.array(filter_survival)


def get_filter_evolution_per_layer(model_folder, format='hdf5', threshold=1e-15):
    model_path = os.path.join(model_folder, 'saved_model/saved')
    logging.info("Loading model from " + model_path)
    model = tf.keras.models.load_model(model_path)

    # Retrieve only convolutional layers
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
    # Crate dict for store time values
    layer_survival = {layer.name: list() for layer in conv_layers}

    # Get evolution files
    if format == 'pb':
        h5_over_time = glob(os.path.join(model_folder, 'pb_ckpts', 'model_step_*'))
    elif format == 'hdf5':
        h5_over_time = glob(os.path.join(model_folder, 'h5_ckpts', '*.h5'))
    else:
        logging.error('Format not supported!')
        sys.exit(-1)

    # Create time axis
    time = np.array([int(os.path.basename(file).split('.')[0].split('_')[-1]) for file in h5_over_time])

    for file in h5_over_time:
        logging.info('Loading snapshot ' + os.path.basename(file))
        if format == 'pb':
            #model = tf.keras.models.load_model(file)
            model_in = tf.keras.models.load_model(file)
            model_in.save_weights(os.path.join('cubeta', os.path.basename(file)))
            model.load_weights(os.path.join('cubeta', os.path.basename(file)))
        elif format == 'hdf5':
            model.load_weights(file, by_name=True)
        else:
            logging.error('Format not supported!')
            sys.exit(-1)

        for mod in conv_layers:
            num_filters = mod.weights[0].numpy().shape[3]
            layer_survival[mod.name].append(np.sum([np.linalg.norm(mod.weights[0].numpy()[:, :, :, i]) < threshold
                        for i in range(num_filters)]) / num_filters)

    return time, {key: np.array(layer) for key, layer in layer_survival.items()}


def plot_filter_evol_by_layer(time, filter_survival, output_path):
    num_layers = len(filter_survival.keys())
    reds = cm.get_cmap('Reds', num_layers)
    fig, ax = plt.subplots(figsize=(12,8))
    [ax.plot(time, val*100, label=layer, lw=3, color=reds(i)) for i, [layer, val] in enumerate(filter_survival.items())]

    ax.set_ylim([-1, 100])
    ax.tick_params(labelsize=26)
    ax.set_yticks(range(0,120,20))
    ax.set_yticklabels(['{}%'.format(i) for i in range(0, 120, 20)])
    ax.set_xlabel('Step number', fontsize=28)
    ax.set_ylabel('Death', fontsize=28)
    #ax.legend(loc='best', ncol=4, fontsize=17)
    filename = os.path.join(output_path, 'filter_evol_by_layer' + os.path.basename(output_path) + '.png')
    plt.savefig(filename, dpi=200)


def plot_filter_evol(time, filter_survival, output_path):
    fig, ax = plt.subplots(figsize=(12,8))
    ax.plot(time, filter_survival*100, lw=3)
    ax.set_ylim([-1, 100])
    ax.tick_params(labelsize=26)
    ax.set_yticks(range(0,120,20))
    ax.set_yticklabels(['{}%'.format(i) for i in range(0, 120, 20)])
    ax.set_xlabel('Step number', fontsize=28)
    ax.set_ylabel('Death', fontsize=28)
    filename = os.path.join(output_path, 'filter_evol_' + os.path.basename(output_path) + '.png')
    plt.savefig(filename, dpi=200)


def plot_density_evolution(time, filter_survival, output_path):
    mat = np.concatenate([val[:, None] for val in filter_survival.values()], axis=1)
    T, L = np.meshgrid(range(len(filter_survival.keys())), time)
    fig, ax = plt.subplots(figsize=(14, 10))
    pm = ax.pcolormesh(L, T, mat, cmap='Reds', shading='gouraud', rasterized=True)

    cbar = fig.colorbar(pm, ax=ax)
    cbar.ax.tick_params(labelsize=26)
    cbar.set_label('Survival rate', size=26)
    ax.set_xlabel('Step number', fontsize=28)
    ax.set_ylabel('Layer number', fontsize=28)
    ax.tick_params(labelsize=26)
    filename = os.path.join(output_path, 'filter_evol_density' + os.path.basename(output_path) + '.png')
    plt.savefig(filename, dpi=200)


def main(argv):
    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Plotting progress of filters')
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

    if FLAGS.output_path is None:
        output_path = os.path.join(FLAGS.model_folder, 'filter_survival_evol')
    else:
        output_path = os.path.join(FLAGS.output_path, 'filter_survival_evol')
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    logging.info('Get filter evolution...')
    time, filter_survival = get_filter_evolution(FLAGS.model_folder, format='hdf5')

    pickle.dump([time, filter_survival],
                open(os.path.join(output_path, 'filter_evol_' + os.path.basename(FLAGS.model_folder) + '.pkl'), 'wb'))

    time, filter_survival_per_layer = get_filter_evolution_per_layer(FLAGS.model_folder, format='hdf5')
    pickle.dump({'time': time, 'filter_survival': filter_survival_per_layer},
                open(os.path.join(output_path, 'filter_evol_per_layer_' + os.path.basename(FLAGS.model_folder) + '.pkl'), 'wb'))

    logging.info('-' * 80)
    logging.info(' ' * 20 + 'Plotting progress finished finished')
    logging.info('-' * 80)


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    sns.set()
    app.run(main)
