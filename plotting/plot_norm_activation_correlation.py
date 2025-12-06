import os
import glob
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import pickle
from scipy.spatial.distance import pdist, squareform
from absl import app, flags
import pandas as pd
from tqdm import tqdm
import json


def define_app_flags():
    flags.DEFINE_string(name='iter2_model', default=None, help='Path to the first iteration model')
    flags.DEFINE_string(name='iter1_activations', default=None, help='Path to the first iteration model')


def compute_norm(filters):

    norms = []
    num_filters = filters.shape[-1]
    for f_i in range(num_filters):
        f = filters[:, :, :, f_i]
        n = np.linalg.norm(f)
        norms.append(n)
    return np.array(norms)


def plot_and_sort_filters(model, output_model, num_layers=5):

    logging.info('Plotting and sorting filters 2nd iteration...')
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
    layers_of_interst = conv_layers[-num_layers:]

    layers_sort_index = {}
    for layer_tensor in layers_of_interst:
        layer_name = layer_tensor.name
        logging.info('Plotting filter norms for layer {}'.format(layer_name))
        output_layer_folder = os.path.join(output_model, layer_name)
        if not os.path.exists(output_layer_folder):
            os.makedirs(output_layer_folder)

        layer_filters = layer_tensor.kernel
        layer_norms = compute_norm(layer_filters)
        filters_sorted_index = np.argsort(layer_norms)
        layers_sort_index[layer_name] = filters_sorted_index

        filters_sorted = np.array(layer_norms)[filters_sorted_index]

        plt.cla()
        plt.close()
        plt.plot(range(len(filters_sorted)), filters_sorted)
        plt.xlabel('Filters ({})'.format(layer_name))
        plt.ylabel('Filters norm')
        plt.title('Filters norm ({}) "2nd Iteration'.format(layer_name))
        plt.savefig(os.path.join(output_layer_folder, 'filters_norm_sorted_2nd_iter_{}.png'.format(layer_name)))
        plt.close()
        plt.cla()

    return layers_sort_index



def plot_activations(filters_sort_by_layer, iter1_activations_file, output_model):
    logging.info('Plotting 1st iteration activations in order')
    activations_df = pd.read_pickle(iter1_activations_file)
    label_names = {0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer', 5: 'dog', 6: 'frog', 7: 'horse',
                   8: 'ship', 9: 'truck'}
    cmap_back = sns.color_palette("bright", 10)
    labels = list(activations_df.columns)
    for layer_name, filters_sort_index in filters_sort_by_layer.items():
        logging.info('plotting activations {}'.format(layer_name))
        output_layer_folder = os.path.join(output_model, layer_name)
        if not os.path.exists(output_layer_folder):
            logging.error('Folder does not exist {}'.format(output_layer_folder))
            exit(-1)

        num_filters = len(activations_df.loc[layer_name][0])
        plt.cla()
        plt.close()
        layer_labels_filters = activations_df.loc[layer_name]
        for lbl in labels:
            filters_lbls = np.array(layer_labels_filters[lbl])
            filters_lbls_sorted = filters_lbls[filters_sort_index]
            plt.plot(range(num_filters), filters_lbls_sorted, label=label_names[int(lbl)], color=cmap_back[lbl])

        plt.legend(loc='best', ncol=2)
        plt.xlabel('Filters ({})'.format(layer_name))
        plt.ylabel('Mean Max Activation (train set)')
        plt.title('Filters activations by class ({})'.format(layer_name))
        plt.savefig(os.path.join(output_layer_folder, 'filters_activations_1st_iter_{}.png'.format(layer_name)))
        plt.close()
        plt.cla()


def scatter_plot(filters_sort_by_layer, iter1_activations_file, model, output_model):
    logging.info('Scatter plot ...')
    activations_df = pd.read_pickle(iter1_activations_file)
    label_names = {0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer', 5: 'dog', 6: 'frog', 7: 'horse',
                   8: 'ship', 9: 'truck'}
    cmap_back = sns.color_palette("bright", 10)
    labels = list(activations_df.columns)
    for layer_name, filters_sort_index in filters_sort_by_layer.items():
        logging.info('scatter plot {}'.format(layer_name))
        output_layer_folder = os.path.join(output_model, layer_name)
        if not os.path.exists(output_layer_folder):
            logging.error('Folder does not exist {}'.format(output_layer_folder))
            exit(-1)

        layer_filters = model.get_layer(layer_name).kernel
        layer_filters_norms = compute_norm(layer_filters)
        layer_filters_norms_sorted = layer_filters_norms[filters_sort_index]

        plt.cla()
        plt.close()
        layer_labels_activations = activations_df.loc[layer_name]
        for lbl in labels:
            activations_lbls = np.array(layer_labels_activations[lbl])
            activations_lbls_sorted = activations_lbls[filters_sort_index]
            plt.plot(layer_filters_norms_sorted, activations_lbls_sorted, label=label_names[int(lbl)],
                     color=cmap_back[lbl])


        plt.legend(loc='best', ncol=2)
        plt.xlabel('Filter norms ({})'.format(layer_name))
        plt.ylabel('Mean Max Activation (train set)')
        plt.title('Filters activations (1st iter) vs filters norms (2nd iter) ({})'.format(layer_name))
        plt.savefig(os.path.join(output_layer_folder, 'filters_activations_vs_norms_{}.png'.format(layer_name)))
        plt.close()
        plt.cla()


def main(argv):
    '''
    :param argv: -
    :param string iter2_model: /mnt/rnd_ai_datasets2/daily_work/data/POCs/202002_death_neuron_loss/trainings/continual/second_iteration/busted/from_wd5e-4/resnet110_wd5e-2_set2of3/saved_model/saved
    :param string iter1_activations: /mnt/rnd_ai_datasets2/daily_work/data/POCs/202002_death_neuron_loss/trainings/continual/first_iteration/busted/resnet110_wd5e-4_set1of3/max_activations.pkl
    :return:
    '''

    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Plotting activations vs norms')
    logging.info('=' * 80)

    output_model = os.path.join(os.path.dirname(os.path.dirname(FLAGS.iter2_model)), 'activations_vs_norm')
    if not os.path.exists(output_model):
        os.makedirs(output_model)

    model = tf.keras.models.load_model(FLAGS.iter2_model)
    filters_sort_by_layer = plot_and_sort_filters(model, output_model, num_layers=5)
    plot_activations(filters_sort_by_layer, FLAGS.iter1_activations, output_model)
    scatter_plot(filters_sort_by_layer, FLAGS.iter1_activations, model, output_model)

    logging.info('-' * 80)
    logging.info(' ' * 20 + 'Plotting finished')
    logging.info('-' * 80)

if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)