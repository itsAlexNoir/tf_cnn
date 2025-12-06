import os
import tensorflow as tf
from absl import app, flags
import logging
import shutil
from tools.io import cfg, cfg_from_file, cfg_dump, initialise_logging, \
    define_plot_activation_flags, save_model_details, load_stats, save_model

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

def generate_heatmap_colors(total_colors):

    colors_rgb = []
    step = 1.0 / float(total_colors)
    for v in np.arange(0, 1.0 + step, step):
        colors_rgb.append([v, 0.0,0.0])

    return colors_rgb

def plot_neurons_per_layer(activations_df, output_dir, label_names=None, colors=None, type_aggregation='max'):

    for r in activations_df.itertuples():
        l_name = r[0]
        act = r[1:]
        # layer_output = os.path.join(output_dir, l_name)
        # if not os.path.exists(layer_output):
        #     os.makedirs(layer_output)
        plt.cla()
        plt.close()
        for lbl, label_act in enumerate(act):
            plt.plot(range(len(label_act)), label_act, color=colors[int(lbl)],
                     label=label_names[int(lbl)])

            # if label_names is not None:
            #     plt.plot(range(len(label_act)), label_act, color=colors[lbl], label=label_names[int(lbl)])
            # else:
            #     plt.plot(range(len(label_act)), label_act, color=plt.get_cmap('tab10')[int(lbl)], label=lbl)

        plt.xlabel('Filters')
        plt.ylabel('{} activation'.format(type_aggregation))
        plt.title(l_name.upper())
        plt.legend(loc='best', ncol=2, fontsize=8)
        out_layer_fig = os.path.join(output_dir, 'activations_{}.png'.format(l_name))
        plt.savefig(out_layer_fig)
        logging.info('Activations saved at {}'.format(out_layer_fig))
        plt.cla()
        plt.close()


def plot_activations_with_reference_class(activations_df, output_dir, colors, label_names, type_aggregation='max'):
    for r in activations_df.itertuples():
        l_name = r[0]

        layer_output = os.path.join(output_dir, l_name)
        if not os.path.exists(layer_output):
            os.makedirs(layer_output)

        act = r[1:]
        labels = range(len(act))
        for ref_label in labels:

            sorted_filter_indexes = np.argsort(-np.array(act[ref_label]))
            activations_sorted = np.array(act[ref_label])[sorted_filter_indexes]
            plt.cla()
            plt.close()
            for lbl, label_act in enumerate(act):
                if lbl == ref_label:
                    continue
                label_act_sorted = np.array(label_act)[sorted_filter_indexes]
                plt.plot(range(len(label_act)), label_act_sorted, color=colors[int(lbl)],
                         label=label_names[int(lbl)])

            plt.plot(range(len(activations_sorted)), activations_sorted, color='k', linewidth=3,
                     label=label_names[int(ref_label)])

            plt.xlabel('Filters sorted by {} class'.format(label_names[int(ref_label)]))
            plt.ylabel('{} activation'.format(type_aggregation))
            plt.title('{} ({})'.format(l_name.upper(), label_names[int(ref_label)]))
            plt.legend(loc='best', ncol=2, fontsize=8)
            out_layer_fig = os.path.join(layer_output, 'activations_{}_{}.png'.format(l_name, label_names[int(ref_label)]))
            plt.savefig(out_layer_fig)
            logging.info('Activations saved at {}'.format(out_layer_fig))
            plt.cla()
            plt.close()


def find_specilized_filters(activations_df, deviation=3):
    filters_interest_by_layer = {}
    for r in activations_df.itertuples():
        l_name = r[0]
        act = r[1:]
        labels = range(len(act))
        filters_interest_by_label = {}
        for ref_label in labels:
            specialized_filters_layer = {}
            for id_filter in range(len(act[0])):
                non_ref_data = []
                for lbl, label_act in enumerate(act):
                    if lbl == ref_label:
                        continue
                    non_ref_data.append(label_act[id_filter])

                mu = np.array(non_ref_data).mean()
                std = np.array(non_ref_data).std()
                ref_acts = act[ref_label][id_filter]
                if ref_acts > (mu + (deviation * std)):
                    specialized_filters_layer[id_filter] = {'mu': mu, 'std': std, 'act': ref_acts}
            filters_interest_by_label[ref_label] = specialized_filters_layer
        filters_interest_by_layer[l_name] = filters_interest_by_label
    return filters_interest_by_layer


def retrieve_filter_activations(ref_lbl, l_name, filter_i, activations_df):
    labels = activations_df.columns
    lbls = []
    acts = []
    for l in labels:
        if l == ref_lbl:
            continue

        a_l_i = activations_df[l].loc[l_name][filter_i]
        acts.append(a_l_i)
        lbls.append(l)
    return lbls, acts


def retrieve_activations_per_label(layer_activation, labels, filter_i):

    activations_filters = []
    for lbl in labels:
        a = layer_activation[lbl][filter_i]
        activations_filters.append(a)
    return activations_filters

def plot_layers_activations_with_distributions(layers_interest, activations_df, output_dir, colors, label_names,
                                            type_aggregation='max'):

    labels = activations_df.columns
    for layer_name in layers_interest:
        logging.info('Plotting activations for layer {}'.format(layer_name))
        a = activations_df.loc[layer_name]
        n_filters = len(a[0])
        layer_output = os.path.join(output_dir, layer_name)
        if not os.path.exists(layer_output):
            os.makedirs(layer_output)
        for filter_i in range(n_filters):
            activations_per_label = retrieve_activations_per_label(a, labels, filter_i)
            plt.cla()
            plt.close()
            for l in range(len(labels)):
                plt.bar(l, activations_per_label[l], color=colors[l])

            all_labels_names = [label_names[int(lbls_idx)] for lbls_idx in labels]
            plt.xticks(range(len(labels)), all_labels_names, rotation=45)
            plt.ylabel('{} activations'.format(type_aggregation))
            plt.title('layer: {} filter: {}'.format(layer_name, filter_i))

            output_path = os.path.join(layer_output,'{}_{}.png'.format(layer_name,filter_i))
            plt.savefig(output_path)
            logging.info('Plot saved at {}'.format(output_path))
            plt.cla()
            plt.close()




def plot_activations_with_distributions(activations_df, output_dir, colors, label_names, type_aggregation='max'):

    filters_interest_by_layer = find_specilized_filters(activations_df, deviation=4)

    for l_name, filters_by_label in filters_interest_by_layer.items():
        layer_output = os.path.join(output_dir, l_name)
        if not os.path.exists(layer_output):
            os.makedirs(layer_output)
        saved = False
        for ref_lbl, filter_ids in filters_by_label.items():
            for filter_i, norm_params in filter_ids.items():
                ref_act_filter_layer = activations_df[ref_lbl].loc[l_name][filter_i]
                other_labels, other_activations = retrieve_filter_activations(ref_lbl, l_name, filter_i, activations_df)
                all_labels = [ref_lbl]
                all_labels.extend(other_labels)
                all_act = [ref_act_filter_layer]
                all_act.extend(other_activations)
                plt.cla()
                plt.close()
                for l in range(len(all_labels)):
                    plt.bar(l, all_act[l], color=colors[l])

                # plt.bar(range(len(all_labels)), all_act)
                all_labels_names = [label_names[int(lbls_idx)] for lbls_idx in all_labels]
                plt.xticks(range(len(all_labels)), all_labels_names, rotation=45)
                plt.ylabel('{} activations'.format(type_aggregation))
                plt.title('class: {} layer: {} filter: {} \n mu: {:.2f} std: {:.2f} ref_act: {:.2f}'.format(
                    label_names[int(ref_lbl)], l_name, filter_i, norm_params['mu'], norm_params['std'],
                    norm_params['act']))

                off_std = float(norm_params['act']-norm_params['mu']) / float(norm_params['std'])
                output_path = os.path.join(layer_output,
                                           '{:.2f}_{}_{}_{}.png'.format(off_std, label_names[int(ref_lbl)], l_name, filter_i))
                plt.savefig(output_path)
                logging.info('Plot saved at {}'.format(output_path))
                plt.cla()
                plt.close()
                saved = True
        if not saved:
            shutil.rmtree(layer_output)


def main(argv):

    logging.info('Reading activations {}'.format(os.path.basename(FLAGS.input_file)))
    activations_df = pd.read_pickle(FLAGS.input_file)
    type_aggregation = os.path.basename(FLAGS.input_file).split('_')[0]
    output_dir = os.path.join(os.path.dirname(FLAGS.input_file), 'activation_plots_{}'.format(type_aggregation))
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    logging.info('Plotting activations per layer')

    label_names = {0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer', 5: 'dog', 6: 'frog', 7: 'horse', 8: 'ship', 9: 'truck'}
    cmap_back = sns.color_palette("bright", 10)
    # plot_neurons_per_layer(activations_df, output_dir, label_names=label_names, colors=cmap_back, type_aggregation=type_aggregation)
    #
    # out_per_class = os.path.join(output_dir, 'class_wise')
    # if not os.path.exists(out_per_class):
    #     os.makedirs(out_per_class)
    # logging.info('Plotting activations per class')
    # plot_activations_with_reference_class(activations_df, out_per_class, cmap_back, label_names,
    #                                       type_aggregation=type_aggregation)

    if FLAGS.filters_interest is None:
        out_specialized = os.path.join(output_dir, 'specialized_filters')
        if not os.path.exists(out_specialized):
            os.makedirs(out_specialized)
        logging.info('Plotting specialized filters ...')
        plot_activations_with_distributions(activations_df, out_specialized, cmap_back, label_names,
                                            type_aggregation=type_aggregation)
    else:
        logging.info('Plotting filters in layers of interest')
        with open(FLAGS.filters_interest, 'r') as f:
            filters_interest = json.load(f)

        out_specialized = os.path.join(output_dir, 'specialized_layers')
        if not os.path.exists(out_specialized):
            os.makedirs(out_specialized)
        layers_interest = list(filters_interest.keys())
        plot_layers_activations_with_distributions(layers_interest, activations_df, out_specialized, cmap_back, label_names,
                                            type_aggregation=type_aggregation)

    logging.info('Finished plotting')


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_plot_activation_flags()
    app.run(main)
