import os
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


def define_app_flags():
    flags.DEFINE_string(name='benchmark_folder', default=None, help='Path to the benchmark model')
    flags.DEFINE_string(name='ours_folder', default=None, help='Path to the model we want to compare our model with')


def load_models(models_path_to_compare):

    models = {}
    for model_name, root_model_path, in models_path_to_compare.items():
        model_path = os.path.join(root_model_path, 'saved_model/saved')
        models[model_name] = tf.keras.models.load_model(model_path)
    return models


def compute_death_in_layer(mod):

    num_filters = mod.weights[0].numpy().shape[3]

    filters_under = []
    thresholds = []
    axis = np.logspace(-2, 0, 15)
    for val in axis:
        filters_under_thresh = 0
        for i in range(num_filters):
            f_i = mod.weights[0].numpy()[:, :, :, i]
            norm_f_i = np.linalg.norm(f_i)
            if norm_f_i < val:
                filters_under_thresh += 1
        p_filters_under = float(filters_under_thresh) / float(num_filters) * 100
        filters_under.append(p_filters_under)
        thresholds.append(val)
    return [mod.name, filters_under, thresholds]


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


def line_plot_by_layer(df, x_label='', y_label='', title='', out='', reverse_x_axis=False, x_log=False):

    if not os.path.exists(out):
        os.makedirs(out)

    model_names = list(df.keys())
    layer_names = df[model_names[0]]['LAYER_NAME'].unique()
    for layer in layer_names:
        plt.close()
        for model_name in model_names:
            x_axis = df[model_name].query('LAYER_NAME == "{}"'.format(layer))['THRESHOLDS'].values[0]
            y_axis = df[model_name].query('LAYER_NAME == "{}"'.format(layer))['PERCENTAGE_FILTERS'].values[0]

            if reverse_x_axis:
                x_ticks = list(map(lambda x: '{:.2f}'.format(x), x_axis))
                x_axis = 1 - np.array(x_axis)
            if x_log:
                plt.semilogx(x_axis, y_axis, 'o-', label=model_name)
            else:
                plt.plot(x_axis, y_axis, 'o-', label=model_name)

        if reverse_x_axis:
            # x_red_axis = [x_axis[i] for i in range(len(x_axis)) if i % 4 == 0]
            # x_red_tick_axis = [x_ticks[i] for i in range(len(x_axis)) if i % 4 == 0]
            # plt.xticks(x_red_axis, x_red_tick_axis)
            plt.xticks(x_axis, x_ticks)
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        # plt.ylim([-1,100])
        plt.title('{} ({})'.format(layer, title))
        plt.legend()
        output_path = os.path.join(out, '{}_{}.png'.format(layer.lower(), title.lower()))
        plt.savefig(output_path)
        logging.info('Line plot saved at {}'.format(output_path))
        plt.close()


def plot_filters_histogram(models_to_compare, output_path):

    model_names = list(models_to_compare.keys())
    layers = list(models_to_compare[model_names[0]].layers)

    output_layers = os.path.join(output_path, 'layers_neurons')
    if not os.path.exists(output_layers):
        os.makedirs(output_layers)

    for i in range(len(layers)):
        if 'conv' not in layers[i].name and 'kernel' not in layers[i].name:
            continue

        layer_name = ''
        norm_filters_by_model = {}
        all_filters_norm_layer = []
        for mod_name in model_names:
            num_filters = models_to_compare[mod_name].layers[i].kernel.numpy().shape[3]
            norms_model = []
            for j in range(num_filters):
                f_i = models_to_compare[mod_name].layers[i].kernel.numpy()[:, :, :, j]
                norm_f_i = np.linalg.norm(f_i)
                norms_model.append(norm_f_i)
            norm_filters_by_model[mod_name] = norms_model
            all_filters_norm_layer.extend(norms_model)

        plt.cla()
        bin_vals, bin_edges, _ = plt.hist(all_filters_norm_layer)
        plt.close()
        for mod_name in model_names:
            w_norms = norm_filters_by_model[mod_name]
            plt.hist(w_norms, bins=bin_edges, label=mod_name, alpha=0.6)
            layer_name += '{}_'.format(models_to_compare[mod_name].layers[i].name)

        plt.legend()
        plt.xlabel('Norm weights')
        plt.title(layer_name)
        plt.savefig(os.path.join(output_layers, '{}_norm_weights.png'.format(layers[i].name)))
        plt.close()


def plot_weights_histogram(models_to_compare, output_path):

    model_names = list(models_to_compare.keys())
    layers = list(models_to_compare[model_names[0]].layers)

    output_layers = os.path.join(output_path, 'layers_weights')
    if not os.path.exists(output_layers):
        os.makedirs(output_layers)


    for i in range(len(layers)):
        if 'conv' not in layers[i].name:
            continue


        layer_name = ''
        weights_by_model = {}
        all_weights_layer = []
        for mod_name in model_names:
            w = models_to_compare[mod_name].layers[i].weights[0].numpy().reshape(-1)
            weights_by_model[mod_name] = w
            all_weights_layer.extend(w)

        plt.cla()
        bin_vals, bin_edges,_ = plt.hist(all_weights_layer)
        plt.close()
        for mod_name in model_names:
            w = weights_by_model[mod_name]
            plt.hist(w, bins=bin_edges, label=mod_name, alpha=0.6)
            layer_name += '{}_'.format(models_to_compare[mod_name].layers[i].name)

        plt.legend()
        plt.xlabel('Weights magnitudes')
        plt.title(layer_name)
        plt.savefig(os.path.join(output_layers, '{}_weights.png'.format(layers[i].name)))
        plt.close



def compute_death_and_redundancy(models_to_compare):

    death_by_layer = {}
    redundancy_by_layer = {}
    redundancy_by_layer_symm = {}
    for model_name, model in models_to_compare.items():

        # Get only convolutional layers
        conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
        data_death = []
        data_redundancy = []
        data_redundancy_symm = []
        for mod in tqdm(conv_layers):

            data_death_layer = compute_death_in_layer(mod)
            data_death.append(data_death_layer)

            data_redundancy_layer = compute_redundancy_in_layer(mod)
            data_redundancy.append(data_redundancy_layer)

            data_redundancy_layer_symm = compute_redundancy_in_layer(mod, symmetric=True)
            data_redundancy_symm.append(data_redundancy_layer_symm)

        death_model_df = pd.DataFrame(data_death, columns=['LAYER_NAME', 'PERCENTAGE_FILTERS', 'THRESHOLDS'])
        death_by_layer[model_name] = death_model_df

        redundancy_model_df = pd.DataFrame(data_redundancy, columns=['LAYER_NAME', 'PERCENTAGE_FILTERS', 'THRESHOLDS'])
        redundancy_by_layer[model_name] = redundancy_model_df

        redundancy_model_symm_df = pd.DataFrame(data_redundancy_symm, columns=['LAYER_NAME', 'PERCENTAGE_FILTERS', 'THRESHOLDS'])
        redundancy_by_layer_symm[model_name] = redundancy_model_symm_df

    return death_by_layer, redundancy_by_layer, redundancy_by_layer_symm


def compare_and_plot_death_redundancy(models_path_to_compare, output_path):

    models_to_compare = load_models(models_path_to_compare)
    plot_filters_histogram(models_to_compare, output_path)
    plot_weights_histogram(models_to_compare, output_path)

    death_by_layer, redundancy_by_layer, redundancy_by_layer_symm = compute_death_and_redundancy(models_to_compare)
    line_plot_by_layer(death_by_layer, x_label='Norm neuron', y_label='Percentage per layer (%)', title='Death',
                       out=os.path.join(output_path, 'layers_death'), x_log=True)

    line_plot_by_layer(redundancy_by_layer, x_label='Cosine similarity threshold', y_label='Duplicates percentage (%)',
                       title='Redundancy', out=os.path.join(output_path, 'layers_redundancy'), reverse_x_axis=True)
    line_plot_by_layer(redundancy_by_layer_symm, x_label='Cosine similarity threshold (symmetric)',
                       y_label='Duplicates percentage (%)', title='Redundancy_symmetric',
                       out=os.path.join(output_path, 'layers_redundancy_symmetric'),
                       reverse_x_axis=True)





def compare_accuracies(models_path_to_compare):

    for model_name, model_path in models_path_to_compare.items():

        results_path = os.path.join(model_path, 'detail_test.pkl.gzip')
        results = pd.read_pickle(results_path)
        corrects = len(results.query('prediction == gt'))
        acc = float(corrects) / float(len(results))
        logging.info('Accuracy {} {:.2f}'.format(model_name, acc))


def plot_multiple_egraphs(egraphs_to_plot, title, path_alg_output):

    plt.clf()
    fig, ax = plt.subplots()
    off_set = +1
    for name_model, egraph_data in egraphs_to_plot.items():
        df = egraph_data['df']
        acc_auc = egraph_data['auc_acc']
        op_th = egraph_data['optimal_threshold']
        op_ws = egraph_data['optimal_worksaved']
        op_acc = egraph_data['optimal_acc']
        df.plot(ax=ax, kind="line", x="ws", y="ac", label='{}: auc:{:.2f}'.format(name_model, acc_auc))

        # plt.annotate('{:.2f}'.format(op_th),  # this is the text
        #              (op_ws, op_acc),  # this is the point to label
        #              textcoords="offset points",  # how to position the text
        #              xytext=(0, 10 * off_set),  # distance from text to points (x,y)
        #              ha='center')
        plt.plot(op_ws, op_acc, '*')
        off_set *= -1
    plt.xlim([0.0, 1.0])
    # plt.ylim([0.0, 1.0])
    plt.xlabel("Work saved")
    plt.ylabel("Accuracy work saved")
    plt.legend(loc="best")
    plt.grid(True, ls="-.")
    plt.title(title)
    if path_alg_output is not None:
        plt.savefig(path_alg_output)
        logging.info('E-graph saved at {}'.format(path_alg_output))
    plt.clf()


def calculate_threshold_for_work_saved(all_pd, w_s):

    total_entries = len(all_pd)
    n_entries_ws = int(w_s*total_entries)
    all_pd_sort = all_pd.sort_values(by=['confidence'], ascending=False)
    ws_df = all_pd_sort.head(n_entries_ws)
    t = ws_df.tail(1).confidence.values[0]
    return t, ws_df


def compute_accuracy(data_pd):

    n_correct = len(data_pd.query('gt == prediction'))
    n_incorrect = len(data_pd.query('gt != prediction'))
    acc = float(n_correct) / float(n_correct + n_incorrect + 1e-10)
    return acc, n_correct, n_incorrect


def create_egraph_df(df):

    data = []
    best_acc = -1.0
    opt_work_saved = -1.0
    opt_th = None
    thresholds_worksaved = {}
    acc_sum = 0
    step = 0.01
    for w_s in np.arange(0.01, 1.01, step):
        t, ws_pd = calculate_threshold_for_work_saved(df, w_s)
        acc, n_c, n_i = compute_accuracy(ws_pd)
        acc_sum += (acc * step)
        data.append([t, w_s, acc])
        thresholds_worksaved[w_s] = t
        if opt_th is None or (acc > 0.9 and (w_s > opt_work_saved or best_acc == -1.0)):
            best_acc = acc
            opt_th = t
            opt_work_saved = w_s

    df_rs = pd.DataFrame(data, columns=['th', 'ws', 'ac'])
    return {'df': df_rs, 'optimal_acc': best_acc, 'optimal_threshold': opt_th, 'optimal_worksaved': opt_work_saved,
            'th_ws': thresholds_worksaved, 'auc_acc': acc_sum}


def compare_separability(models_path_to_compare, output_path):
    logging.info('Computing separability graphs')
    egraphs_to_plot = {}
    for model_name, model_path in models_path_to_compare.items():

        results_path = os.path.join(model_path, 'detail_test.pkl.gzip')
        results = pd.read_pickle(results_path)
        egraph_data = create_egraph_df(results)
        egraphs_to_plot[model_name] = egraph_data
        logging.info('\t Method {}'.format(model_name))
        logging.info('\t\t - Acc opt: {:.2f}'.format(egraph_data['optimal_acc']))
        logging.info('\t\t - Worksaved opt: {:.2f}'.format(egraph_data['optimal_worksaved']))
        logging.info('\t\t - Threshold opt: {:.2f}'.format(egraph_data['optimal_threshold']))

    path_alg_output = os.path.join(output_path, 'egraph_comparison.png')
    plot_multiple_egraphs(egraphs_to_plot, 'e-graph', path_alg_output)


def main(argv):
    '''
    :param argv: -
    :param string benchmark_folder: /mnt/rnd_ai_datasets2/daily_work/data/POCs/death_neuron_loss/trainings/baseline_lr01_wd5e-4_v2
    :param string ours_folder: /mnt/rnd_ai_datasets2/daily_work/data/POCs/death_neuron_loss/trainings/lr01_wd5e-4_str5e-4_thres1e-1
    :return: 
    '''
    
    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Comparing benchmark')
    logging.info('=' * 80)

    output_path = os.path.join(FLAGS.ours_folder, 'benchmark_comparison')
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    models_path_to_compare = {'Benchmark': FLAGS.benchmark_folder, 'Ours': FLAGS.ours_folder}

    # Make analysis
    # compare_and_plot_death_redundancy(models_path_to_compare, output_path)
    compare_accuracies(models_path_to_compare)
    compare_separability(models_path_to_compare, output_path)

    logging.info('-' * 80)
    logging.info(' ' * 20 + 'Comparison finished')
    logging.info('-' * 80)


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    sns.set()
    define_app_flags()
    app.run(main)
