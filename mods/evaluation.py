import os
import numpy as np
import tensorflow as tf
import pandas as pd
import logging
import json

def define_outputs(model):
    layer_names_outputs = []
    for layer in model.layers:
        if 'conv' not in layer.name.lower():
            continue
        layer_names_outputs.append([layer.name, layer.output])

    df = pd.DataFrame(layer_names_outputs, columns=['LAYER_NAME', 'OUTPUT_TENSOR'])
    return df


def update_mean_activations(old_values, n, new_values):
    new_mean = (np.array(old_values) * n + np.array(new_values)) / (n + 1)
    return list(new_mean)


def compute_max(a):
    m = a.numpy().max(axis=0).max(axis=0)
    return m


def compute_mean(a):
    if len(a.shape) == 3:
        m = a.numpy().mean(axis=0).mean(axis=0)
    elif len(a.shape) == 1:
        m = a.numpy()
    else:
        logging.error('Shape of input tensor not supported: {}'.format(a.shape))
        m = 0
    return m


def count_neuron_activations(model, train_ds, batches_per_epoch=32, save_df=True, output_dir=None):

    activation_layers_df = define_outputs(model)
    aux_model = tf.keras.Model(inputs=model.input, outputs=list(activation_layers_df.OUTPUT_TENSOR.values))
    layer_names = activation_layers_df.LAYER_NAME.values

    n_labels = model.output.shape[-1]
    max_activations_per_layer_class_df = pd.DataFrame(
        data={lbl_i: pd.Series({l_n: [0]*model.get_layer(l_n).output_shape[-1] for l_n in layer_names}) for lbl_i in range(n_labels)})
    mean_activations_per_layer_class_df = pd.DataFrame(
        data={lbl_i: pd.Series({l_n: [0] * model.get_layer(l_n).output_shape[-1] for l_n in layer_names}) for lbl_i in
              range(n_labels)})
    n_samples_per_layer_class_df = pd.DataFrame(
        data={lbl_i: pd.Series({l_n: 0 for l_n in layer_names}) for lbl_i in range(n_labels)})

    batch_index = 0
    for train_images, train_labels in train_ds:
        if batch_index % 10 == 0:
            logging.info('Processed {} batches out of {}'.format(batch_index, batches_per_epoch))
        layer_activations = aux_model(train_images)
        for layer_name, layer_activation in zip(layer_names, layer_activations):
            for i_batch, lbl in enumerate(train_labels):
                lbl = int(lbl)
                n_samples = n_samples_per_layer_class_df[lbl].loc[layer_name]
                current_layer_act_i = layer_activation[i_batch]
                # compute max
                current_layer_act_max_i = compute_max(current_layer_act_i)
                max_act_buffer = max_activations_per_layer_class_df[lbl].loc[layer_name]
                max_act_layer_updated = update_mean_activations(max_act_buffer, n_samples, current_layer_act_max_i)
                max_activations_per_layer_class_df[lbl].loc[layer_name] = max_act_layer_updated
                # compute mean
                current_layer_act_mean_i = compute_mean(current_layer_act_i)
                mean_act_buffer = mean_activations_per_layer_class_df[lbl].loc[layer_name]
                mean_act_layer_updated = update_mean_activations(mean_act_buffer, n_samples, current_layer_act_mean_i)
                mean_activations_per_layer_class_df[lbl].loc[layer_name] = mean_act_layer_updated
                n_samples_per_layer_class_df[lbl].loc[layer_name] += 1
        batch_index += 1
        if batches_per_epoch % batch_index == 2:
            pd.to_pickle(max_activations_per_layer_class_df, os.path.join(output_dir, 'max_activations.pkl'))
            pd.to_pickle(mean_activations_per_layer_class_df, os.path.join(output_dir, 'mean_activations.pkl'))
            logging.info('Pickles saved in {}'.format(output_dir))

    pd.to_pickle(max_activations_per_layer_class_df, os.path.join(output_dir, 'max_activations.pkl'))
    pd.to_pickle(mean_activations_per_layer_class_df, os.path.join(output_dir, 'mean_activations.pkl'))


def evaluate_model(model, val_ds, save_df=True, output_dir=None):

    eval_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='eval accuracy')
    val_confs = list()
    val_top1 = list()
    labels = list()
    for val_images, val_labels in val_ds:
        val_preds = model(val_images, training=False)
        eval_accuracy(val_labels, val_preds)
        if save_df is True:
            val_confs.append(np.max(val_preds, axis=-1))
            val_top1.append(np.argmax(val_preds, axis=-1))
            labels.append(val_labels)

    logging.info('=' * 20)
    logging.info('Validation accuracy: {}'.format(eval_accuracy.result() * 100))
    logging.info('=' * 20)

    pd.Series(data={'validation_accuracy': eval_accuracy.result().numpy()})\
        .to_json(os.path.join(output_dir, 'eval_accuracy.json'), orient='index')

    if save_df is True:
        val_confs = np.concatenate(val_confs)
        val_top1 = np.concatenate(val_top1)
        labels = np.concatenate(labels)
        filename = os.path.join(output_dir, 'detail_test.pkl.gzip')
        pd.DataFrame(data={'confidence': val_confs, 'prediction': val_top1, 'gt': labels})\
            .to_pickle(filename)

    return eval_accuracy.result().numpy()
