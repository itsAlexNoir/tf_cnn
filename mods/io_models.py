import os
import sys
import tensorflow as tf
import numpy as np
import logging


def save_model(model, output_path, step=None, format='pb'):
    if step is None:
        if format is 'ckpt':
            model_folder = os.path.join(output_path, 'ckpt_model')
            if not os.path.exists(model_folder):
                os.makedirs(model_folder)
            model_file = os.path.join(model_folder, 'ckpt')
            model.save_weights(model_file)
        elif format is 'pb':
            model_folder = os.path.join(output_path, 'saved_model')
            if not os.path.exists(model_folder):
                os.makedirs(model_folder)
            model_file = os.path.join(model_folder, 'saved')
            model.save(model_file, save_format='tf')
        elif format is 'hdf5':
            model_folder = os.path.join(output_path, 'h5_model')
            if not os.path.exists(model_folder):
                os.makedirs(model_folder)
            model_file = os.path.join(model_folder, 'saved_model.h5')
            model.save_weights(model_file)
        else:
            logging.error('Not supported format!')
    else:
        if format is 'hdf5':
            model_folder = os.path.join(output_path, 'h5_ckpts')
            if not os.path.exists(model_folder):
                os.makedirs(model_folder)
            model_file = os.path.join(model_folder, 'model_step_{}.h5'.format(step))
            model.save_weights(model_file, save_format='h5')
        elif format is 'pb':
            model_folder = os.path.join(output_path, 'pb_ckpts')
            if not os.path.exists(model_folder):
                os.makedirs(model_folder)
            model_file = os.path.join(model_folder, 'model_step_{}'.format(step))
            model.save(model_file, save_format='tf')

        else:
            logging.error('Format not implemented')


def load_model(src_model_folder, dst_model=None, format='pb', class_2_label_map=None, model_file=None):
    if format is 'ckpt':
        if dst_model is None:
            logging.error('You must pass a valid model.')
            sys.exit(-1)
        else:
            src_model_file = os.path.join(src_model_folder, 'ckpt')
            dst_model.load_weights(src_model_file, by_name=True)
    elif format is 'pb':
        src_model_file = os.path.join(src_model_folder, 'saved_model/saved')
        logging.info("Loading model from " + src_model_folder)
        dst_model = tf.keras.models.load_model(src_model_file)

    elif format is 'hdf5':
        src_model_file = os.path.join(src_model_folder, 'h5_model', 'saved_model.h5')
        dst_model.load_weights(src_model_file, by_name=True)

    if class_2_label_map is not None:
        logging.info('Merging last layer')
        if model_file is None:
            src_model_path = os.path.join(src_model_folder, 'saved_model/saved')
        else:
            src_model_path = os.path.join(src_model_folder, model_file)
        if not os.path.exists(src_model_path):
            logging.error('Model in pb format not found. pb format is needed to load last layer.')
            sys.exit(-1)
        src_model = tf.keras.models.load_model(src_model_path)
        dst_last_layer = dst_model.layers[-2]
        src_last_layer = src_model.layers[-2]
        for cls, lbl in class_2_label_map.items():
            dst_last_layer.weights[0][:, lbl].assign(src_last_layer.weights[0][:, cls])
            dst_last_layer.weights[1][lbl].assign(src_last_layer.weights[1][cls])

        # Check proper classification layer load
        lbl_to_class = {lbl: cls for cls, lbl in class_2_label_map.items()}
        num_filters_last_layer = src_model.layers[-2].weights[1].numpy().shape[0]
        for f_i in range(num_filters_last_layer):
            src_lbl = int(lbl_to_class[f_i])
            dst_kernel = dst_model.layers[-2].weights[0][:, f_i].numpy()
            src_kernel = src_model.layers[-2].weights[0][:, src_lbl].numpy()
            assert(np.array_equal(dst_kernel, src_kernel))

            dst_bias = dst_model.layers[-2].weights[1][f_i].numpy()
            src_bias = src_model.layers[-2].weights[1][src_lbl].numpy()
            assert(np.array_equal(dst_bias, src_bias))

    return dst_model
