import os
import sys
import pickle
import numpy as np
import tensorflow as tf
import logging
import json
import datetime
import glob
import collections
from ..io import cfg
#import time

#################################################################################
# The following functions can be used to convert a value to a type compatible
# with tf.Example.


def _bytes_feature(value):
    """Returns a bytes_list from a string / byte."""
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()  # BytesList won't unpack a string from an EagerTensor.
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _float_feature(value):
    """Returns a float_list from a float / double."""
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))


def _float_array(value):
    """Returns a float_list from a float / double."""
    return tf.train.Feature(float_list=tf.train.FloatList(value=value))


def _int64_feature(value):
    """Returns an int64_list from a bool / enum / int / uint."""
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def convert_image_to_tf_example(image, label):
    # Create a dictionary with features that may be relevant.
    feature = {
        'image': _float_array(image),
        'label': _int64_feature(label)
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def save_dataset_to_tfrecord_from_pickle(source_path, fname, output_dir, preprocess=False):
    # Get a list of all the pickle files we going to work with
    images = dict()
    labels = dict()
    dataset_stats = dict()
    dataset_stats['instances_per_products'] = dict()
    if 'cifar-10-p' in os.path.basename(source_path):
        label = b'labels'
    elif 'cifar-100-p' in os.path.basename(source_path):
        label = b'fine_labels'
    else:
        label = b'labels'
    for mode in ['train', 'test']:
        list_index = glob.glob(os.path.join(source_path, mode, '*.pkl'))
        if len(list_index) == 0:
            logging.error('No data found in provided path: ' + source_path)
            sys.exit(1)
        data_dict = [pickle.load(open(file, 'rb'), encoding='bytes') for file in list_index]
        images[mode] = (np.concatenate([mat[b'data'] for mat in data_dict], axis=0).astype(np.float32) / 255.0).reshape([-1, 3, 32, 32]).transpose([0, 2, 3, 1])
        labels[mode] = np.concatenate([lab[label] for lab in data_dict], axis=0).astype(np.int32)
        if mode == 'train':
            dataset_stats['num_prods'] = (np.unique(labels[mode])).size
        dataset_stats['instances_per_products'][mode] = {str(key): val for key, val in dict(collections.Counter(labels[mode])).items()}

    # Write dataset stats to file
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with open(os.path.join(output_dir, 'dataset_stats.json'), 'w') as f:
        json.dump(dataset_stats, f)

    if preprocess:
        logging.info('Pre-processing dataset...')
        mean = np.mean(images['train'], axis=(0, 1, 2), keepdims=True)
        std = np.std(images['train'], axis=(0, 1, 2), keepdims=True)
        logging.info("Mean: {}".format(np.reshape(mean * 255.0, [-1])))
        logging.info("Std: {}".format(np.reshape(std * 255.0, [-1])))

    images['train'] = (images['train'] - mean) / std
    images['test'] = (images['test'] - mean) / std
    # Set parameters for sharding the writing
    for mode in ['train', 'test']:
        target_dir = os.path.join(output_dir, mode)
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)
        num_instances = images[mode].shape[0]
        chunk_size = 10000
        num_chunks = int(np.ceil(num_instances / chunk_size))
        start_time = datetime.datetime.now()

        logging.info('Writing tf record for ' + fname + '-' + mode + ' started at: ' + start_time.strftime("%d-%m-%Y %H:%M:%S"))
        for idx in range(num_chunks):
            record_file = os.path.join(target_dir, fname + '-' + mode + '-{:03}-{:03}.tfrecord'.format(idx+1, num_chunks))
            logging.info('Writing ' + fname + '-' + mode + ' file shard number {} of {}'.format(idx+1, num_chunks))
            with tf.io.TFRecordWriter(record_file) as writer:
                for key in range(idx * chunk_size, (idx + 1) * chunk_size):
                    if key >= images[mode].shape[0]:
                        continue
                    image = images[mode][key, :]
                    label = labels[mode][key]
                    tf_example = convert_image_to_tf_example(image.flatten().tolist(), label)
                    writer.write(tf_example.SerializeToString())
                    writer.flush()

        end_time = datetime.datetime.now()
        writing_time = end_time - start_time
        logging.info('Writing tfRecord for ' + fname + '-' + mode + ' finished at: ' + end_time.strftime("%d-%m-%Y %H:%M:%S"))
        logging.info('Writing time for ' + fname + '-' + mode + ' : {}'.format(writing_time))


def read_cifar_data(source_path):
    images = dict()
    labels = dict()
    dataset_stats = dict()
    dataset_stats['instances_per_products'] = dict()
    if 'cifar-10-' in os.path.basename(source_path):
        list_index = glob.glob(os.path.join(source_path, 'data_*'))
        data_dict = [pickle.load(open(file, 'rb'), encoding='bytes') for file in list_index]
        images['train'] = (np.concatenate([mat[b'data'] for mat in data_dict], axis=0).astype(np.float32) / 255.0) \
            .reshape([-1, 3, 32, 32]).transpose([0, 2, 3, 1])
        labels['train'] = np.concatenate([lab[b'labels'] for lab in data_dict], axis=0).astype(np.int32)

        file = os.path.join(source_path, 'test_batch')
        data_dict = pickle.load(open(file, 'rb'), encoding='bytes')
        images['test'] = (data_dict[b'data'].astype(np.float32) / 255.0) \
            .reshape([-1, 3, 32, 32]).transpose([0, 2, 3, 1])
        labels['test'] = np.array(data_dict[b'labels']).astype(np.int32)

    elif 'cifar-100-' in os.path.basename(source_path):
        for mode in ['train', 'test']:
            file = os.path.join(source_path, mode)
            data_dict = pickle.load(open(file, 'rb'), encoding='bytes')
            images[mode] = (np.concatenate([mat[b'data'] for mat in data_dict], axis=0).astype(np.float32) / 255.0)\
                .reshape([-1, 3, 32, 32]).transpose([0, 2, 3, 1])
            labels[mode] = np.array(data_dict[b'fine_labels']).astype(np.int32)

    # Get stats from arrays
    dataset_stats['num_prods'] = (np.unique(labels['train'])).size
    for mode in ['train', 'test']:
        dataset_stats['instances_per_products'][mode] = \
            {str(key): val for key, val in dict(collections.Counter(labels[mode])).items()}

    # # Write dataset stats to file
    # if not os.path.exists(output_dir):
    #     os.makedirs(output_dir)
    #
    # with open(os.path.join(output_dir, 'dataset_stats.json'), 'w') as f:
    #     json.dump(dataset_stats, f)

    logging.info('Pre-processing dataset...')
    mean = np.mean(images['train'], axis=(0, 1, 2), keepdims=True)
    std = np.std(images['train'], axis=(0, 1, 2), keepdims=True)
    logging.info("Mean pixel value (per channel): {}".format(np.reshape(mean * 255.0, [-1])))
    logging.info("Std pixel value (per channel): {}".format(np.reshape(std * 255.0, [-1])))

    images['train'] = (images['train'] - mean) / std
    images['test'] = (images['test'] - mean) / std

    return images, labels, dataset_stats


def load_stats(source_path):
    return json.load(open(os.path.join(source_path, 'dataset_stats.json'), 'r'))

def create_datasets_from_arrays(images, labels, batch_size=32, buffer_size=1024):
    # Name train / test datasets
    x_train = images["train"]
    y_train = labels["train"]
    x_test = images["test"]
    y_test = labels["test"]

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(buffer_size).batch(batch_size)
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(batch_size)

    return train_ds, test_ds


# def _cropper_resizer(image, rows, cols, row_id, col_id, image_size):
#     boxes = [[row_id / rows, col_id / cols, (row_id + 1) / rows, (col_id + 1) / cols]]
#     #imm = tf.reshape(image, [1, image.shape[0], image.shape[1], image.shape[2]] )
#     image = tf.image.crop_and_resize(image[None, :, :, :], boxes=boxes, box_indices=[0],
#                                      crop_size=image_size, method='bilinear')
#     return image[0, :, :, :]
#     #return tf.reshape(image, (image_size[0], image_size[1], 3))


def _resizer(image, image_size):
    # Set parameters for normalizing and standard the dataset
    # This values are taken from eCollection's feeder
    # With these values, DO NOT DIVIDE the images by 255!!
    # get_dataset_mean(source_path)
    pixel_mean = [94.26642719, 105.39902576, 119.93897046]
    pixel_std = [51.55755538, 49.62025612, 57.46550167]
    im = tf.image.resize(image, size=image_size)
    return (im - pixel_mean) / pixel_std


def parse_fn(example):
    """Parse TFExample records and perform simple data augmentation."""
    image_feature_description = {
        'image': tf.io.FixedLenFeature(shape=np.prod(cfg.INPUT_IMAGE_SIZE)*3, dtype=tf.float32),
        'label': tf.io.FixedLenFeature([], tf.int64)
    }
    parsed = tf.io.parse_single_example(example, image_feature_description)
    image = tf.reshape(parsed["image"], shape=(cfg.INPUT_IMAGE_SIZE[0], cfg.INPUT_IMAGE_SIZE[1], 3))
    #image = _resizer(image, image_size=cfg.INPUT_IMAGE_SIZE)
    # image = _augment_helper(image)
    return image, parsed["label"]


def parse_and_transpose_fn(example):
    """Parse TFExample records and perform simple data augmentation."""
    image_feature_description = {
        'image': tf.io.FixedLenFeature(shape=np.prod(cfg.INPUT_IMAGE_SIZE)*3, dtype=tf.float32),
        'label': tf.io.FixedLenFeature([], tf.int64)
    }
    parsed = tf.io.parse_single_example(example, image_feature_description)
    image = tf.reshape(parsed["image"], shape=(cfg.INPUT_IMAGE_SIZE[0], cfg.INPUT_IMAGE_SIZE[1], 3))
    #image = _resizer(image, image_size=cfg.INPUT_IMAGE_SIZE)
    image = tf.transpose(image, perm=[2, 0, 1])
    # image = _augment_helper(image)
    return image, parsed["label"]


def tfrecord_dataset(filename):
    buffer_size = 8 * 1024 * 1024 # 8 Mb per file
    return tf.data.TFRecordDataset(filename, buffer_size=buffer_size)


def create_dataset(dataset_path, batch_size=32, buffer_size=1024, training=False, validation=False):
    files = tf.data.Dataset.list_files(os.path.join(dataset_path, '*.tfrecord'))
    dataset = files.interleave(
        tfrecord_dataset, cycle_length=32,
        num_parallel_calls=tf.data.experimental.AUTOTUNE)
    dataset = dataset.shuffle(buffer_size=buffer_size)
    if cfg.IMAGE_DATA_FORMAT == 'channels_first':
        dataset = dataset.map(map_func=parse_and_transpose_fn,
                              num_parallel_calls=tf.data.experimental.AUTOTUNE)
    else:
        dataset = dataset.map(map_func=parse_fn,
                              num_parallel_calls=tf.data.experimental.AUTOTUNE)

    dataset = dataset.batch(batch_size=batch_size)
    if training is False and validation is False:
        dataset = dataset.repeat()
    dataset = dataset.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    return dataset
