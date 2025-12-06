import os
import random
import io
import h5py
import numpy as np
import tensorflow as tf
import logging
import json
import datetime
import glob
import hashlib
import collections
from ..io import cfg
import time
from multiprocessing import Pool
from PIL import Image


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


def _int64_feature(value):
    """Returns an int64_list from a bool / enum / int / uint."""
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def convert_image_to_tf_example(image_string, label):
    # image_shape = tf.image.decode_jpeg(image_string).shape
    # Create a dictionary with features that may be relevant.
    feature = {
        'image_raw': _bytes_feature(image_string),
        'label': _int64_feature(label)
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def get_mean_from_hdf5(file):
    images_sum = np.array([0.0, 0.0, 0.0])
    sizes = 0.0
    f = h5py.File(file, 'r')
    for key in f.keys():
        rows = int(f[key].name.split('.')[-2].split('_')[-1])
        cols = int(f[key].name.split('.')[-2].split('_')[-2])
        w, h = Image.open(io.BytesIO(f[key][()])).size
        w_ins = w / cols
        h_ins = h / rows
        for row_id in range(rows):
            for col_id in range(cols):
                box = (row_id * h_ins, col_id * w_ins,
                       (row_id + 1) * h_ins, (col_id + 1) * w_ins)
                im = np.array(Image.open(io.BytesIO(f[key][()])).crop(box=box), dtype=np.float32) / 255.0
                images_sum += np.sum(im, axis=(0, 1))
                sizes += im.size
    return images_sum, sizes


def get_dataset_mean(source_path):
    list_hdf5 = glob.glob(os.path.join(source_path, '*hdf5'))

    logging.info('Start mean calculation at ' + datetime.datetime.now().strftime('%H:%M:%S %d/%m/%Y'))
    start_time = time.time()
    with Pool(16) as pool:
        res = pool.map_async(get_mean_from_hdf5, list_hdf5)
        while not res.ready():
            time.sleep(0.01)

    end_time = time.time()
    logging.info('Finished mean calculation at ' + datetime.datetime.now().strftime('%H:%M:%S %d/%m/%Y'))
    logging.info('Calculation time: {} seconds'.format(end_time-start_time))


def get_data_stats_from_hdf5(source_path):
    list_index = glob.glob(os.path.join(source_path, '*index.txt'))
    list_images = []
    for indx in list_index:
        with open(indx, 'r') as f:
            filepath = indx.split('/')[-1]
            lines = f.readlines()
            lines = [filepath + '/' + line.replace('\n', '') for line in lines]
            list_images.append(lines)
    list_images = [item for indx in list_images for item in indx]
    # Find out the number of products
    product_ids = [item.split('/')[-1].split('.')[0] for item in list_images]
    num_prods = len(set(product_ids))
    prod_id_2_label = {val: key for key, val in enumerate(set(product_ids))}
    images_labels = {}
    for imag in list_images:
        rows = int(imag.split('.')[-2].split('_')[-1])
        cols = int(imag.split('.')[-2].split('_')[-2])
        label = prod_id_2_label[imag.split('/')[-1].split('.')[0]]
        file = imag.split('/')[0].replace('_index.txt', '.hdf5')
        hash_name = hashlib.md5(imag.encode('utf-8')).hexdigest()
        images_labels[hash_name] = {'file': file, 'filename': imag.split('/')[-1],
                                    'label': label, 'rows': rows, 'cols': cols}

    # Calculate the statistic
    dataset_stats = {'num_prods': num_prods, 'instances_per_product': dict(collections.Counter(product_ids))}
    return images_labels, dataset_stats


def get_data_stats_from_jpeg(source_path, output_path):
    folder_list = os.listdir(source_path)
    num_prods = len(folder_list)
    # Create mapping from product_id to labels
    prod_id_2_label = {val: key for key, val in enumerate(folder_list)}
    logging.info('Number of products: {}'.format(num_prods))
    dataset_stats = {'num_prods': num_prods, 'instances_per_product': {}}
    dataset_stats.update(prod_id_2_label)

    images_labels = {}
    for folder in folder_list:
        images_in_folder = glob.glob(os.path.join(source_path, folder, '*.jpg'))
        num_instances_product = len(images_in_folder)
        dataset_stats['instances_per_product'][folder] = num_instances_product
        images_labels.update(dict(zip(images_in_folder,
                                      [prod_id_2_label[folder]] * num_instances_product)))

    # Write dataset stats to file
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    with open(os.path.join(output_path, 'dataset_stats.json'), 'w') as f:
        json.dump(dataset_stats, f)

    return images_labels


def make_split(images_dict, stats, output_path, test_split=0.15, val_split=None):
    sorted_keys = list(images_dict.keys())
    random.shuffle(sorted_keys)
    total_ins = len(sorted_keys)
    test_ins = int(total_ins * test_split)
    if val_split is not None:
        val_ins = int(total_ins * val_split)
    else:
        val_ins = 0
    train_ins = total_ins - test_ins - val_ins

    stats['total_instances'] = total_ins
    stats['train_instances'] = train_ins
    stats['test_instances'] = test_ins
    stats['val_instances'] = val_ins

    with open(os.path.join(output_path, 'dataset_stats.json'), 'w') as f:
        json.dump(stats, f)

    test_indx = np.array(sorted_keys)[:test_ins]
    val_indx = np.array(sorted_keys)[test_ins:test_ins + val_ins]
    train_indx = np.array(sorted_keys)[test_ins + val_ins:]

    np.random.shuffle(test_indx)
    np.random.shuffle(train_indx)
    np.random.shuffle(val_indx)

    test_images_labels = {key: images_dict[key] for key in test_indx}
    train_images_labels = {key: images_dict[key] for key in train_indx}
    if val_split is not None:
        val_images_labels = {key: images_dict[key] for key in val_indx}
        return train_images_labels, test_images_labels, val_images_labels
    else:
        return train_images_labels, test_images_labels


def save_dataset_to_tfrecord_from_jpg(images_labels, fname):
    record_file = fname + '.tfrecord'
    start_time = datetime.datetime.now()
    logging.info('Writing tf record started at: ' + start_time.strftime("%d-%m-%Y %H:%M:%S"))
    with tf.io.TFRecordWriter(record_file) as writer:
        for filename, label in images_labels.items():
            image_string = open(filename, 'rb').read()
            tf_example = convert_image_to_tf_example(image_string, label)
            writer.write(tf_example.SerializeToString())
    end_time = datetime.datetime.now()
    writing_time = end_time - start_time
    logging.info('Writing tf record finished at: ' + end_time.strftime("%d-%m-%Y %H:%M:%S"))
    logging.info('Writing time: {}'.format(writing_time))


def save_dataset_to_tfrecord_from_hdf5(images_labels, source_path, fname):
    # Get a list of all the HDF5 files we going to work with
    list_index = glob.glob(os.path.join(source_path, '*.hdf5'))
    file_handlers = {file.split('/')[-1]: h5py.File(file, 'r') for file in list_index}

    #Set parameters for normalizing and standard the dataset
    # This values are taken from eCollection's feeder
    # With these values, DO NOT DIVIDE the images by 255!!
    #get_dataset_mean(source_path)
    pixel_mean = [94.26642719, 105.39902576, 119.93897046]
    pixel_std = [51.55755538, 49.62025612, 57.46550167]
    # Set paramters for sharding the writing
    num_instances = len(images_labels.keys())
    chunk_size = 10000
    num_chunks = int(np.ceil(num_instances / chunk_size))
    start_time = datetime.datetime.now()

    logging.info('Writing tf record for ' + fname + ' started at: ' + start_time.strftime("%d-%m-%Y %H:%M:%S"))
    for idx in range(num_chunks):
        record_file = fname + '-{:03}-{:03}.tfrecord'.format(idx+1, num_chunks)
        logging.info('Writing ' + fname + ' file shard number {} of {}'.format(idx, num_chunks))
        with tf.io.TFRecordWriter(record_file) as writer:
            for key in list(images_labels.keys())[idx * chunk_size:(idx + 1) * chunk_size]:
                image = Image.open(io.BytesIO(file_handlers[images_labels[key]['file']][images_labels[key]['filename']][()]))
                rows = images_labels[key]['rows']
                cols = images_labels[key]['cols']
                width, height = image.size
                w_ins = width / cols
                h_ins = height / rows
                for row_id in range(rows):
                    for col_id in range(cols):
                        box = (col_id * w_ins, row_id * h_ins,
                               (col_id + 1) * w_ins, (row_id + 1) * h_ins)
                        image_to_bytes = io.BytesIO()
                        image.crop(box=box).save(image_to_bytes, format='JPEG')
                        image_string = image_to_bytes.getvalue()
                        label = images_labels[key]['label']
                        tf_example = convert_image_to_tf_example(image_string, label)
                        writer.write(tf_example.SerializeToString())
                writer.flush()

    end_time = datetime.datetime.now()
    writing_time = end_time - start_time
    logging.info('Writing tfRecord for ' + fname + ' finished at: ' + end_time.strftime("%d-%m-%Y %H:%M:%S"))
    logging.info('Writing time for ' + fname + ': {}'.format(writing_time))

    # Close all HDF5 handlers
    [file.close() for file in file_handlers.values()]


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
        'image_raw': tf.io.FixedLenFeature([], tf.string),
        'label': tf.io.FixedLenFeature([], tf.int64)
    }
    parsed = tf.io.parse_single_example(example, image_feature_description)
    image = tf.io.decode_jpeg(parsed["image_raw"])
    image = _resizer(image, image_size=cfg.INPUT_IMAGE_SIZE)
    # image = _augment_helper(image)
    return image, parsed["label"]


def parse_and_transpose_fn(example):
    """Parse TFExample records and perform simple data augmentation."""
    image_feature_description = {
        'image_raw': tf.io.FixedLenFeature([], tf.string),
        'label': tf.io.FixedLenFeature([], tf.int64)
    }
    parsed = tf.io.parse_single_example(example, image_feature_description)
    image = tf.io.decode_jpeg(parsed["image_raw"])
    image = _resizer(image, image_size=cfg.INPUT_IMAGE_SIZE)
    image = tf.transpose(image, perm=[2, 0, 1])
    # image = _augment_helper(image)
    return image, parsed["label"]


def tfrecord_dataset(filename):
    buffer_size = 8 * 1024 * 1024 # 8 Mb per file
    return tf.data.TFRecordDataset(filename, buffer_size=buffer_size)


def create_dataset(dataset_path, batch_size=32, buffer_size=1024):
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
    dataset = dataset.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
    return dataset
