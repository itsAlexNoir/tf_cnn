import tensorflow as tf
import pandas as pd
import logging

template = 'Step: {:8d} (Epoch {:4d}), Loss: {:8.3f} ' \
           '/ {:8.3f}, Accuracy: {:8.3f} / {:8.3f}'
detailed_loss_template = ' Train (CE / L2 / Neural Survival) Loss: ' \
                         '{:8.3f}, {:8.3f}, {:8.3f}) / {:8.3f}%, {:8.3f}%, {:8.3f}%'


def get_steps_per_epoch(stats_file, batch_size):
    return sum(list(stats_file['instances_per_products']['train'].values())) / batch_size


def get_class_2_label(class_2_label_file):
    class_2_label_df = pd.read_json(class_2_label_file)
    return class_2_label_df[['original_labels', 'new_labels']].set_index('original_labels').to_dict()[
            'new_labels']


def check_gpus():
    gpus = tf.config.experimental.list_physical_devices('GPU')
    logging.info("Num GPUs Available: {}".format(len(gpus)))
    for gpu in gpus:
        logging.info("GPU {} available".format(gpu))
    logging.info("GPU is built: {}".format(tf.test.is_built_with_cuda()))


def select_gpu_device(selected_gpu=0, allow_memory_growth=True):
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        # Restrict TensorFlow to only use the first GPU
        try:
            tf.config.experimental.set_visible_devices(gpus[selected_gpu], 'GPU')
            logical_gpus = tf.config.experimental.list_logical_devices('GPU')
            logging.info(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
        except RuntimeError as e:
            # Visible devices must be set before GPUs have been initialized
            print(e)
    if allow_memory_growth:
        tf.config.experimental.set_memory_growth(gpus[selected_gpu], True)


def allow_memory_growth():
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Currently, memory growth needs to be the same across GPUs
            for id, gpu in enumerate(gpus):
                tf.config.experimental.set_memory_growth(gpu, True)
                logging.info('Allowing memory growth in GPU {}'.format(id))
            logical_gpus = tf.config.experimental.list_logical_devices('GPU')
            logging.info("Physical / Logical GPUs : {} / {}".format(len(gpus), len(logical_gpus)))
        except RuntimeError as e:
            # Memory growth must be set before GPUs have been initialized
            print(e)


def limit_gpu_memory(limit=6024):
    logging.info('Limiting GPU memory to {} Mb'.format(limit))
    gpus = tf.config.experimental.list_physical_devices('GPU')
    try:
        for gpu in gpus:
            tf.config.experimental.set_virtual_device_configuration(
                gpu, [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=limit)])
    except RuntimeError as RE:
        # Virtual devices must be set before GPUs have been initialized
        print(RE)
