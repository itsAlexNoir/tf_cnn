import os
import sys
import tensorflow as tf
from absl import app, flags
import logging

from tools.evaluation import count_neuron_activations
from tools.data.cifar_reader import create_dataset, load_stats
from tools.io import cfg, cfg_from_file, cfg_dump, initialise_logging, \
    define_neuron_activation_flags, load_stats
from tools.utils import check_gpus, limit_gpu_memory, allow_memory_growth


def main(argv):
    # Read config file
    cfg_from_file(FLAGS.input_file)
    cfg_dump(FLAGS.model_folder, 'config-get_activations')
    # Set logging handlers
    initialise_logging(FLAGS.model_folder, cfg.LOG_FILE)
    # Go forward
    dataset_forward()


def dataset_forward():
    """ Run a forward pass to the dataset."""
    logging.info('-' * 20)
    logging.info('Get Neuron\'s activations by go forward the dataset')
    logging.info('_' * 20)
    logging.info('\n')

    # Check if GPUs are available
    logging.info('Checking GPU availability...')
    check_gpus()
    allow_memory_growth()
    if FLAGS.limit_gpu_memory:
        # Use only half of the  GPU memory (around 7 Gb by default)
        limit_gpu_memory()
    # Check if eager execution is enabled
    logging.info('Execution eagerly: {}'.format(tf.executing_eagerly()))

    # Loading data and preparing the dataset to be used
    logging.info('Loading dataset...')
    train_ds = create_dataset(os.path.join(FLAGS.dataset_path, 'train'),
                              batch_size=cfg.TRAIN.BATCH_SIZE, buffer_size=10000, training=True)

    logging.info('Reading dataset stats')
    stats = load_stats(FLAGS.dataset_path)
    batches_per_epoch = sum(list(stats['instances_per_products']['train'].values())) / cfg.TRAIN.BATCH_SIZE
    logging.info('Batches per epoch {}'.format(batches_per_epoch))

    model_path = os.path.join(FLAGS.model_folder, 'saved_model', 'saved')
    if not os.path.exists(model_path):
        logging.info('Model does not exist in location {}'.format(model_path))
        sys.exit(-1)
    logging.info("Loading model from {} ...".format(model_path))
    model = tf.keras.models.load_model(model_path)

    logging.info('Aggregating activations ...')
    count_neuron_activations(model, train_ds, batches_per_epoch=batches_per_epoch,
                             output_dir=FLAGS.model_folder)
    logging.info('Finished')


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_neuron_activation_flags()
    app.run(main)
