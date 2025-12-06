import os
import sys
import tensorflow as tf
import kerastuner as kt
from absl import app, flags
import logging

#sys.path.append(os.path.join(sys.path[0], '..'))
from mods.tuner import MyTuner, MyHyperModel
from mods.io import cfg, cfg_from_file, cfg_dump, initialise_logging, \
    define_app_flags
from mods.io_models import save_model
from mods.utils import check_gpus, limit_gpu_memory, allow_memory_growth
from mods.data.cifar_reader import load_stats


def main(argv):
    # Read config file
    cfg_from_file(FLAGS.input_file)
    # Dump config parameters
    if not os.path.exists(FLAGS.output_folder):
        os.makedirs(FLAGS.output_folder)
    cfg_dump(FLAGS.output_folder, 'config-tuner')
    # Set logging handlers
    initialise_logging(FLAGS.output_folder, cfg.LOG_FILE)

    # Train the model
    train()


def train():
    """ Rock'n'Roll with keras tuner"""
    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Tuning models for CIFAR')
    logging.info('=' * 80)
    logging.info(' ' * 17 + 'Rock\'n\'roll with keras tuner!')
    logging.info('\n')

    # Check if GPUs are available
    logging.info('Checking GPU availability...')
    check_gpus()
    allow_memory_growth()
    if FLAGS.limit_gpu_memory:
        # Use only half of the GPU memory (around 7 Gb by default)
        limit_gpu_memory()
    # Check if eager execution is enabled
    logging.info('Execution eagerly: {}'.format(tf.executing_eagerly()))

    logging.info('Loading dataset stats...')
    stats = load_stats(FLAGS.dataset_path)
    logging.info('Creating hypermodel...')
    hypermodel = MyHyperModel(depth=cfg.ARCH.DEPTH, num_classes=stats['num_prods'],
                              input_shape=(cfg.INPUT_IMAGE_SIZE[0], cfg.INPUT_IMAGE_SIZE[1], 3),
                              image_data_format=cfg.IMAGE_DATA_FORMAT)

    logging.info('Calling tuner...')
    tuner = MyTuner(
        oracle=kt.oracles.BayesianOptimization(objective=kt.Objective('test_loss', 'min'), max_trials=30),
        hypermodel=hypermodel,
        directory=os.path.join(FLAGS.output_folder, 'results'),
        project_name='tuning_cifar100_adam')

    # hp.Fixed('survival_strength', value=0.0)
    # hp.Fixed('survival_threshold', value=0.0)
    # hp.Fixed('dropout', value=0.0)
    # hp.Fixed('batch_size', value=128)

    logging.info('Searching for the best hyperparameters...')
    tuner.search(FLAGS.dataset_path)
    logging.info('Search finished!')

    best_hps = tuner.get_best_hyperparameters()[0]
    logging.info(best_hps.values)
    logging.info('Best hyperparameters!: ')
    logging.info('----------------------')
    for key, val in best_hps.values.items():
        logging.info('  ' + key + ': {}'.format(val))
    logging.info(' ')
    logging.info('Getting the best model...')
    best_model = tuner.get_best_models()[0]

    logging.info('Saving best model...')
    save_model(best_model, FLAGS.output_folder)

    logging.info('-' * 20)
    logging.info('Tuning finished')
    logging.info('_' * 20)


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)
