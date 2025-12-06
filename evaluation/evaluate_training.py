"""
Evaluation script for trained models.

This script evaluates trained models on a test dataset and logs the results.
"""

import os
import sys
from glob import glob
import tensorflow as tf
from absl import flags, app
import logging

sys.path.append(os.path.join(sys.path[0], '..'))
from mods.data.cifar_reader import create_dataset
from mods.evaluation import evaluate_model
from mods.io import cfg, cfg_from_file, cfg_dump, initialise_logging


def define_app_flags():
    flags.DEFINE_string(name='input_file', default=None, help='Path to the input file.')
    flags.DEFINE_string(name='dataset_path', default=None, help="Path to the dataset.")
    flags.DEFINE_string(name='model_folder', default=None, help='Path to the model to be evaluated')
    flags.DEFINE_string(name='wildcard', default='', help='Wildcard string for searching folders')


def main(argv):

    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Evaluate training')
    logging.info('=' * 80)

    # Read config file
    cfg_from_file(FLAGS.input_file)

    val_ds = create_dataset(os.path.join(FLAGS.dataset_path, 'test'),
                            batch_size=128, buffer_size=10000, training=False, validation=True)

    results_folder = glob(os.path.join(FLAGS.model_folder, FLAGS.wildcard))
    for folder in results_folder:
        logging.info('Entering ' + folder)
        # Dump config parameters
        cfg_dump(folder, 'config-eval')
        # Set logging handlers
        initialise_logging(folder, cfg.LOG_FILE)

        # Evaluate the model
        evaluate(folder, val_ds)


def evaluate(res_folder, data_ds):
    """
    Evaluate a trained model.

    Args:
        res_folder: Path to the folder containing the trained model.
        data_ds: Test dataset for evaluation.

    Returns:
        None. Logs evaluation metrics.
    """
    # Load model
    logging.info('Loading model...')
    model_path = os.path.join(res_folder, 'saved_model/saved')
    model = tf.keras.models.load_model(model_path)
    logging.info('Evaluating model...')
    evaluate_model(model, data_ds, save_df=True, output_dir=res_folder)


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)
