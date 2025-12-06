"""
Main training script for CNN models.

This script reads configuration files, initializes the training pipeline, and trains a CNN model using TensorFlow/Keras.
"""

import os
import tensorflow as tf
from absl import app, flags
import logging

from mods.data.reader import create_dataset
from mods.models import create_model
from mods.io import cfg, cfg_from_file, cfg_dump, initialise_logging, \
    define_app_flags, save_model_details, load_stats
from mods.utils import check_gpus
from mods.tboard import TBoard


def main(argv):
    """
    Main entry point for the training script.

    Args:
        argv: Command-line arguments passed to the script.

    This function reads the configuration file, initializes logging, and starts the training process.
    """
    # Read config file
    cfg_from_file(FLAGS.input_file)
    # Dump config parameters
    if not os.path.exists(FLAGS.output_folder):
        os.makedirs(FLAGS.output_folder)
    cfg_dump(FLAGS.output_folder, 'config-train')
    # Set logging handlers
    initialise_logging(FLAGS.output_folder, cfg.LOG_FILE)

    # Train the model
    train()


def train():
    """
    Train the CNN model.

    This function sets up the training pipeline, including data loading, model creation, and training loop.
    """
    global current_test_acc, current_train_acc
    logging.info('-' * 20)
    logging.info('Train CNN')
    logging.info('_' * 20)
    logging.info('Starting app...')
    logging.info('\n')

    # Check if GPUs are available
    logging.info('Checking GPU availability...')
    check_gpus()
    # Check if eager execution is enabled
    logging.info('Execution eagerly: {}'.format(tf.executing_eagerly()))

    # Loading data and preparing the dataset to be used
    logging.info('Loading dataset...')
    stats = load_stats(FLAGS.dataset_path)
    logging.info('Loading train...')
    train_ds = create_dataset(os.path.join(FLAGS.dataset_path, 'train'),
                              batch_size=cfg.TRAIN.BATCH_SIZE, buffer_size=10000)
    logging.info('Loading test...')
    test_ds = create_dataset(os.path.join(FLAGS.dataset_path, 'test'),
                             batch_size=cfg.TRAIN.BATCH_SIZE, buffer_size=10000)

    logging.info("Creating {} model...".format(cfg.ARCH.MODEL))
    model = create_model(cfg.ARCH, cfg.PRETRAINED_MODEL, num_classes=stats['num_prods'],
                         input_shape=(cfg.INPUT_IMAGE_SIZE[0], cfg.INPUT_IMAGE_SIZE[1], 3),
                         image_data_format=cfg.IMAGE_DATA_FORMAT,
                         num_blocks=cfg.ARCH.NUM_BLOCKS, num_filters=cfg.ARCH.OUT_FILTERS,
                         weight_decay=cfg.TRAIN.WEIGHT_DECAY,
                         dropout_rate=cfg.TRAIN.DROPOUT)

    # Save model details
    save_model_details(model, os.path.join(FLAGS.output_folder, cfg.ARCH.MODEL + '_summary.txt'))

    logging.info('Setting loss: Sparse categorical cross-entropy')
    ce_loss_object = tf.keras.losses.SparseCategoricalCrossentropy()

    logging.info('Creating optimizer: ' + cfg.TRAIN.OPTIMIZER.NAME)
    # bound_1 = int(x_train.shape[0] / params.BATCH_SIZE * params.EPOCHS * 0.5)
    # bound_2 = int(x_train.shape[0] / params.BATCH_SIZE * params.EPOCHS * 0.75)

    # boundaries = [bound_1, bound_2]
    # values = [0.01, 0.001, 0.0001]
    # learning_rate_fn = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
    #    boundaries, values)
    # lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    #     initial_learning_rate,
    #     decay_steps=58500,
    #     decay_rate=0.1,
    #     staircase=True)
    # #optimizer = tf.keras.optimizers.Adam(learning_rate=params.LR)
    # #optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate_fn, momentum=0.9)
    if cfg.TRAIN.OPTIMIZER.NAME == 'SGD':
        optimizer = tf.keras.optimizers.SGD(learning_rate=cfg.TRAIN.OPTIMIZER.LEARNING_RATE,
                                            momentum=cfg.TRAIN.OPTIMIZER.MOMENTUM,
                                            nesterov=True)

    # Select metrics
    logging.info('Selecting metrics...')
    train_loss = tf.keras.metrics.Mean(name='train_loss')
    train_ce_loss = tf.keras.metrics.Mean(name='train_ce_loss')
    train_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='train_accuracy')

    test_loss = tf.keras.metrics.Mean(name='test_loss')
    test_ce_loss = tf.keras.metrics.Mean(name='test_ce_loss')
    test_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='test_accuracy')
    model_board = TBoard(FLAGS.output_folder)

    @tf.function
    def train_step(images, labels):
        with tf.GradientTape() as tape:
            predictions = model(images, training=False)
            ce_loss = ce_loss_object(model, labels, predictions)
            regularization_loss = tf.add_n(model.losses)

        gradients = tape.gradient(ce_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        train_loss(ce_loss)
        train_ce_loss(ce_loss)
        train_accuracy(labels, predictions)

    @tf.function
    def test_step(images, labels):
        predictions = model(images, training=False)
        t_loss = ce_loss_object(labels, predictions)
        test_loss(t_loss)
        test_accuracy(labels, predictions)

    logging.info('-' * 15)
    logging.info('Starting training...\n')
    step = -1
    template = 'Step: {:8d} (Epoch {:4d}), train / test accuracy: {:8.3f} / {:8.3f}'
    model_board.start_tracing(graph_on=cfg.MONITOR.GET_MODEL_GRAPH, profiling=cfg.MONITOR.ENABLE_PROFILING )
    for epoch in range(cfg.TRAIN.EPOCHS):
        for (train_images, train_labels), (test_images, test_labels) in zip(train_ds, test_ds):
            # Update step variable
            step += 1
            train_step(train_images, train_labels)
            test_step(test_images, test_labels)
            if step == 0:
                model_board.export_trace('train_step')
            if step % cfg.DISPLAY_STEPS == 0:
                #test_step(test_images, test_labels)
                logging.info(template.format(step, epoch + 1, train_accuracy.result() * 100,
                                             test_accuracy.result() * 100))
                model_board.write_train({'Loss': train_loss.result(), 'Accuracy': train_accuracy.result()}, step=step)
                model_board.write_test({'Loss': test_loss.result(), 'Accuracy': test_accuracy.result()}, step=step)

                # Get last result values
                current_train_acc = train_accuracy.result()
                current_test_acc = test_accuracy.result()

                # Reset metrics every epoch
                train_loss.reset_states()
                test_loss.reset_states()
                train_accuracy.reset_states()
                test_accuracy.reset_states()

    logging.info('Training finished')
    logging.info('-' * 15)

    logging.info('Final train accuracy: {}'.format(current_train_acc * 100))
    logging.info('Final test accuracy: {}'.format(current_test_acc * 100))
    logging.info('-' * 20)


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)
