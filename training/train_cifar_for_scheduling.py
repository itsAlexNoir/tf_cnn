import os
import sys
import numpy as np
import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow.keras.mixed_precision import experimental as mixed_precision
from absl import app, flags
import logging
import pandas as pd

from mods.data.cifar_reader import create_dataset, load_stats
from mods.models import create_resnet_model, create_keras_app_model
from mods.io import cfg, cfg_from_file, cfg_dump, initialise_logging, \
    define_app_flags, save_model_details, load_stats
from mods.io_models import save_model, load_model
from mods.utils import check_gpus, limit_gpu_memory, allow_memory_growth, get_steps_per_epoch,\
    get_class_2_label, template, detailed_loss_template
from mods.metrics import Metrics
from mods.tboard import TBoard
from mods.regularization import estimate_survival_l2_losses
from mods.evaluation import evaluate_model


def main(argv):
    # Read config file
    cfg_from_file(FLAGS.input_file)
    # Dump config parameters
    FLAGS.output_folder = '/mnt/rnd_ai_datasets2/daily_work/data/POCs/202002_death_neuron_loss/trainings/continual/fourth_phase/hyperparameters/2/' + FLAGS.output_folder
    if not os.path.exists(FLAGS.output_folder):
        os.makedirs(FLAGS.output_folder)

    cfg.INPUT.INPUT_FILE = FLAGS.input_file
    cfg.INPUT.DATASET_PATH = FLAGS.dataset_path
    cfg.INPUT.OUTPUT_FOLDER = FLAGS.output_folder
    cfg.INPUT.MODEL_FOLDER = FLAGS.model_folder
    cfg.INPUT.LIMIT_GPU = FLAGS.limit_gpu_memory
    cfg.INPUT.FILTERS_PATH = FLAGS.filters_path
    cfg.INPUT.WEIGHT_DECAY = FLAGS.weight_decay
    cfg.INPUT.SURVIVAL_STRENGTH = FLAGS.survival_strength
    cfg.INPUT.SURVIVAL_TRHESHOLD = FLAGS.survival_threshold

    cfg_dump(FLAGS.output_folder, 'config-train')
    # Set logging handlers
    initialise_logging(FLAGS.output_folder, cfg.LOG_FILE)

    # Train the model
    train()


def train():
    """ Run a training using a tf.keras app."""
    logging.info('-' * 20)
    logging.info(' ' * 5 + 'Train CIFAR')
    logging.info('_' * 20)
    logging.info('Starting app...')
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

    if cfg.MIXED_PRECISION:
        logging.info('Setting mixed precision policy...')
        policy = mixed_precision.Policy('mixed_float16')
        mixed_precision.set_policy(policy)
        logging.info('Compute dtype: %s' % policy.compute_dtype)
        logging.info('Variable dtype: %s' % policy.variable_dtype)

    surv_df = pd.read_pickle('/mnt/rnd_ai_datasets2/daily_work/data/POCs/202002_death_neuron_loss/trainings/continual/fourth_phase/hyperparameters/df_dir/surv_table2.pkl')

    df = surv_df[surv_df['val_acc'].isnull()==True]
    indx = np.random.choice(df.index, 1)
    weight_decay = df.loc[indx[0], 'weight_decay']
    survival_strength = df.loc[indx[0], 'strength']
    survival_threshold = df.loc[indx[0], 'threshold']
    l2_for_model = weight_decay

    logging.info('Weight decay: {}'.format(weight_decay))
    logging.info('Strength: {}'.format(survival_strength))
    logging.info('Threshold: {}'.format(survival_threshold))


    # if FLAGS.filters_path is not None:
    #     with open(FLAGS.filters_path, 'r') as f:
    #         list_of_filters = json.load(f)
    #     path_progress_filters = os.path.join(FLAGS.output_folder, 'filters_progress')
    #     if not os.path.exists(path_progress_filters):
    #         os.makedirs(path_progress_filters)

    # Check if some of the parameters have been introduced as parameters
    # if FLAGS.weight_decay is None:
    #     weight_decay = cfg.TRAIN.WEIGHT_DECAY
    # else:
    #     weight_decay = FLAGS.weight_decay
    # if cfg.TRAIN.OPTIMIZER.NAME == 'AdamW':
    #     l2_for_model = weight_decay #0.0
    # else:
    #     l2_for_model = weight_decay
    #
    # if FLAGS.survival_strength is None:
    #     survival_strength = cfg.TRAIN.SURVIVAL_STRENGTH
    # else:
    #     survival_strength = FLAGS.survival_strength
    # if FLAGS.survival_threshold is None:
    #     survival_threshold = cfg.TRAIN.SURVIVAL_THRESHOLD
    # else:
    #     survival_threshold = FLAGS.survival_threshold

    # Loading data and preparing the dataset to be used
    logging.info('Loading dataset...')
    stats = load_stats(FLAGS.dataset_path)
    logging.info('Loading train...')
    train_ds = create_dataset(os.path.join(FLAGS.dataset_path, 'train'),
                              batch_size=cfg.TRAIN.BATCH_SIZE, buffer_size=10000, training=True)
    logging.info('Loading test...')
    test_ds = create_dataset(os.path.join(FLAGS.dataset_path, 'test'),
                             batch_size=cfg.TRAIN.BATCH_SIZE, buffer_size=10000, training=False)
    logging.info('Loading val...')
    val_ds = create_dataset(os.path.join(FLAGS.dataset_path, 'test'),
                            batch_size=cfg.TRAIN.BATCH_SIZE, buffer_size=10000, training=False, validation=True)

    logging.info('=' * 30)
    logging.info('Creating model...')
    if cfg.ARCH.MODEL in ['resnetv1', 'resnetv2']:
        model = create_resnet_model(version='v2', num_classes=stats['num_prods'], depth=cfg.ARCH.DEPTH,
                                    input_shape=(cfg.INPUT_IMAGE_SIZE[0], cfg.INPUT_IMAGE_SIZE[1], 3),
                                    image_data_format=cfg.IMAGE_DATA_FORMAT,
                                    weight_decay=l2_for_model,
                                    dropout_rate=cfg.TRAIN.DROPOUT,
                                    survival_strength=survival_strength, survival_threshold=survival_threshold)
    else:
        model = create_keras_app_model(cfg.ARCH, pretrained_model=None, num_classes=stats['num_prods'],
                                       input_shape=(cfg.INPUT_IMAGE_SIZE[0], cfg.INPUT_IMAGE_SIZE[1], 3),
                                       image_data_format=cfg.IMAGE_DATA_FORMAT, weight_decay=l2_for_model,
                                       dropout_rate=cfg.TRAIN.DROPOUT)

    if FLAGS.model_folder is not None:
        if not os.path.exists(FLAGS.model_folder):
            logging.error('Model folder does not exists!')
            logging.info('Starting from scratch...')
        else:
            logging.info("Loading model...")
            class_2_label_file = os.path.join(FLAGS.dataset_path, 'class_2_labels.json')
            if os.path.exists(class_2_label_file):
                class_2_label_map = get_class_2_label(class_2_label_file)
                model = load_model(FLAGS.model_folder, dst_model=model, class_2_label_map=class_2_label_map)
            else:
                model = load_model(FLAGS.model_folder, dst_model=model)

    # Save model details
    save_model_details(model, os.path.join(FLAGS.output_folder, cfg.ARCH.MODEL))
    logging.info('=' * 30)

    # Set loss
    logging.info('Setting loss: Sparse categorical cross-entropy')
    ce_loss_object = tf.keras.losses.SparseCategoricalCrossentropy()
    # Set optimizer
    logging.info('=' * 30)
    logging.info('Creating optimizer: ' + cfg.TRAIN.OPTIMIZER.NAME)
    steps_per_epochs = get_steps_per_epoch(stats, cfg.TRAIN.BATCH_SIZE)
    decay_steps = cfg.TRAIN.OPTIMIZER.LR_DECAY_EPOCHS * steps_per_epochs

    if cfg.TRAIN.OPTIMIZER.LR_SCHEDULE == 'exponential':
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            cfg.TRAIN.OPTIMIZER.LEARNING_RATE,
            decay_steps=decay_steps,
            decay_rate=cfg.TRAIN.OPTIMIZER.LR_DECAY,
            staircase=True)
    elif cfg.TRAIN.OPTIMIZER.LR_SCHEDULE == 'piecewise':
        steps_boundaries = [int(steps_per_epochs * epoch) for epoch in cfg.TRAIN.OPTIMIZER.EPOCH_BOUNDARIES]
        lr_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
            steps_boundaries, cfg.TRAIN.OPTIMIZER.LR_BOUNDARIES)

    if cfg.TRAIN.OPTIMIZER.LR_SCHEDULE is None:
        learning_rate = cfg.TRAIN.OPTIMIZER.LEARNING_RATE
    else:
        learning_rate = lr_schedule

    if cfg.TRAIN.OPTIMIZER.NAME == 'SGD':
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate,
                                            momentum=cfg.TRAIN.OPTIMIZER.MOMENTUM,
                                            nesterov=cfg.TRAIN.OPTIMIZER.NESTEROV)
    elif cfg.TRAIN.OPTIMIZER.NAME == 'Adam':
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif cfg.TRAIN.OPTIMIZER.NAME == 'AdamW':
        optimizer = tfa.optimizers.AdamW(learning_rate=learning_rate,
                                         weight_decay=weight_decay)
    else:
        logging.error('No optimizer implemented yet!')
        sys.exit(1)
    logging.info('=' * 30)

    # Check if the training can be with mixed precision
    if cfg.MIXED_PRECISION:
        optimizer = mixed_precision.LossScaleOptimizer(optimizer, loss_scale='dynamic')

    # Select metrics
    logging.info('Selecting metrics...')
    metrics_to_log = ['train_accuracy', 'test_accuracy',
                      'train_loss', 'test_loss', 'train_ce_loss', 'test_ce_loss',
                      'train_l2_loss', 'test_l2_loss',
                      'train_survival_loss', 'test_survival_loss',
                      'train_regularization_loss', 'test_regularization_loss']
    logging.info('Creating metrics objects...')
    metrics = Metrics(metrics_to_log)
    model_board = TBoard(FLAGS.output_folder)
    logging.info('=' * 30)

    logging.info('Creating checkpoint...')
    ckpt = tf.train.Checkpoint(step=tf.Variable(0), optimizer=optimizer, net=model)
    manager = tf.train.CheckpointManager(ckpt, os.path.join(FLAGS.output_folder, 'ckpts'), max_to_keep=3)

    @tf.function
    def train_step(images, labels):
        with tf.GradientTape() as tape:
            predictions = model(images, training=True)
            ce_loss = ce_loss_object(labels, predictions)
            regularization_loss = tf.add_n(model.losses)
            if cfg.MIXED_PRECISION:
                scaled_ce_loss = optimizer.get_scaled_loss(ce_loss)
                total_loss = tf.add_n([scaled_ce_loss, regularization_loss])
            else:
                total_loss = tf.add_n([ce_loss, regularization_loss])
        l2_loss, survival_loss = estimate_survival_l2_losses(model, wd=weight_decay,
                                                            strength=survival_strength,
                                                            threshold=survival_threshold)
        if cfg.MIXED_PRECISION:
            scaled_gradients = tape.gradient(total_loss, model.trainable_variables)
            gradients = optimizer.get_unscaled_gradients(scaled_gradients)
        else:
            gradients = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        metrics.put('train_loss', total_loss)
        metrics.put('train_ce_loss', ce_loss)
        metrics.put('train_regularization_loss', regularization_loss)
        metrics.put('train_l2_loss', l2_loss)
        metrics.put('train_survival_loss', survival_loss)
        metrics.put_acc('train_accuracy', labels, predictions)

    @tf.function
    def test_step(images, labels):
        predictions = model(images, training=False)
        t_ce_loss = ce_loss_object(labels, predictions)
        t_regularization_loss = tf.add_n(model.losses)
        t_total_loss = tf.add_n([t_ce_loss, t_regularization_loss])
        t_l2_loss, t_survival_loss = estimate_survival_l2_losses(model, wd=weight_decay,
                                                                strength=survival_strength,
                                                                threshold=survival_threshold)
        metrics.put('test_loss', t_total_loss)
        metrics.put('test_ce_loss', t_ce_loss)
        metrics.put('test_regularization_loss', t_regularization_loss)
        metrics.put('test_l2_loss', t_l2_loss)
        metrics.put('test_survival_loss', t_survival_loss)
        metrics.put_acc('test_accuracy', labels, predictions)

    # Prepare training
    logging.info('Checking if previous checkpoint is available...')
    ckpt.restore(manager.latest_checkpoint)
    if manager.latest_checkpoint:
        logging.info("Restored from {}".format(manager.latest_checkpoint))
    else:
        logging.info("Starting training from beginning.")

    logging.info('-' * 15)
    logging.info('Starting training...\n')
    step = -1
    model_board.start_tracing(graph_on=cfg.MONITOR.GET_MODEL_GRAPH, profiling=cfg.MONITOR.ENABLE_PROFILING)

    # @tf.function
    # def save_filters(step):
    #     for layer_name, filters_in_layer in list_of_filters.items():
    #         layer_kernels = model.get_layer(layer_name).kernel
    #         for filter_i in filters_in_layer:
    #             filter_values = layer_kernels[:, :, :, filter_i]
    #             path_layer_filter = os.path.join(path_progress_filters, '{}_{}'.format(layer_name, filter_i))
    #             if not os.path.exists(path_layer_filter):
    #                 os.makedirs(path_layer_filter)
    #             np.save(os.path.join(path_layer_filter, 'step_{}.npy'.format(step)), filter_values.numpy())
    #             # logging.info('Filter {} in layer {} saved at {}'.format(filter_i, layer_name, path_layer_filter))

    # Start actual training loop!
    for epoch in range(cfg.TRAIN.EPOCHS):
        for (train_images, train_labels), (test_images, test_labels) in zip(train_ds, test_ds):
            # Update step variable
            step += 1
            ckpt.step.assign_add(1)
            train_step(train_images, train_labels)
            if step == 0:
                model_board.export_trace('train_step')
            if step % cfg.DISPLAY_STEPS == 0:
                test_step(test_images, test_labels)
                logging.info(template.format(step, epoch + 1,
                                             metrics.get('train_loss'), metrics.get('test_loss'),
                                             metrics.get('train_accuracy') * 100,
                                             metrics.get('test_accuracy') * 100))
                logging.info(detailed_loss_template.format(metrics.get('train_ce_loss'),
                                                           metrics.get('train_l2_loss'),
                                                           metrics.get('train_survival_loss'),
                                                           metrics.get('train_ce_loss') / metrics.get(
                                                               'train_loss') * 100,
                                                           metrics.get('train_l2_loss') / metrics.get(
                                                               'train_loss') * 100,
                                                           metrics.get('train_survival_loss') / metrics.get(
                                                               'train_loss') * 100))
                if cfg.SAVE_FILTER_SURVIVAL:
                    metrics.update_filter_survival(model)

                if cfg.TRAIN.OPTIMIZER.LR_SCHEDULE:
                    logging.info(' Learning rate: {}'.format(lr_schedule(step)))
                else:
                    logging.info(' Learning rate: {}'.format(cfg.TRAIN.OPTIMIZER.LEARNING_RATE))

                # For TensorBoard
                if cfg.TRAIN.OPTIMIZER.LR_SCHEDULE:
                    metrics.write_tboard(model_board, step=step, lr=lr_schedule(step))
                else:
                    metrics.write_tboard(model_board, step=step, lr=cfg.TRAIN.OPTIMIZER.LEARNING_RATE)

                # For saving to disk
                if cfg.TRAIN.OPTIMIZER.LR_SCHEDULE:
                    metrics.write_history(step=step, lr=lr_schedule(step))
                else:
                    metrics.write_history(step=step, lr=cfg.TRAIN.OPTIMIZER.LEARNING_RATE)

                # Reset metrics every step
                metrics.reset_metrics()

            # if FLAGS.filters_path is not None:
            #     if step % cfg.SAVE_FILTERS_STEPS == 0:
            #         save_filters(step)

            if step % cfg.CHECKPOINT_STEPS == 0:
                save_path = manager.save()
                logging.info("Saved checkpoint for step {}: {}".format(int(ckpt.step), save_path))

    logging.info('Training finished')

    logging.info('Saving training history to disk')
    metrics.dump_history(os.path.join(FLAGS.output_folder, 'history'))

    logging.info('Evaluating model...')
    eval_acc = evaluate_model(model, val_ds, save_df=True, output_dir=FLAGS.output_folder)

    # Write to the pandas table
    surv_df.at[indx[0], 'val_acc'] = eval_acc
    surv_df.to_pickle('/mnt/rnd_ai_datasets2/daily_work/data/POCs/202002_death_neuron_loss/trainings/continual/fourth_phase/hyperparameters/df_dir/surv_table2.pkl')

    logging.info('Saving model to disk...')
    logging.info('pb format...')
    save_model(model, FLAGS.output_folder, format='pb')
    #logging.info('ckpt format...')
    #save_model(model, FLAGS.output_folder, format='ckpt')
    #logging.info('HDF5 format...')
    #save_model(model, FLAGS.output_folder, format='hdf5')

    logging.info('-' * 20)
    logging.info('Finishing app...')
    logging.info('-' * 20)
    logging.info('\n')


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)
