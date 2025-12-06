import os
import kerastuner as kt
import tensorflow as tf
from mods.io import cfg
from mods.models import create_resnet_model
from mods.data.cifar_reader import create_dataset, load_stats
import logging


class MyHyperModel(kt.HyperModel):
    def __init__(self, depth=20, num_classes=None, input_shape=None,
                 image_data_format='channels_first', num_blocks=15,
                 num_filters=36):
        super().__init__()
        self.depth = depth
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.image_data_format = image_data_format
        self.num_blocks = num_blocks
        self.num_filters = num_filters

    def build(self, hp):
        model = create_resnet_model(version='v2', num_classes=self.num_classes, depth=self.depth,
                                    input_shape=(cfg.INPUT_IMAGE_SIZE[0], cfg.INPUT_IMAGE_SIZE[1], 3),
                                    image_data_format=cfg.IMAGE_DATA_FORMAT,
                                    weight_decay=hp.Float('weight decay', 1e-5, 1, sampling='log'),
                                    dropout_rate=hp.Float('dropout', 0, 1, step=0.1, default=0.0),
                                    survival_strength=hp.Float('survival_strength', 1e-5, 1, sampling='log'),
                                    survival_threshold=hp.Float('survival_threshold', 1e-2, 1e2, sampling='log'))

        return model


class MyTuner(kt.Tuner):
    def run_trial(self, trial, dataset_path, *fit_args, **fit_kwargs):
        hp = trial.hyperparameters

        logging.info('Creating dataset...')
        train_ds = create_dataset(os.path.join(dataset_path, 'train'),
                                  batch_size=hp.Choice('batch_size', [8, 16, 32, 64, 128], default=128),
                                  buffer_size=10000, training=True)
        test_ds = create_dataset(os.path.join(dataset_path, 'test'),
                                 batch_size=hp.Choice('batch_size', [8, 16, 32, 64, 128], default=128),
                                 buffer_size=10000, training=False)

        logging.info('Building hypermodel...')
        model = self.hypermodel.build(hp)
        # Define optimizer
        logging.info('Defining optimizer...')
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            hp.Float('learning_rate', 1e-4, 1e-1, sampling='log', default=3e-4),
            decay_steps=16000,
            decay_rate=0.1,
            staircase=True)
        optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule,
                                            momentum=cfg.TRAIN.OPTIMIZER.MOMENTUM,
                                            nesterov=cfg.TRAIN.OPTIMIZER.NESTEROV)
        # Define Cross-Entropy Loss
        logging.info('Defining loss and metrics...')
        ce_loss_object = tf.keras.losses.SparseCategoricalCrossentropy()

        # Metrics
        train_loss = tf.keras.metrics.Mean(name='train_loss')
        test_loss = tf.keras.metrics.Mean(name='test_loss')
        train_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='train_accuracy')
        test_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='test_accuracy')

        # Training Custom Loops
        @tf.function
        def train_step(images, labels):
            with tf.GradientTape() as tape:
                predictions = model(images, training=True)
                ce_loss = ce_loss_object(labels, predictions)
                regularization_loss = tf.add_n(model.losses)
                total_loss = tf.add_n([ce_loss, regularization_loss])

            gradients = tape.gradient(total_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            train_loss(total_loss)
            train_accuracy(labels, predictions)
            return total_loss

        @tf.function
        def test_step(images, labels):
            predictions = model(images, training=False)
            t_ce_loss = ce_loss_object(labels, predictions)
            t_regularization_loss = tf.add_n(model.losses)
            t_total_loss = tf.add_n([t_ce_loss, t_regularization_loss])
            test_loss(t_total_loss)
            test_accuracy(labels, predictions)
            return t_total_loss

        # Prepare training
        step = -1
        template_acc = 'Step: {:8d} (Epoch {:4d}), train / test accuracy: {:8.3f} ' \
                       '/ {:8.3f}, train / test loss: {:8.3f} / {:8.3f}'

        # Start actual training loop!
        logging.info('Starting training loop...')
        for epoch in range(cfg.TRAIN.EPOCHS):
            self.on_epoch_begin(trial, model, epoch, logs={})
            for (train_images, train_labels), (test_images, test_labels) in zip(train_ds, test_ds):
                # Update step variable
                step += 1
                self.on_batch_begin(trial, model, step, logs={})
                train_loss_batch = train_step(train_images, train_labels)
                test_loss_batch = test_step(test_images, test_labels)
                self.on_batch_end(trial, model, step, logs={'test_loss': test_loss_batch})

                if step % cfg.DISPLAY_STEPS == 0:
                    logging.info(template_acc.format(step, epoch + 1, train_accuracy.result() * 100,
                                                     test_accuracy.result() * 100, train_loss.result(),
                                                     test_loss.result()))
                    #logging.info(template_loss.format(step, epoch + 1, train_loss.result(),
                    #                                 test_loss.result()))

            self.on_epoch_end(trial, model, epoch, logs={'test_loss': test_loss.result()})
            # Reset metrics every epoch
            train_loss.reset_states()
            test_loss.reset_states()
            train_accuracy.reset_states()
            test_accuracy.reset_states()

        logging.info('Trial finished.')
