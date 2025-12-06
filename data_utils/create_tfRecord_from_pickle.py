import os
import sys
from absl import flags, app
import logging
from mods.data.cifar_reader import save_dataset_to_tfrecord_from_pickle


def define_app_flags():
    flags.DEFINE_string(name='output_folder', default='.', help='Path to the output result folder')
    flags.DEFINE_string(name='dataset_path', default=None, help="Path to the dataset")
    # flags.DEFINE_string(name='output_size', default=None, help="Image output size")


def main(argv):
    logging.info('-' * 80)
    logging.info(' ' * 20 + 'Create tfRecord for CIFAR dataset' + ' ' * 20)
    logging.info('=' * 80 + '\n')

    if not os.path.exists(FLAGS.dataset_path):
        logging.info('Dataset path not found! Please provide one.')
        sys.exit(1)

    # if FLAGS.output_size is None:
    #     logging.info('Please provide an output size in the format (width)x(height)')
    #     sys.exit(1)
    # else:
    #     width = int(FLAGS.output_size.split('x')[0])
    #     height = int(FLAGS.output_size.split('x')[1])
    #     output_size = [width, height]

    logging.info('\n' + '' * 80)
    logging.info('Source from: ' + FLAGS.dataset_path)
    logging.info('Outcome written to: ' + FLAGS.output_folder)
    logging.info('-' * 80)

    # Write tfRecord to file
    logging.info('Writing dataset in tfRecord format...')
    save_dataset_to_tfrecord_from_pickle(FLAGS.dataset_path, fname='cifar10',
                                         output_dir=FLAGS.output_folder, preprocess=True)
    logging.info('-' * 80)


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)
