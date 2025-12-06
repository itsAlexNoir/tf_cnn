import os
import sys
import tensorflow as tf
from absl import flags, app
import logging
from mods.data import reader

def define_app_flags():
    #flags.DEFINE_string(name='input_file', default=None, help='Path to the input file')
    flags.DEFINE_string(name='output_folder', default='.', help='Path to the output result folder')
    flags.DEFINE_string(name='dataset_path', default=None, help="Path to the dataset")
    #flags.DEFINE_string(name='output_size', default=None, help="Image output size")
    flags.DEFINE_float(name='test_split', default=None, help="Test split rate")
    flags.DEFINE_float(name='val_split', default=None, help="Validation split rate")


def main(argv):

    logging.info('-' * 80)
    logging.info(' ' * 20 + 'Create tfRecord ' + ' ' * 20)
    logging.info('-' * 80 + '\n')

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
    if FLAGS.test_split is not None:
        logging.info('Test split rate: {}'.format(FLAGS.test_split))
    else:
        logging.info('Test split rate: {}'.format(0.15))
    if FLAGS.val_split is not None:
        logging.info('Validation split rate: {}'.format(FLAGS.val_split))
    logging.info('-' * 80 + '\n')

    logging.info('Reading dataset and retrieving stats...')
    images_labels = reader.get_data_stats_from_hdf5(FLAGS.dataset_path, FLAGS.output_folder)

    logging.info('Splitting dataset...')
    reader.make_split(images_labels)
    # Write tfRecord to file
    logging.info('Writing dataset in tf record format...')
    reader.save_dataset_to_tfrecord_from_jpg(images_labels, os.path.join(FLAGS.output_folder, 'full'))

    logging.info('-' * 80)


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)
