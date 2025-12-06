import os
import subprocess
from absl import app, flags
import logging


def define_app_flags():
    flags.DEFINE_string(name='source_path', default=None, help='Source folder')
    #flags.DEFINE_string(name='output_path', default=None, help='Output folder')


def main(argv):
    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Launching trainings...')
    logging.info('=' * 80 + '\n')

    logging.info("Source folder: " + FLAGS.source_path)

    folders = os.listdir(FLAGS.source_path)

    # Training loop
    for folder in folders:
        results_folder = os.path.join(FLAGS.source_path, folder)
        logging.info("\nStarting plotting for folder {}".format(results_folder))
        command = 'python ../plot_neural_survival.py --model_folder {}'.format(results_folder)
        subprocess.call([command], shell=True,
                        stdout=open(os.path.join(results_folder, 'plotting_neural_survival.log'), 'w'),
                        stderr=subprocess.STDOUT)
        logging.info('Plot ' + folder + ' finished\n')

    logging.info("Plotting finished.")


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)
