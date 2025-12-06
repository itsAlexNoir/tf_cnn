import os
import numpy as np
import pickle
from glob import glob
from absl import flags, app
import logging


def define_app_flags():
    flags.DEFINE_string(name='dataset_source', default='.', help='Path to the dataset source')
    flags.DEFINE_string(name='output_path', default='.', help='Path to the output source')
    flags.DEFINE_integer(name='num_subsets', default=3, help='Number of subsets for splitting each class')


def read_dataset(data_list):
    data = [pickle.load(open(file, 'rb'), encoding='bytes') for file in data_list]
    matrix = np.concatenate([dat[b'data'] for dat in data], axis=0)
    labels = np.concatenate([dat[b'labels'] for dat in data]).tolist()
    filenames = np.concatenate([dat[b'filenames'] for dat in data]).tolist()
    return matrix, labels, filenames


def create_subsets(matrix, labels, filenames, classes, num_subsets, output_path):

    # Only valid if classes have equal number of instances.
    class_size = np.sum([1 for label in labels if label == classes[0]])
    subset_size = int(class_size / num_subsets)
    logging.info('Class size: {}'.format(class_size))
    logging.info('Subset size: {}'.format(subset_size))

    indx = dict()
    for cl in classes:
        indx[cl] = []
        indx[cl].append(np.random.choice(class_size, size=subset_size, replace=False))
        remaining = list(set(range(class_size)) - set(indx[cl][0]))
        for i in range(1, num_subsets):
            indx[cl].append(np.random.choice(remaining, size=subset_size, replace=False))
            remaining = list(set(remaining) - set(indx[cl][i]))

    for cl in classes:
        class_path = os.path.join(output_path, 'class_{}'.format(cl))
        if not os.path.exists(class_path):
            os.makedirs(class_path)

        for i in range(num_subsets):
            set_path = os.path.join(class_path, 'set_{}'.format(i))
            if not os.path.exists(set_path):
                os.makedirs(set_path)
            mat = matrix[np.where(np.array(labels) == cl), :].squeeze()[indx[cl][i], :]
            names = np.array(filenames)[np.where(np.array(labels) == cl)][indx[cl][0]]
            filename = os.path.join(set_path, 'data_set_{}.pkl'.format(i))
            set_dict = {'matrix': mat, 'filenames': names}
            pickle.dump(set_dict, open(filename, 'wb'))


def main(argv):
    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Splitting CIFAR-10 classes')
    logging.info('=' * 80)

    logging.info('Splitting classes in {} sets...'.format(FLAGS.num_subsets))

    train_list = glob(os.path.join(FLAGS.dataset_source, 'data*'))
    test_list = glob(os.path.join(FLAGS.dataset_source, 'test*'))
    train_matrix, train_labels, train_filenames = read_dataset(train_list)
    test_matrix, test_labels, test_filenames = read_dataset(test_list)

    classes = np.unique(train_labels).tolist()
    logging.info('Number of classes: {}'.format(len(classes)))

    logging.info('Creating subsets for splitting train')
    train_path = os.path.join(FLAGS.output_path, 'train')
    if not os.path.exists(train_path):
        os.makedirs(train_path)
    create_subsets(train_matrix, train_labels, train_filenames, classes, FLAGS.num_subsets, train_path)

    logging.info('Creating subsets for splitting test')
    test_path = os.path.join(FLAGS.output_path, 'test')
    if not os.path.exists(test_path):
        os.makedirs(test_path)
    create_subsets(test_matrix, test_labels, test_filenames, classes, FLAGS.num_subsets, test_path)

    logging.info('_' * 80)
    logging.info('Finished splitting classes.')
    logging.info('_' * 80)

if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)
