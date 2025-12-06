import os
import numpy as np
import pandas as pd
import pickle
from glob import glob
from absl import flags, app
import logging

cifar10_class_2_labels = {0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer', 5: 'dog', 6: 'frog',
                          7: 'horse', 8: 'ship', 9: 'truck'}
cifar100_class_2_labels = {0: b'apple',
                           1: b'aquarium_fish',
                           2: b'baby',
                           3: b'bear',
                           4: b'beaver',
                           5: b'bed',
                           6: b'bee',
                           7: b'beetle',
                           8: b'bicycle',
                           9: b'bottle',
                           10: b'bowl',
                           11: b'boy',
                           12: b'bridge',
                           13: b'bus',
                           14: b'butterfly',
                           15: b'camel',
                           16: b'can',
                           17: b'castle',
                           18: b'caterpillar',
                           19: b'cattle',
                           20: b'chair',
                           21: b'chimpanzee',
                           22: b'clock',
                           23: b'cloud',
                           24: b'cockroach',
                           25: b'couch',
                           26: b'crab',
                           27: b'crocodile',
                           28: b'cup',
                           29: b'dinosaur',
                           30: b'dolphin',
                           31: b'elephant',
                           32: b'flatfish',
                           33: b'forest',
                           34: b'fox',
                           35: b'girl',
                           36: b'hamster',
                           37: b'house',
                           38: b'kangaroo',
                           39: b'keyboard',
                           40: b'lamp',
                           41: b'lawn_mower',
                           42: b'leopard',
                           43: b'lion',
                           44: b'lizard',
                           45: b'lobster',
                           46: b'man',
                           47: b'maple_tree',
                           48: b'motorcycle',
                           49: b'mountain',
                           50: b'mouse',
                           51: b'mushroom',
                           52: b'oak_tree',
                           53: b'orange',
                           54: b'orchid',
                           55: b'otter',
                           56: b'palm_tree',
                           57: b'pear',
                           58: b'pickup_truck',
                           59: b'pine_tree',
                           60: b'plain',
                           61: b'plate',
                           62: b'poppy',
                           63: b'porcupine',
                           64: b'possum',
                           65: b'rabbit',
                           66: b'raccoon',
                           67: b'ray',
                           68: b'road',
                           69: b'rocket',
                           70: b'rose',
                           71: b'sea',
                           72: b'seal',
                           73: b'shark',
                           74: b'shrew',
                           75: b'skunk',
                           76: b'skyscraper',
                           77: b'snail',
                           78: b'snake',
                           79: b'spider',
                           80: b'squirrel',
                           81: b'streetcar',
                           82: b'sunflower',
                           83: b'sweet_pepper',
                           84: b'table',
                           85: b'tank',
                           86: b'telephone',
                           87: b'television',
                           88: b'tiger',
                           89: b'tractor',
                           90: b'train',
                           91: b'trout',
                           92: b'tulip',
                           93: b'turtle',
                           94: b'wardrobe',
                           95: b'whale',
                           96: b'willow_tree',
                           97: b'wolf',
                           98: b'woman',
                           99: b'worm'}


def define_app_flags():
    flags.DEFINE_string(name='dataset_source', default='.', help='Path to the dataset source')
    flags.DEFINE_string(name='output_path', default='.', help='Path to the output source')
    flags.DEFINE_integer(name='subset', default=0, help='Selected subset for dataset compilation')
    flags.DEFINE_string(name='stripped_class_file', default=None,
                        help='Path to the file containing classes to be ripped off.')


def create_stripped_split(subset, num_classes, stripped_classes, source, destination):
    logging.info('Creating subset {}...'.format(subset))
    matrix = list()
    labels = list()
    filenames = list()
    for cl in range(num_classes):
        if stripped_classes is not None and cl in stripped_classes:
            continue
        class_path = os.path.join(source, 'class_{}'.format(cl))
        filename = os.path.join(class_path, 'set_{}'.format(subset), 'data_set_{}.pkl'.format(subset))
        data = pickle.load(open(filename, 'rb'))
        mat = data['matrix']
        names = data['filenames']
        matrix.append(mat)
        filenames.append(names)
        labels.append((np.ones(mat.shape[0]) * cl).astype(np.int32).tolist())

    matrix = np.concatenate(matrix)
    filenames = np.concatenate(filenames)
    labels = [item for sublist in labels for item in sublist]
    new_labels = {z: n for z, n in zip(np.unique(labels), range(len(np.unique(labels))))}
    labels = [new_labels[lab] for lab in labels]
    indx = np.random.choice(len(labels), len(labels), replace=False)
    matrix = matrix[indx, :]
    filenames = filenames[indx].tolist()
    labels = np.array(labels)[indx].tolist()

    train_path_stripped = os.path.join(destination, os.path.basename(source))
    if not os.path.exists(train_path_stripped):
        os.makedirs(train_path_stripped)
    strp_filename = os.path.join(train_path_stripped, 'data_batch.pkl')
    data = {b'data': matrix, b'labels': labels, b'filenames': filenames}
    pickle.dump(data, open(strp_filename, 'wb'))
    class_to_labels_path = os.path.join(os.path.dirname(train_path_stripped), 'class_2_labels.json')
    # pd.Series(data=new_labels).to_json(class_to_labels_path)
    if num_classes == 10:
        pd.DataFrame(data={'original_labels': list(new_labels.keys()),
                           'new_labels': list(new_labels.values()),
                           'label_names': [cifar10_class_2_labels[lab] for lab in list(new_labels.values())]}) \
            .to_json(class_to_labels_path)
    elif num_classes == 100:
        pd.DataFrame(data={'original_labels': list(new_labels.keys()),
                           'new_labels': list(new_labels.values()),
                           'label_names': [cifar100_class_2_labels[lab] for lab in list(new_labels.values())]}) \
            .to_json(class_to_labels_path)
    else:
        pd.DataFrame(data={'original_labels': list(new_labels.keys()),
                           'new_labels': list(new_labels.values())}) \
            .to_json(class_to_labels_path)


def main(argv):
    logging.info('=' * 80)
    logging.info(' ' * 20 + 'Create stripped dataset (CIFAR-10 with one class stripped away)')
    logging.info('=' * 80)

    logging.info('Loading classes to be ripped off...')
    if os.path.exists(FLAGS.stripped_class_file):
        stripped_classes = [int(line.replace('\n', '')) for line in open(FLAGS.stripped_class_file, 'r').readlines()]
    else:
        stripped_classes = None

    logging.info('{} classes to be stripped off: '.format(len(stripped_classes)))

    logging.info('Selected subset for dataset compilation: {}'.format(FLAGS.subset))
    logging.info('Gathering train instances...')
    train_path = os.path.join(FLAGS.dataset_source, 'train')
    num_classes = len(glob(os.path.join(train_path, '*')))
    test_path = os.path.join(FLAGS.dataset_source, 'test')

    logging.info('Generating and saving datasets in ' + FLAGS.output_path)
    logging.info('Generating train...')
    create_stripped_split(FLAGS.subset, num_classes, stripped_classes, train_path, FLAGS.output_path)
    logging.info('Generating test...')
    create_stripped_split(FLAGS.subset, num_classes, stripped_classes, test_path, FLAGS.output_path)

    logging.info('=' * 80)
    logging.info('Creation finished')


if __name__ == '__main__':
    FLAGS = flags.FLAGS
    define_app_flags()
    app.run(main)
