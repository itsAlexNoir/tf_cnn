"""
I/O utilities for configuration and logging.

This module provides functions to handle configuration files, logging, and other input/output operations.
"""

import os
from tensorflow.keras.utils import plot_model
import numpy as np
import yaml
import re
from easydict import EasyDict as edict
import json
import datetime
from absl import flags
import logging

##################################################################################

__C = edict()
cfg = __C

__C.PRETRAINED_MODEL = ""
__C.LOG_FILE = "train_cnn_log-"
__C.INPUT_IMAGE_SIZE = [112, 112]
__C.IMAGE_DATA_FORMAT = 'channels_first'
__C.DISPLAY_STEPS = 100
__C.CHECKPOINT_STEPS = 100
__C.SAVE_FILTER_SURVIVAL = None
__C.MIXED_PRECISION = True

__C.MONITOR = edict()
__C.MONITOR.GET_MODEL_GRAPH = True
__C.MONITOR.ENABLE_PROFILING = False

__C.ARCH = edict()
__C.ARCH.MODEL = "resnet50"
__C.ARCH.DEPTH = 50
__C.ARCH.FC_BEFORE_LOGITS = False
__C.ARCH.NUM_BLOCKS = 6
__C.ARCH.OUT_FILTERS = 20

__C.TRAIN = edict()
__C.TRAIN.BATCH_SIZE = 32
__C.TRAIN.EPOCHS = 1
__C.TRAIN.WEIGHT_DECAY = 0.0
__C.TRAIN.DROPOUT = 0.0
__C.TRAIN.SURVIVAL_STRENGTH = 0.0
__C.TRAIN.SURVIVAL_THRESHOLD = 0.0

__C.TRAIN.OPTIMIZER = edict()
__C.TRAIN.OPTIMIZER.NAME = 'SGD'
__C.TRAIN.OPTIMIZER.LEARNING_RATE = 0.1
__C.TRAIN.OPTIMIZER.LR_SCHEDULE = None
__C.TRAIN.OPTIMIZER.EPOCH_BOUNDARIES = None
__C.TRAIN.OPTIMIZER.LR_BOUNDARIES = None
__C.TRAIN.OPTIMIZER.LR_DECAY = 0.1
__C.TRAIN.OPTIMIZER.LR_DECAY_EPOCHS = 16000
__C.TRAIN.OPTIMIZER.MOMENTUM = 0.0
__C.TRAIN.OPTIMIZER.NESTEROV = False

__C.TRAIN.BATCHNORM = edict()
__C.TRAIN.BATCHNORM.ENABLED = False

__C.INPUT = edict()
__C.INPUT.INPUT_FILE = None
__C.INPUT.DATASET_PATH = None
__C.INPUT.OUTPUT_FOLDER = None
__C.INPUT.MODEL_FOLDER = None
__C.INPUT.LIMIT_GPU = None
__C.INPUT.FILTERS_PATH = None
__C.INPUT.WEIGHT_DECAY = None
__C.INPUT.SURVIVAL_STRENGTH = None
__C.INPUT.SURVIVAL_TRHESHOLD = None

##################################################################################


# Functions for loading input files
def merge_a_into_b(a, b):
    """Merge config dictionary a into config dictionary b, clobbering the
  options in b whenever they are also specified in a.
  """
    if type(a) is not edict:
        return

    for key, val in a.items():
        # a must specify keys that are in b
        if key not in b:
            print('{} is not a valid config key'.format(key))
            continue

        # the types must match, too
        old_type = type(b[key])
        if old_type is not type(val):
            if isinstance(b[key], np.ndarray):
                v = np.array(v, dtype=b[key].dtype)

        # recursively merge dicts
        if type(val) is edict:
            try:
                merge_a_into_b(a[key], b[key])
            except ValueError:
                print(('Error under config key: {}'.format(key)))
                raise
        else:
            b[key] = val


def get_scientific_yaml_loader():
    loader = yaml.SafeLoader
    loader.add_implicit_resolver(
        u'tag:yaml.org,2002:float',
        re.compile(u'''^(?:
                [-+]?(?:[0-9][0-9_]*)\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
               |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
               |\\.[0-9_]+(?:[eE][-+][0-9]+)?
               |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*
               |[-+]?\\.(?:inf|Inf|INF)
               |\\.(?:nan|NaN|NAN))$''', re.X),
        list(u'-+0123456789.'))
    return loader


def cfg_from_file(filename):
    """
    Load a configuration file and merge it into the default options.

    Args:
        filename: Path to the configuration file (YAML or JSON).

    Returns:
        None. Updates the global configuration dictionary.
    """
    ext = os.path.splitext(filename)[1]
    if ext == ".yml":
        loader = get_scientific_yaml_loader()
        with open(filename, 'r') as f:
            yaml_cfg = edict(yaml.load(f, Loader=loader))
    elif ext == ".json":
        import json
        with open(filename, 'r') as f:
            yaml_cfg = edict(json.load(f))

    merge_a_into_b(yaml_cfg, __C)


def cfg_dump(folder_to_dump, file_path=None):
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    mydict = dict(cfg)
    if file_path is None:
        filename = "config-" + current_time + '.json'
    else:
        filename = file_path + '-' + current_time + '.json'

    with open(os.path.join(folder_to_dump, filename), "w") as f:
        json.dump(mydict, f, indent=4, )


def load_stats(source_path):
    with open(os.path.join(source_path, 'dataset_stats.json'), 'r') as f:
        return json.load(f)


def initialise_logging(output_path, logname):
    """
    Initialize logging to a file.

    Args:
        output_path: Directory to save the log file.
        logname: Base name for the log file.

    Returns:
        None. Sets up logging handlers.
    """
    # Create logger
    logger = logging.getLogger()
    # logger.setLevel(logging.DEBUG)
    # Set path to the logger file
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    logger_file = os.path.join(output_path, logname + current_time + '.log')
    fh = logging.FileHandler(logger_file)
    fh.setLevel(logging.DEBUG)
    # Create formatter for this handler
    formatter = logging.Formatter('%(asctime)s - %(name)s - [%(module)s:%(funcName)s] - %(levelname)s - %(message)s')
    # add formatter to ch
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    # In case we have logging from absl
    # logger = logging.get_absl_logger()
    # logging.get_absl_handler().use_absl_log_file(program_name='train_cnn', log_dir=output_path)


def define_app_flags():
    flags.DEFINE_string(name='input_file', default=None, help='Path to the input file.')
    flags.DEFINE_string(name='output_folder', default='.', help='Path to the output result folder.')
    flags.DEFINE_string(name='dataset_path', default=None, help="Path to the dataset.")
    flags.DEFINE_string(name='model_folder', default=None, help='Path to model location.')
    flags.DEFINE_float(name='weight_decay', default=None, help='Weight decay hyper-parameter.')
    flags.DEFINE_float(name='survival_strength', default=None, help='Survival strength hyper-parameter.')
    flags.DEFINE_float(name='survival_threshold', default=None, help='Survival threshold hyper-parameter.')
    flags.DEFINE_boolean(name='limit_gpu_memory', default=False, help='Option to limit GPU memory use in half.')
    flags.DEFINE_string(name='filters_path', default=None,
                        help='Path to the json containing filters to monitor during training.')


def define_neuron_activation_flags():
    flags.DEFINE_string(name='input_file', default=None, help='Path to the input file.')
    flags.DEFINE_string(name='dataset_path', default=None, help="Path to the dataset.")
    flags.DEFINE_string(name='model_folder', default=None, help='Path to model location')
    flags.DEFINE_boolean(name='limit_gpu_memory', default=False, help='Option to limit GPU memory use in half.')


def define_plot_activation_flags():
    flags.DEFINE_string(name='input_file', default=None, help='Path to the input file.')
    flags.DEFINE_string(name='filters_interest', default=None, help='Path to the filters of interest.')


def save_model_details(model, filename):
    summary_name = filename + '_summary.txt'
    model.summary(print_fn=lambda x: open(summary_name, 'w').write(x + '\n'))
    graph_name = filename + '_graph.png'
    plot_model(model, to_file=graph_name, show_shapes=True, dpi=200)
