# TensorFlow CNN Training Framework

A comprehensive TensorFlow/Keras framework for training, evaluating, and analyzing Convolutional Neural Networks (CNNs) with support for multiple architectures, custom regularization techniques, and extensive visualization tools.

## Features

- **Multiple CNN Architectures**: Support for popular models including ResNet, VGG, EfficientNet, DenseNet, MobileNet, NASNet, Xception, and custom NoirNet implementation
- **Custom Regularization**: Neural survival regularization for network pruning and optimization
- **Flexible Training Pipeline**: YAML-based configuration system for reproducible experiments
- **Comprehensive Evaluation**: Model performance metrics and analysis tools
- **Visualization Suite**: Tools for plotting filter evolution, neural activations, and survival analysis
- **TFRecord Support**: Efficient data loading from multiple formats (HDF5, JPEG, Pickle)
- **Mixed Precision Training**: Support for faster training with reduced memory usage
- **Hyperparameter Tuning**: Built-in tuning capabilities for model optimization

## Project Structure

```
tf_cnn/
├── data_utils/           # Data preprocessing and TFRecord creation
├── evaluation/           # Model evaluation scripts
├── mods/                 # Core modules
│   ├── data/            # Data readers and loaders
│   ├── models.py        # Model definitions
│   ├── noirnet.py       # Custom NoirNet architecture
│   ├── resnet.py        # ResNet implementations
│   ├── regularization.py # Custom regularization techniques
│   ├── io.py            # Configuration and I/O utilities
│   └── ...
├── plotting/            # Visualization and analysis tools
├── training/            # Training scripts and configurations
│   └── configs/         # YAML configuration files
└── job_scheduling/      # Scripts for batch job execution
```

## Supported Models

### Pre-trained Keras Models
- VGG16, VGG19
- ResNet50, ResNet101, ResNet152 (V1 and V2)
- Xception
- InceptionV3, InceptionResNetV2
- DenseNet121, DenseNet169, DenseNet201
- NASNet (Large and Mobile)
- MobileNet, MobileNetV2
- EfficientNet (B0-B3)

### Custom Implementations
- **NoirNetV1**: Custom architecture with factorized reduction layers
- **ResNetV1/V2**: Custom ResNet implementations with configurable depths

## Installation

### Requirements
- TensorFlow 2.x
- Python 3.7+
- Additional dependencies:
  ```bash
  pip install tensorflow absl-py pyyaml easydict numpy matplotlib seaborn pandas scipy tqdm
  ```

## Usage

### 1. Data Preparation

Create TFRecord datasets from various formats:

```bash
# From HDF5
python data_utils/create_tfRecord_from_hdf5.py \
  --dataset_path=/path/to/hdf5 \
  --output_folder=/path/to/output \
  --test_split=0.15

# From JPEG images
python data_utils/create_tfRecord_from_jpg.py \
  --dataset_path=/path/to/images \
  --output_folder=/path/to/output

# From Pickle files
python data_utils/create_tfRecord_from_pickle.py \
  --dataset_path=/path/to/pickle \
  --output_folder=/path/to/output
```

### 2. Training

Train a model using YAML configuration:

```bash
python training/train_cnn.py \
  --input_file=training/configs/resnet_50.yml \
  --dataset_path=/path/to/dataset \
  --output_folder=/path/to/results
```

#### Configuration File Example

```yaml
ARCH:
  MODEL: 'resnet50'
  FC_BEFORE_LOGITS: False

TRAIN:
  BATCH_SIZE: 128
  EPOCHS: 310
  OPTIMIZER:
    LEARNING_RATE: 0.01
    MOMENTUM: 0.0
```

Available configuration templates in `training/configs/`:
- `resnet_50.yml`, `resnet_101.yml`
- `efficientnetb0.yml`
- `mobilenet_v2.yml`
- `densenet_121.yml`
- `noirnet_v1.yml`
- And more...

### 3. Evaluation

Evaluate trained models:

```bash
python evaluation/evaluate_training.py \
  --input_file=training/configs/resnet_50.yml \
  --dataset_path=/path/to/dataset \
  --model_folder=/path/to/model \
  --wildcard="experiment_*"
```

### 4. Visualization and Analysis

#### Neural Survival Analysis
Analyze weight distribution and neural survival:

```bash
python plotting/plot_neural_survival.py \
  --model_folder=/path/to/model \
  --output_folder=/path/to/plots \
  --save_data=True
```

#### Filter Evolution
Track filter changes during training:

```bash
python plotting/plot_filters_evolution.py \
  --model_folder=/path/to/model \
  --output_folder=/path/to/plots
```

#### Activation Visualization
Visualize neural activations:

```bash
python plotting/plot_activations.py \
  --model_folder=/path/to/model \
  --dataset_path=/path/to/dataset
```

#### Model Comparison
Compare different models or methods:

```bash
python plotting/compare_models_survival.py \
  --model_folder=/path/to/models
```

## Advanced Features

### Neural Survival Regularization

Custom regularization technique that encourages neural pruning by penalizing neurons with low activation norms:

```python
from mods.regularization import NeuralSurvivalRegularization

regularizer = NeuralSurvivalRegularization(
    survival_threshold=0.1,
    survival_strength=0.001
)
```

Configure in YAML:
```yaml
TRAIN:
  SURVIVAL_STRENGTH: 0.001
  SURVIVAL_THRESHOLD: 0.1
```

### Mixed Precision Training

Enable mixed precision for faster training:

```yaml
MIXED_PRECISION: True
```

### Learning Rate Scheduling

Configure learning rate schedules:

```yaml
TRAIN:
  OPTIMIZER:
    LR_SCHEDULE: 'exponential'  # or 'step', 'cosine'
    EPOCH_BOUNDARIES: [100, 200]
    LR_BOUNDARIES: [0.01, 0.001, 0.0001]
```

### Hyperparameter Tuning

Use the built-in tuner:

```bash
python training/tune_cifar_model.py \
  --input_file=training/configs/resnet_50.yml \
  --dataset_path=/path/to/dataset \
  --output_folder=/path/to/results
```

## Configuration Options

### Architecture (`ARCH`)
- `MODEL`: Model name (see supported models)
- `DEPTH`: Network depth (for custom models)
- `FC_BEFORE_LOGITS`: Add fully connected layer before output
- `NUM_BLOCKS`: Number of residual blocks
- `OUT_FILTERS`: Number of output filters

### Training (`TRAIN`)
- `BATCH_SIZE`: Training batch size
- `EPOCHS`: Number of training epochs
- `WEIGHT_DECAY`: L2 regularization strength
- `DROPOUT`: Dropout rate
- `SURVIVAL_STRENGTH`: Neural survival regularization strength
- `SURVIVAL_THRESHOLD`: Neural survival threshold

### Optimizer (`TRAIN.OPTIMIZER`)
- `NAME`: Optimizer name (SGD, Adam, RMSprop)
- `LEARNING_RATE`: Initial learning rate
- `MOMENTUM`: Momentum for SGD
- `LR_SCHEDULE`: Learning rate schedule type

### Monitoring (`MONITOR`)
- `GET_MODEL_GRAPH`: Save model architecture graph
- `ENABLE_PROFILING`: Enable TensorBoard profiling

## Output

Training outputs include:
- **Saved model**: TensorFlow SavedModel format in `saved_model/`
- **Checkpoints**: Model checkpoints during training
- **TensorBoard logs**: Training metrics and graphs
- **Configuration dump**: Copy of training configuration
- **Training log**: Detailed training progress

## Job Scheduling

For batch experiments:

```bash
bash job_scheduling/launch.sh
```

Or use the Python launcher:

```bash
python job_scheduling/launch_plottings.py
```

## CIFAR-10 Support

Special utilities for CIFAR-10:

```bash
# Split CIFAR-10 classes
python data_utils/split_cifar10_classes.py \
  --dataset_path=/path/to/cifar10 \
  --output_folder=/path/to/output

# Train on CIFAR-10
python training/train_cifar.py \
  --input_file=training/configs/resnet_50.yml \
  --dataset_path=/path/to/cifar10 \
  --output_folder=/path/to/results
```

## Contributing

This is a research-oriented framework. When extending:
1. Add new models to `mods/models.py`
2. Create configuration files in `training/configs/`
3. Follow the existing code structure and naming conventions
4. Test with multiple datasets and configurations

## License

Please refer to the project's license file or contact the authors for usage terms.

## Citation

If you use this framework in your research, please cite appropriately.

## Contact

For questions or issues, please open an issue in the project repository.
