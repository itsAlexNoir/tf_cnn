"""
Custom NoirNet architecture implementation.

This module defines the NoirNetV1 architecture and its building blocks, including factorized reduction layers and normal blocks.
"""

import os

import tensorflow as tf
import tensorflow.keras.layers as layers


class FactorizedReduxLayer(tf.keras.layers.Layer):
    """
    Custom layer for factorized reduction.

    This layer reduces the spatial dimensions of the input tensor while preserving information.

    Args:
        out_filters: Number of output filters.
        stride: Stride for the convolution.
        bn_axis: Axis for batch normalization.
        layer_name: Name of the layer.
    """
    def __init__(self, out_filters, stride, bn_axis, layer_name='FacReduxLayer'):
        super().__init__(name=layer_name)
        self.out_filters = out_filters
        self.stride = stride
        self.conv2d = layers.Conv2D(self.out_filters, kernel_size=1, strides=stride,
                                    padding='same', name=os.path.join(layer_name, 'Conv2d'))
        self.BN = layers.BatchNormalization(axis=bn_axis, name=os.path.join(layer_name, '_BatchNorm'))

        self.AvgPool_path1 = layers.AveragePooling2D(pool_size=1, strides=stride, padding="valid",
                                                     name=os.path.join(layer_name, 'path1_conv'))
        self.AvgPool_path2 = layers.AveragePooling2D(pool_size=1, strides=stride, padding="valid",
                                                     name=os.path.join(layer_name, 'path2_conv'))
        self.conv2d_path1 = layers.Conv2D(self.out_filters//2, kernel_size=1, strides=1,
                                    padding='valid', name=os.path.join(layer_name, 'path1_conv'))
        self.conv2d_path2 = layers.Conv2D(self.out_filters // 2, kernel_size=1, strides=1,
                                          padding='valid', name=os.path.join(layer_name, 'path2_conv'))
        self.concat = layers.Concatenate(axis=3)

    def call(self, x, training=False):
        """Reduces the shape of x without information loss due to striding."""
        assert self.out_filters % 2 == 0, (
            "Need even number of filters when using this factorized reduction.")
        if self.stride == 1:
            x = self.conv2d(x)
            x = self.BN(x, training)

        # Skip path 1
        path1 = self.AvgPool_path1(x)
        path1 = self.conv2d_path1(path1)

        # Skip path 2
        # First pad with 0"s on the right and bottom, then shift the filter to
        # include those 0"s that were added.
        pad_arr = [[0, 0], [0, 1], [0, 1], [0, 0]]
        path2 = tf.pad(x, pad_arr)[:, 1:, 1:, :]

        path2 = self.AvgPool_path2(path2)
        path2 = self.conv2d_path2(path2)

        # Concat and apply BN
        final_path = self.concat(inputs=[path1, path2])
        final_path = self.BN(final_path, training)
        return final_path


class CalibratingLayer(tf.keras.layers.Layer):
    """
    Custom layer for calibrating feature maps.

    This layer ensures that two input feature maps have the same shape by applying
    factorized reduction or convolution as needed.

    Args:
        out_filters: Number of output filters.
        bn_axis: Axis for batch normalization.
        layer_name: Name of the layer.
    """
    def __init__(self, out_filters, bn_axis, layer_name='CalibLayer'):
        super().__init__(name=layer_name)
        self.out_filters = out_filters
        self.conv2dx = layers.Conv2D(out_filters, kernel_size=1, strides=1,
                                    padding='same', name=os.path.join(layer_name, 'Conv2D'))
        self.conv2dy = layers.Conv2D(out_filters, kernel_size=1, strides=1,
                                    padding='same', name=os.path.join(layer_name, 'Conv2D'))
        self.BN = layers.BatchNormalization(axis=bn_axis, name=os.path.join(layer_name, '_BatchNorm'))
        self.Relu = layers.Activation(activation='relu', name=os.path.join(layer_name, 'Relu'))
        self.FacRedux = FactorizedReduxLayer(out_filters, 2, bn_axis, layer_name=os.path.join(layer_name, 'PathConv'))

    def call(self, my_layers, training=False):
        """Makes sure layers[0] and layers[1] have the same shapes."""
        hw = [layer.shape[2] for layer in my_layers]
        c = [layer.shape[3] for layer in my_layers]

        x = my_layers[0]
        if hw[0] != hw[1]:
            assert hw[0] == 2 * hw[1]
            x = self.FacRedux(x, training)
        elif c[0] != self.out_filters:
            x = self.conv2dx(x)
            x = self.BN(x, training=True)
            x = self.Relu(x)

        y = my_layers[1]
        if c[1] != self.out_filters:
            y = self.conv2dy(y)
            y = self.BN(y, training=True)
            y = self.Relu(y)
        return [x, y]


class IdentityOp(tf.keras.layers.Layer):
    """
    Custom identity operation layer.

    This layer applies a 1x1 convolution, batch normalization, and ReLU activation
    to the input tensor if the number of channels does not match the desired output.

    Args:
        out_filters: Number of output filters.
        bn_axis: Axis for batch normalization.
        layer_name: Name of the layer.
    """
    def __init__(self, out_filters, bn_axis, layer_name='IdentityOp'):
        super().__init__(name=layer_name)
        self.out_filters = out_filters
        self.Conv1x1 = layers.Conv2D(out_filters, kernel_size=1, strides=1,
                                     padding='same', name=os.path.join(layer_name, 'Conv1x1'))
        self.BN = layers.BatchNormalization(axis=bn_axis, name=os.path.join(layer_name, 'BatchNorm'))
        self.Relu = layers.Activation(activation='relu', name=os.path.join(layer_name, 'Relu'))

    def call(self, x, training=False):
        num_ch = x.shape[-1]
        if num_ch != self.out_filters:
            x = self.Conv1x1(x)
            x = self.BN(x, training=training)
            x = self.Relu(x)
        return x


class NormalBlock(tf.keras.layers.Layer):
    """
    Normal block for NoirNet.

    This block consists of separable convolutions, batch normalization, ReLU activation,
    and skip connections.

    Args:
        out_filters: Number of output filters.
        bn_axis: Axis for batch normalization.
        layer_id: Identifier for the layer.
    """
    def __init__(self, out_filters, bn_axis, layer_id, **kwargs):
        super().__init__(**kwargs)

        self.out_filters = out_filters
        layer_name = 'block_{}'.format(layer_id)
        # Call needed layers for later use
        self.Conv3x3 = layers.SeparableConv2D(filters=self.out_filters, kernel_size=3, strides=1, padding='same',
                                              name=os.path.join(layer_name, 'SepConv3x3'))
        self.Conv5x5 = layers.SeparableConv2D(filters=self.out_filters, kernel_size=5, strides=1, padding='same',
                                              name=os.path.join(layer_name, 'SepConv5x5'))
        self.AvgPool = layers.AveragePooling2D(pool_size=3, strides=1, padding='same',
                                               name=os.path.join(layer_name, 'AvgPool'))
        self.BN = layers.BatchNormalization(axis=bn_axis, name=os.path.join(layer_name, 'BatchNorm'))
        self.Relu = layers.Activation(activation='relu', name=os.path.join(layer_name, 'Relu'))
        self.Add = layers.Add()
        self.Concat = layers.Concatenate()
        self.IdOp = IdentityOp(out_filters, bn_axis, layer_name=os.path.join(layer_name, 'IdentityOp'))
        self.CalOp = CalibratingLayer(out_filters, bn_axis, layer_name=os.path.join(layer_name, 'cal_pool'))

    def call(self, prev_layers, training=False):
        # Calibrate the shape of the layers
        assert len(prev_layers) == 2
        current_layers = self.CalOp(prev_layers, training)

        x, y = current_layers
        # Base layer, just to fit the previous blocks output in the same shape
        y = self.IdOp(y, training=training)
        current_layers[1] = y

        # Actual operations
        # Cell 1
        c1a = self.Conv5x5(x)
        c1a = self.BN(c1a, training=training)
        c1a = self.Relu(c1a)
        cell1 = self.Add([c1a, c1a])

        # Cell 2
        c2a = self.Conv3x3(y)
        c2b = self.IdOp(y, training=training)
        cell2 = self.Add([c2a, c2b])

        # Cell 3
        c3a = self.AvgPool(y)
        c3a = self.IdOp(c3a, training=training)
        c3b = self.Conv3x3(x)
        c3b = self.BN(c3b, training=training)
        c3b = self.Relu(c3b)
        cell3 = self.Add([c3a, c3b])

        # Cell 4
        c4a = c3a
        c4b = c1a
        cell4 = self.Add([c4a, c4b])

        # Cell 5
        c5a = c2a
        c5b = self.IdOp(x, training=training)
        cell5 = self.Add([c5a, c5b])

        # Concatenate all
        return self.Concat([cell1, cell2, cell3, cell4, cell5])


class ReduxBlock(tf.keras.layers.Layer):
    """
    Reduction block for NoirNet.

    This block is used to reduce the spatial dimensions of the input tensor and
    consists of factorized reduction layers, separable convolutions, and skip connections.

    Args:
        out_filters: Number of output filters.
        bn_axis: Axis for batch normalization.
        layer_id: Identifier for the layer.
    """
    def __init__(self, out_filters, bn_axis, layer_id, **kwargs):
        super().__init__(**kwargs)
        # Define layer name
        layer_name = 'block_{}'.format(layer_id)
        self.out_filters = out_filters
        # Layers definition
        self.Conv3x3 = layers.SeparableConv2D(filters=self.out_filters, kernel_size=3, strides=1, padding='same',
                                              name=os.path.join(layer_name, 'SepConv3x3'))
        self.Conv5x5_cell3 = layers.SeparableConv2D(filters=self.out_filters, kernel_size=5, strides=1, padding='same',
                                              name=os.path.join(layer_name, 'SepConv5x5'))
        self.Conv5x5_cell4 = layers.SeparableConv2D(filters=self.out_filters, kernel_size=5, strides=1, padding='same',
                                                    name=os.path.join(layer_name, 'SepConv5x5'))
        self.Conv5x5_cell5 = layers.SeparableConv2D(filters=self.out_filters, kernel_size=5, strides=2, padding='same',
                                              name=os.path.join(layer_name, 'SepConv5x5'))
        self.AvgPool = layers.AveragePooling2D(pool_size=3, strides=1, padding='same',
                                               name=os.path.join(layer_name, 'AvgPool'))
        self.BN = layers.BatchNormalization(axis=bn_axis, name=os.path.join(layer_name, 'BatchNorm'))
        self.Relu = layers.Activation(activation='relu', name=os.path.join(layer_name, 'Relu'))
        self.Add = layers.Add()
        self.Concat = layers.Concatenate()
        self.IdOp = IdentityOp(out_filters, bn_axis, layer_name=os.path.join(layer_name, 'IdentityOp'))
        self.CalOp = CalibratingLayer(out_filters, bn_axis, layer_name=os.path.join(layer_name, 'cal_pool'))
        self.FacRedux1 = FactorizedReduxLayer(out_filters, stride=2, bn_axis=bn_axis,
                                              layer_name=os.path.join(layer_name, 'fac_redux1'))
        self.FacRedux2 = FactorizedReduxLayer(out_filters, stride=2, bn_axis=bn_axis,
                                              layer_name=os.path.join(layer_name, 'fac_redux2'))
        self.FacRedux3 = FactorizedReduxLayer(out_filters, stride=2, bn_axis=bn_axis,
                                              layer_name=os.path.join(layer_name, 'fac_redux3'))
        self.FacRedux4 = FactorizedReduxLayer(out_filters, stride=2, bn_axis=bn_axis,
                                              layer_name=os.path.join(layer_name, 'fac_redux4'))

    def call(self, prev_layers, training=False):
        # Calibrate the shape of the layers
        assert len(prev_layers) == 2
        current_layers = self.CalOp(prev_layers, training)
        x, y = current_layers
        # Base layer, just to fit the previous blocks output in the same shape
        y = self.IdOp(y, training=training)
        current_layers[1] = y

        # Actual operations
        # Cell 1
        c1a = self.FacRedux1(x, training)
        c1a = self.IdOp(c1a, training)
        c1b = self.FacRedux2(y, training)
        c1b = self.IdOp(c1b, training)
        cell1 = self.Add([c1a, c1b])

        # Cell 2
        c2a = self.Conv3x3(c1a)
        c2a = self.BN(c2a, training)
        c2a = self.Relu(c2a)
        c2b = self.IdOp(c1a, training)
        cell2 = self.Add([c2a, c2b])

        # Cell 3
        c3a = self.Conv5x5_cell3(c2b)
        c3a = self.BN(c3a, training)
        c3a = self.Relu(c3a)
        c3b = self.FacRedux4(y, training)
        c3b = self.IdOp(c3b, training)
        cell3 = self.Add([c3a, c3b])

        # Cell 4
        c4a = self.AvgPool(c1b)
        c4a = self.IdOp(c4a, training)
        c4b = self.Conv5x5_cell4(c1b)
        c4b = self.BN(c4b, training)
        c4b = self.Relu(c4b)
        cell4 = self.Add([c4a, c4b])

        # Cell 5
        c5a = self.Conv3x3(c1b)
        c5a = self.BN(c5a, training)
        c5a = self.Relu(c5a)
        c5b = self.Conv5x5_cell5(x)
        c5b = self.BN(c5b, training)
        c5b = self.Relu(c5b)
        cell5 = self.Add([c5a, c5b])

        # Concatenate all
        return self.Concat([cell1, cell2, cell3, cell4, cell5])


class StemBlock(tf.keras.layers.Layer):
    """
    Stem block for NoirNet.

    This block is the initial layer of the NoirNet architecture and consists of a
    convolution, batch normalization, and ReLU activation.

    Args:
        out_filters: Number of output filters.
        kernel_size: Kernel size for the convolution.
        bn_axis: Axis for batch normalization.
        layer_name: Name of the layer.
    """
    def __init__(self, out_filters, kernel_size, bn_axis, layer_name):
        super().__init__(name='')

        self.Conv3x3 = layers.Conv2D(out_filters, kernel_size, strides=1, padding='same',
                                     name=os.path.join(layer_name, 'Conv2D'))
        self.BN = layers.BatchNormalization(axis=bn_axis, name=os.path.join(layer_name, 'BatchNorm'))
        self.Relu = layers.Activation(activation='relu', name=os.path.join(layer_name, 'Relu'))

    def call(self, x, training=False):
        x = self.Conv3x3(x)
        x = self.BN(x, training)
        x = self.Relu(x)
        return x


class NoirNetV1(tf.keras.Model):
    """
    NoirNetV1 architecture.

    This class defines the NoirNetV1 model, a custom CNN architecture with normal and reduction blocks.

    Args:
        num_classes: Number of output classes.
        num_blocks: Number of blocks in the network.
        num_filters: Number of filters in the initial block.
        dropout_rate: Dropout rate for regularization.
        bn_axis: Axis for batch normalization.
    """
    def __init__(self, num_classes, num_blocks=None, num_filters=None,
                 dropout_rate=0.0, bn_axis=1, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.num_filters = num_filters
        self.num_blocks = num_blocks
        self.use_aux_heads = False
        self.dropout_rate = dropout_rate

        # Determine which of the blocks will be for reduction the shape
        pool_distance = self.num_blocks // 3
        self.pool_layers = [pool_distance, pool_distance * 2 + 1]

        # Set from which block will be branching an auxiliary branch
        if self.use_aux_heads:
            self.aux_heads_indices = [self.pool_layers[-1] + 1]

        # Define all needed layers
        self.stem = StemBlock(self.num_filters * 3, kernel_size=3, bn_axis=bn_axis, layer_name='stem_block')

        out_filters = self.num_filters
        self.blocks = {}
        for block_id in range(self.num_blocks + 2):
            if block_id not in self.pool_layers:
                self.blocks[block_id] = NormalBlock(out_filters=out_filters, bn_axis=bn_axis, layer_id=block_id)
            else:
                out_filters *= 2
                self.blocks[block_id] = ReduxBlock(out_filters=out_filters, bn_axis=bn_axis, layer_id=block_id)

        classifier_name = 'classifier_layer'
        self.class_pooling = layers.GlobalAveragePooling2D(name=os.path.join(classifier_name, 'gl_avg_pool'))
        self.dropout = layers.Dropout(rate=self.dropout_rate)
        self.fc = layers.Dense(self.num_classes, activation='softmax', name=os.path.join(classifier_name, 'fc'))

    def call(self, x, training=False):
        # Steam layer
        x = self.stem(x, training)
        prev_blocks = [x, x]

        # A loop through the blocks
        for block_id in range(self.num_blocks + 2):
            x = self.blocks[block_id](prev_blocks, training)
            prev_blocks = [prev_blocks[-1], x]

        x = prev_blocks[-1]
        # Go through the classifier block
        x = self.class_pooling(x)
        x = self.dropout(x, training)
        return self.fc(x)
