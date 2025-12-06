from __future__ import print_function
import tensorflow as tf
from tensorflow.keras.layers import Dense, Conv2D, BatchNormalization, Activation
from tensorflow.keras.layers import AveragePooling2D, Flatten, Input
from tensorflow.keras.regularizers import l2
from tensorflow.keras.models import Model

"""
    ResNet architectures
    
    # Reference:

- [Deep Residual Learning for Image Recognition](
    https://arxiv.org/abs/1512.03385) (CVPR 2016 Best Paper Award)

- [Identity Mappings in Deep Residual Networks](
    https://arxiv.org/abs/1603.05027) (ECCV 2016)

Model parameter
----------------------------------------------------------------------------
          |      | 200-epoch | Orig Paper| 200-epoch | Orig Paper| sec/epoch
Model     |  n   | ResNet v1 | ResNet v1 | ResNet v2 | ResNet v2 | GTX1080Ti
          |v1(v2)| %Accuracy | %Accuracy | %Accuracy | %Accuracy | v1 (v2)
----------------------------------------------------------------------------
ResNet20  | 3 (2)| 92.16     | 91.25     | -----     | -----     | 35 (---)
ResNet32  | 5(NA)| 92.46     | 92.49     | NA        | NA        | 50 ( NA)
ResNet44  | 7(NA)| 92.50     | 92.83     | NA        | NA        | 70 ( NA)
ResNet56  | 9 (6)| 92.71     | 93.03     | 93.01     | NA        | 90 (100)
ResNet110 |18(12)| 92.65     | 93.39+-.16| 93.15     | 93.63     | 165(180)
ResNet164 |27(18)| -----     | 94.07     | -----     | 94.54     | ---(---)
ResNet1001| (111)| -----     | 92.39     | -----     | 95.08+-.14| ---(---)
---------------------------------------------------------------------------
"""


class ResNetLayer(tf.keras.layers.Layer):
    def __init__(self, num_filters=16, kernel_size=3, strides=1, activation='relu', weight_decay=0.0,
                 batch_normalization=True, conv_first=True, bn_axis=3, **kwargs):
        """2D Convolution-Batch Normalization-Activation stack builder

        # Arguments
            inputs (tensor): input tensor from input image or previous layer
            num_filters (int): Conv2D number of filters
            kernel_size (int): Conv2D square kernel dimensions
            strides (int): Conv2D square stride dimensions
            activation (string): activation name
            batch_normalization (bool): whether to include batch normalization
            conv_first (bool): conv-bn-activation (True) or
                bn-activation-conv (False)

        # Returns
            x (tensor): tensor as input to the next layer
        """
        super().__init__(**kwargs)
        self.conv_first = conv_first
        self.batch_normalization = batch_normalization
        self.activation = activation
        self.conv = Conv2D(num_filters,
                           kernel_size=kernel_size,
                           strides=strides,
                           padding='same',
                           kernel_initializer='he_normal',
                           kernel_regularizer=l2(weight_decay))

        self.BN = BatchNormalization(axis=bn_axis)
        self.activ = Activation(activation)

    def call(self, x, training=False):

        if self.conv_first:
            x = self.conv(x)
            if self.batch_normalization:
                x = self.BN(x, training=training)
            if self.activation is not None:
                x = self.activ(x)
        else:
            if self.batch_normalization:
                x = self.BN(x, training=training)
            if self.activation is not None:
                x = self.activ(x)
            x = self.conv(x)
        return x


class ResNetV1(Model):
    def __init__(self, depth, num_classes=10, weight_decay=0.0, bn_axis=3, **kwargs):
        super().__init__(**kwargs)
        """ResNet Version 1 Model builder [a]
    
        Stacks of 2 x (3 x 3) Conv2D-BN-ReLU
        Last ReLU is after the shortcut connection.
        At the beginning of each stage, the feature map size is halved (down-sampled)
        by a convolutional layer with strides=2, while the number of filters is
        doubled. Within each stage, the layers have the same number filters and the
        same number of filters.
        Features maps sizes:
        stage 0: 32x32, 16
        stage 1: 16x16, 32
        stage 2:  8x8,  64
        The Number of parameters is approx the same as Table 6 of [a]:
        ResNet20 0.27M
        ResNet32 0.46M
        ResNet44 0.66M
        ResNet56 0.85M
        ResNet110 1.7M
    
        # Arguments
            input_shape (tensor): shape of input image tensor
            depth (int): number of core convolutional layers
            num_classes (int): number of classes (CIFAR-10 has 10)
    
        # Returns
            model (Model): Keras model instance
        """
        if (depth - 2) % 6 != 0:
            raise ValueError('depth should be 6n+2 (eg 20, 32, 44 in [a])')
        # Start model definition.
        self.num_filters_input = 16
        num_filters_in = self.num_filters_input
        self.num_res_blocks = int((depth - 2) / 6)

        self.resnet_layer_stem = ResNetLayer(weight_decay=weight_decay, bn_axis=bn_axis, name='stem_layer')
        # Instantiate the stack of residual units
        self.resnet_layer = dict()
        self.resnet_layer_first_layer = dict()
        self.activ = dict()

        for stack in range(3):
            self.resnet_layer[stack] = dict()
            self.activ[stack] = dict()
            for res_block in range(self.num_res_blocks):
                strides = 1
                if stack > 0 and res_block == 0:  # first layer but not first stack
                    strides = 2  # downsample
                self.resnet_layer[stack][res_block] = dict()
                self.resnet_layer[stack][res_block][0] = ResNetLayer(num_filters=num_filters_in,
                                                                     strides=strides,
                                                                     weight_decay=weight_decay,
                                                                     bn_axis=bn_axis,
                                                                     name='layer_stack_{}_res_block_{}_1'.format(stack,
                                                                                                                 res_block))
                self.resnet_layer[stack][res_block][1] = ResNetLayer(num_filters=num_filters_in,
                                                                     activation=None,
                                                                     weight_decay=weight_decay,
                                                                     bn_axis=bn_axis,
                                                                     name='layer_stack_{}_res_block_{}_2'.format(stack,
                                                                                                                 res_block))
                if stack > 0 and res_block == 0:  # first layer but not first stack
                    # linear projection residual shortcut connection to match
                    # changed dims
                    self.resnet_layer_first_layer[stack] = ResNetLayer(num_filters=num_filters_in,
                                                                       kernel_size=1,
                                                                       strides=strides,
                                                                       activation=None,
                                                                       weight_decay=weight_decay,
                                                                       bn_axis=bn_axis,
                                                                       batch_normalization=False,
                                                                       name='layer_stack_{}_res_block_{}_3'.format(
                                                                           stack,
                                                                           res_block))
                self.activ[stack][res_block] = Activation('relu')
            num_filters_in *= 2

        # Add classifier on top.
        # v1 does not use BN after last shortcut connection-ReLU
        self.AvgPool_fc = AveragePooling2D(pool_size=8)
        self.flatten_fc = Flatten()
        self.fc = Dense(num_classes,
                        activation='softmax',
                        kernel_initializer='he_normal')

    def __call__(self, x, training=False):

        x = self.resnet_layer_stem(x, training=training)
        # Instantiate the stack of residual units
        for stack in range(3):
            for res_block in range(self.num_res_blocks):
                y = self.resnet_layer[stack][res_block][0](x,
                                 training=training)
                y = self.resnet_layer[stack][res_block][1](y,
                                 training=training)
                if stack > 0 and res_block == 0:  # first layer but not first stack
                    # linear projection residual shortcut connection to match
                    # changed dims
                    x = self.resnet_layer_first_layer[stack](inputs=x,
                                     training=training)
                x = tf.keras.layers.add([x, y])
                x = self.activ[stack][res_block](x)

        # Add classifier on top.
        # v1 does not use BN after last shortcut connection-ReLU
        x = self.AvgPool_fc(x)
        y = self.flatten_fc(x)
        return self.fc(y)


class ResNetV2(Model):
    def __init__(self, depth, num_classes=10, weight_decay=0.0, bn_axis=3, **kwargs):
        super().__init__(**kwargs)
        """ResNet Version 2 Model builder [b]
    
        Stacks of (1 x 1)-(3 x 3)-(1 x 1) BN-ReLU-Conv2D or also known as
        bottleneck layer
        First shortcut connection per layer is 1 x 1 Conv2D.
        Second and onwards shortcut connection is identity.
        At the beginning of each stage, the feature map size is halved (downsampled)
        by a convolutional layer with strides=2, while the number of filter maps is
        doubled. Within each stage, the layers have the same number filters and the
        same filter map sizes.
        Features maps sizes:
        conv1  : 32x32,  16
        stage 0: 32x32,  64
        stage 1: 16x16, 128
        stage 2:  8x8,  256
    
        # Arguments
            input_shape (tensor): shape of input image tensor
            depth (int): number of core convolutional layers
            num_classes (int): number of classes (CIFAR-10 has 10)
    
        # Returns
            model (Model): tf.Keras model instance
        """
        if (depth - 2) % 9 != 0:
            raise ValueError('depth should be 9n+2 (eg 56 or 110 in [b])')
        # Start model definition.
        self.num_filters_input = 16
        num_filters_in = self.num_filters_input
        self.num_res_blocks = int((depth - 2) / 9)

        self.resnet_layer_stem = ResNetLayer(num_filters=num_filters_in,
                                             conv_first=True, bn_axis=bn_axis,
                                             weight_decay=weight_decay,
                                             name='stem_layer')

        # Instantiate the stack of residual units
        self.resnet_layers = dict()
        self.resnet_layer_first_res_block = dict()
        for stage in range(3):
            self.resnet_layers[stage] = dict()
            for res_block in range(self.num_res_blocks):
                activation = 'relu'
                batch_normalization = True
                strides = 1
                if stage == 0:
                    num_filters_out = num_filters_in * 4
                    if res_block == 0:  # first layer and first stage
                        activation = None
                        batch_normalization = False
                else:
                    num_filters_out = num_filters_in * 2
                    if res_block == 0:  # first layer but not first stage
                        strides = 2  # Down-sample

                # Bottleneck residual unit
                self.resnet_layers[stage][res_block] = dict()
                self.resnet_layers[stage][res_block][0] = ResNetLayer(num_filters=num_filters_in,
                                                                      kernel_size=1,
                                                                      strides=strides,
                                                                      activation=activation,
                                                                      weight_decay=weight_decay,
                                                                      batch_normalization=batch_normalization,
                                                                      conv_first=False,
                                                                      bn_axis=bn_axis,
                                                                      name='layer_stack_{}_res_block_{}_0'.format(stage,
                                                                                                                  res_block))
                self.resnet_layers[stage][res_block][1] = ResNetLayer(num_filters=num_filters_in,
                                                                      weight_decay=weight_decay,
                                                                      conv_first=False,
                                                                      bn_axis=bn_axis,
                                                                      name='layer_stack_{}_res_block_{}_1'.format(stage,
                                                                                                                  res_block))
                self.resnet_layers[stage][res_block][2] = ResNetLayer(num_filters=num_filters_out,
                                                                      kernel_size=1,
                                                                      weight_decay=weight_decay,
                                                                      conv_first=False,
                                                                      bn_axis=bn_axis,
                                                                      name='layer_stack_{}_res_block_{}_2'.format(stage,
                                                                                                                  res_block))
                if res_block == 0:
                    # linear projection residual shortcut connection to match
                    # changed dims
                    self.resnet_layer_first_res_block[stage] = ResNetLayer(num_filters=num_filters_out,
                                                                           kernel_size=1,
                                                                           strides=strides,
                                                                           activation=None,
                                                                           weight_decay=weight_decay,
                                                                           batch_normalization=False,
                                                                           bn_axis=bn_axis,
                                                                           name='layer_stack_{}_res_block_0_3'.format(
                                                                               stage))
            num_filters_in = num_filters_out

        # Add classifier on top.
        # v2 has BN-ReLU before Pooling
        self.BN_fc = BatchNormalization(axis=bn_axis)
        self.relu_fc = Activation('relu')
        self.Avg_pool_fc = AveragePooling2D(pool_size=8)
        self.flatten_fc = Flatten()
        self.fc = Dense(num_classes,
                        activation='softmax',
                        #kernel_regularizer=l2(weight_decay),
                        kernel_initializer='he_normal')

    def call(self, x, training=False):

        # v2 performs Conv2D with BN-ReLU on input before splitting into 2 paths
        x = self.resnet_layer_stem(x, training=training)

        y = x
        for stage in range(3):
            for res_block in range(self.num_res_blocks):
                for i in range(3):
                    y = self.resnet_layers[stage][res_block][i](y, training=training)
                if res_block == 0:
                    # Linear projection residual shortcut connection to match
                    # changed dims
                    x = self.resnet_layer_first_res_block[stage](x, training=training)
                x = tf.keras.layers.add([x, y])

        # Add classifier on top.
        # v2 has BN-ReLU before Pooling
        x = self.BN_fc(x, training=training)
        x = self.relu_fc(x)
        x = self.Avg_pool_fc(x)
        y = self.flatten_fc(x)
        return self.fc(y)
