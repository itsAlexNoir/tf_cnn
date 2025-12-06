import os
import tensorflow as tf
import tensorflow.keras.layers as layers


def FactorizedReduxLayer(x, out_filters, stride, layer_name, training=False):

    """Reduces the shape of x without information loss due to striding."""
    assert out_filters % 2 == 0, (
        "Need even number of filters when using this factorized reduction.")
    if stride == 1:
        x = layers.Conv2D(out_filters, kernel_size=1, strides=stride,
                                padding='same', name=os.path.join(layer_name, 'path1', 'Conv2d'))(x)
        # x = layers.BatchNormalization(name=os.path.join(layer_name, '_BatchNorm'))(x, training)

    # Skip path 1
    path1 = layers.AveragePooling2D(pool_size=1, strides=stride, padding="valid",
                                                 name=os.path.join(layer_name, 'path1_conv', 'AvgPool'))(x)
    path1 = layers.Conv2D(out_filters//2, kernel_size=1, strides=1,
                                padding='valid', name=os.path.join(layer_name, 'path1_conv', 'Conv1x1'))(path1)

    # Skip path 2
    # First pad with 0"s on the right and bottom, then shift the filter to
    # include those 0"s that were added.
    pad_arr = [[0, 0], [0, 1], [0, 1], [0, 0]]
    path2 = tf.pad(x, pad_arr)[:, 1:, 1:, :]

    path2 = layers.AveragePooling2D(pool_size=1, strides=stride, padding="valid",
                                                 name=os.path.join(layer_name, 'path2_conv', 'AvgPool'))(path2)
    path2 = layers.Conv2D(out_filters // 2, kernel_size=1, strides=1,
                                      padding='valid', name=os.path.join(layer_name, 'path2_conv', 'Conv1x1'))(path2)

    # Concat and apply BN
    final_path = layers.Concatenate(axis=3)(inputs=[path1, path2])
    # final_path = layers.BatchNormalization(name=os.path.join(layer_name, '_BatchNorm'))(final_path, training)
    return final_path


def CalibratingLayer(my_layers, out_filters, layer_name='CalRedux', training=False):

    """Makes sure layers[0] and layers[1] have the same shapes."""
    hw = [layer.shape[2] for layer in my_layers]
    c = [layer.shape[3] for layer in my_layers]

    x = my_layers[0]
    if hw[0] != hw[1]:
        assert hw[0] == 2 * hw[1]
        x = FactorizedReduxLayer(x, out_filters, 2, layer_name=os.path.join(layer_name, 'PathConv'), training=training)
    elif c[0] != out_filters:
        x = layers.Conv2D(out_filters, kernel_size=1, strides=1,
                                padding='same', name=os.path.join(layer_name, 'Conv2D_x'))(x)
       # x = layers.BatchNormalization(name=os.path.join(layer_name, '_BatchNorm'))(x, training=True)
        x = layers.Activation(activation='relu', name=os.path.join(layer_name, 'Relu_x'))(x)

    y = my_layers[1]
    if c[1] != out_filters:
        y = layers.Conv2D(out_filters, kernel_size=1, strides=1,
                                padding='same', name=os.path.join(layer_name, 'Conv2D_y'))(y)
        # y = layers.BatchNormalization(name=os.path.join(layer_name, '_BatchNorm'))(y, training=True)
        y = layers.Activation(activation='relu', name=os.path.join(layer_name, 'Relu_y'))(y)
    return [x, y]


def IdentityOp(x, out_filters, layer_name='IdentityOp', training=False):
    num_ch = x.shape[-1]
    if num_ch != out_filters:
        x = layers.Conv2D(out_filters, kernel_size=1, strides=1,
                                 padding='same', name=os.path.join(layer_name, 'Conv1x1'))(x)
        # x = layers.BatchNormalization(name=os.path.join(layer_name, 'BatchNorm'))(x, training)
        x = layers.Activation(activation='relu', name=os.path.join(layer_name, 'Relu'))(x)
    return x


def NormalBlock(prev_layers, out_filters, layer_id, training=False):

    layer_name = 'block_{}'.format(layer_id)
    # Calibrate the shape of the layers
    assert len(prev_layers) == 2
    current_layers = CalibratingLayer(prev_layers, out_filters, layer_name=os.path.join(layer_name, 'cal_pool'), training=training)

    x, y = current_layers
    # Base layer, just to fit the previous blocks output in the same shape
    y = IdentityOp(y, out_filters, layer_name=os.path.join(layer_name, 'IdentityOp'), training=training)
    current_layers[1] = y

    # Actual operations
    # Cell 1
    c1a = layers.SeparableConv2D(filters=out_filters, kernel_size=5, strides=1, padding='same',
                                          name=os.path.join(layer_name, 'branch1', 'SepConv5x5'))(x)
    #c1a = self.BN(c1a, training=training)
    c1a = layers.Activation(activation='relu', name=os.path.join(layer_name, 'branch1', 'Relu'))(c1a)
    cell1 = layers.Add()([c1a, c1a])

    # Cell 2
    c2a = layers.SeparableConv2D(filters=out_filters, kernel_size=3, strides=1, padding='same',
                                          name=os.path.join(layer_name, 'branch2', 'SepConv3x3'))(y)
    c2b = IdentityOp(y, out_filters, layer_name=os.path.join(layer_name, 'branch2', 'IdentityOp'), training=training)
    cell2 = layers.Add()([c2a, c2b])

    # Cell 3
    c3a = layers.AveragePooling2D(pool_size=3, strides=1, padding='same',
                                           name=os.path.join(layer_name, 'branch3', 'AvgPool'))(y)
    c3a = IdentityOp(c3a, out_filters, layer_name=os.path.join(layer_name, 'branch3', 'IdentityOp'), training=training)
    c3b = layers.SeparableConv2D(filters=out_filters, kernel_size=3, strides=1, padding='same',
                                          name=os.path.join(layer_name, 'branch3', 'SepConv3x3'))(x)
    # c3b = self.BN(c3b, training=training)
    c3b = layers.Activation(activation='relu', name=os.path.join(layer_name, 'branch3', 'Relu'))(c3b)
    cell3 = layers.Add()([c3a, c3b])

    # Cell 4
    c4a = c3a
    c4b = c1a
    cell4 = layers.Add()([c4a, c4b])

    # Cell 5
    c5a = c2a
    c5b = IdentityOp(x, out_filters, layer_name=os.path.join(layer_name, 'branch5', 'IdentityOp'), training=training)
    cell5 = layers.Add()([c5a, c5b])

    # Concatenate all
    return layers.Concatenate()([cell1, cell2, cell3, cell4, cell5])


def ReduxBlock(prev_layers, out_filters, layer_id, training=False):

    # Define layer name
    layer_name = 'block_{}'.format(layer_id)
    out_filters = out_filters

    # Calibrate the shape of the layers
    assert len(prev_layers) == 2
    current_layers = CalibratingLayer(prev_layers, out_filters, layer_name=os.path.join(layer_name, 'cal_pool'), training=training)
    x, y = current_layers
    # Base layer, just to fit the previous blocks output in the same shape
    y = IdentityOp(y, out_filters, layer_name=os.path.join(layer_name, 'IdentityOp'), training=training)
    current_layers[1] = y

    # Actual operations
    # Cell 1
    c1a = FactorizedReduxLayer(x, out_filters, stride=2, layer_name=os.path.join(layer_name, 'branch1', 'fac_redux1'), training=training)
    c1a = IdentityOp(c1a, out_filters, layer_name=os.path.join(layer_name, 'branch1', 'IdentityOp'), training=training)
    c1b = FactorizedReduxLayer(y, out_filters, stride=2, layer_name=os.path.join(layer_name, 'branch1', 'fac_redux2'), training=training)
    c1b = IdentityOp(c1b, out_filters, layer_name=os.path.join(layer_name, 'branch1', 'IdentityOp'), training=training)
    cell1 = layers.Add()([c1a, c1b])

    # Cell 2
    c2a = layers.SeparableConv2D(filters=out_filters, kernel_size=5, strides=1, padding='same',
                                          name=os.path.join(layer_name, 'branch2', 'SepConv3x3'))(c1a)
    # c2a = layers.BatchNormalization(name=os.path.join(layer_name, 'BatchNorm'))(c2a, training)
    c2a = layers.Activation(activation='relu', name=os.path.join(layer_name, 'branch2', 'Relu'))(c2a)
    c2b = IdentityOp(c1a, out_filters, layer_name=os.path.join(layer_name, 'branch2', 'IdentityOp'), training=training)
    cell2 = layers.Add()([c2a, c2b])

    # Cell 3
    c3a = layers.SeparableConv2D(filters=out_filters, kernel_size=5, strides=1, padding='same',
                                          name=os.path.join(layer_name, 'branch3', 'SepConv5x5'))(c2b)
    # c3a = layers.BatchNormalization(name=os.path.join(layer_name, 'BatchNorm'))(c3a, training)
    c3a = layers.Activation(activation='relu', name=os.path.join(layer_name, 'branch3', 'Relu'))(c3a)
    c3b = FactorizedReduxLayer(y, out_filters, stride=2, layer_name=os.path.join(layer_name, 'branch3', 'fac_redux'), training=training)
    c3b = IdentityOp(c3b, out_filters, layer_name=os.path.join(layer_name, 'branch3', 'IdentityOp'), training=training)
    cell3 = layers.Add()([c3a, c3b])

    # Cell 4
    c4a = layers.AveragePooling2D(pool_size=3, strides=1, padding='same',
                                           name=os.path.join(layer_name, 'branch4', 'AvgPool'))(c1b)
    c4a = IdentityOp(c4a, out_filters, layer_name=os.path.join(layer_name, 'branch4', 'IdentityOp'), training=training)
    c4b = layers.SeparableConv2D(filters=out_filters, kernel_size=5, strides=1, padding='same',
                                                name=os.path.join(layer_name, 'branch4', 'SepConv5x5'))(c1b)
    # c4b = layers.BatchNormalization(name=os.path.join(layer_name, 'BatchNorm'))(c4b, training)
    c4b = layers.Activation(activation='relu', name=os.path.join(layer_name, 'branch4', 'Relu'))(c4b)
    cell4 = layers.Add()([c4a, c4b])

    # Cell 5
    c5a = layers.SeparableConv2D(filters=out_filters, kernel_size=5, strides=1, padding='same',
                                          name=os.path.join(layer_name, 'branch5', 'SepConv3x3'))(c1b)
    # c5a = layers.BatchNormalization(name=os.path.join(layer_name, 'BatchNorm'))(c5a, training)
    c5a = layers.Activation(activation='relu', name=os.path.join(layer_name, 'branch5', 'Relu_a'))(c5a)
    c5b = layers.SeparableConv2D(filters=out_filters, kernel_size=5, strides=2, padding='same',
                                          name=os.path.join(layer_name, 'branch5', 'SepConv5x5'))(x)
    # c5b = layers.BatchNormalization(name=os.path.join(layer_name, 'branch5', 'BatchNorm'))(c5b, training)
    c5b = layers.Activation(activation='relu', name=os.path.join(layer_name, 'branch5', 'Relu_b'))(c5b)
    cell5 = layers.Add()([c5a, c5b])

    # Concatenate all
    return layers.Concatenate()([cell1, cell2, cell3, cell4, cell5])


def StemBlock(x, out_filters, kernel_size, layer_name, training=False):

    x = layers.Conv2D(out_filters, kernel_size, strides=1, padding='same',
                                 name=os.path.join(layer_name, 'Conv2D'))(x)
    # x = layers.BatchNormalization(name=os.path.join(layer_name, 'BatchNorm'))(x)
    x = layers.Activation(activation='relu', name=os.path.join(layer_name, 'Relu'))(x)
    return x


def NoirNetV1(num_classes, input_shape, num_blocks=None, num_filters=None,
             dropout_rate=0.0, training=False):

    img_input = layers.Input(shape=input_shape)
    use_aux_heads = False

    # Determine which of the blocks will be for reduction the shape
    pool_distance = num_blocks // 3
    pool_layers = [pool_distance, pool_distance * 2 + 1]

    # Set from which block will be branching an auxiliary branch
    if use_aux_heads:
        aux_heads_indices = [pool_layers[-1] + 1]

    # Define all needed layers
    x = StemBlock(img_input, num_filters * 3, kernel_size=3, layer_name='stem_block')
    prev_blocks = [x, x]

    out_filters = num_filters
    blocks = {}
    for block_id in range(num_blocks + 2):
        if block_id not in pool_layers:
            x = NormalBlock(prev_blocks, out_filters=out_filters, layer_id=block_id)
            prev_blocks = [prev_blocks[-1], x]
        else:
            out_filters *= 2
            x = ReduxBlock(prev_blocks, out_filters=out_filters, layer_id=block_id)
            prev_blocks = [prev_blocks[-1], x]

    x = prev_blocks[-1]
    classifier_name = 'classifier_layer'
    x = layers.GlobalAveragePooling2D(name=os.path.join(classifier_name, 'gl_avg_pool'))(x)
    # x = layers.Dropout(rate=self.dropout_rate)(x)
    x = layers.Dense(num_classes, activation='softmax', name=os.path.join(classifier_name, 'fc'))(x)

    model = tf.keras.models.Model(img_input, x, name='noirnet_v1')
    return model
