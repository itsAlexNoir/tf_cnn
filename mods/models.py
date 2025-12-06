import tensorflow as tf
import logging
import tensorflow.keras.applications as keras_apps
from mods.noirnet import NoirNetV1
from mods.resnet import ResNetV1, ResNetV2
from mods.resnet_functional import resnet_v1, resnet_v2

keras_models = {
    "vgg16": keras_apps.VGG16,
    "vgg19": keras_apps.VGG19,
    "resnet50": keras_apps.ResNet50,
    "resnet50V2": keras_apps.ResNet50V2,
    "resnet101": keras_apps.ResNet101,
    "resnet101V2": keras_apps.ResNet101V2,
    "resnet152": keras_apps.ResNet152,
    "resnet152V2": keras_apps.ResNet152V2,
    "xception": keras_apps.Xception,
    "inceptionv3": keras_apps.InceptionV3,
    "inceptionresnetv2": keras_apps.InceptionResNetV2,
    "densenet121": keras_apps.DenseNet121,
    "densenet169": keras_apps.DenseNet169,
    "densenet210": keras_apps.DenseNet201,
    "nasnet_large": keras_apps.NASNetLarge,
    "nasnet_Mobile": keras_apps.NASNetMobile,
    "mobilenet": keras_apps.MobileNet,
    "mobilenetv2": keras_apps.MobileNetV2,
    "efficientnetb0": keras_apps.efficientnet.EfficientNetB0,
    "efficientnetb1": keras_apps.efficientnet.EfficientNetB1,
    "efficientnetb2": keras_apps.efficientnet.EfficientNetB2,
    "efficientnetb3": keras_apps.efficientnet.EfficientNetB3
}
keras_decode_preds= {
    "resnet50": keras_apps.resnet50.decode_predictions,
    "xception": keras_apps.xception.decode_predictions,
    "inceptionv3": keras_apps.inception_v3.decode_predictions,
    "inceptionresnetv2": keras_apps.inception_resnet_v2.decode_predictions,
    "densenet121": keras_apps.densenet.decode_predictions,
    "densenet169": keras_apps.densenet.decode_predictions,
    "densenet210": keras_apps.densenet.decode_predictions
}
implemented_models = ["noirnetv1", "resnetv1", "resnetv2"]


def add_regularization_keras_app(model, regularizer=tf.keras.regularizers.l2(1e-4)):
    if not isinstance(regularizer, tf.keras.regularizers.Regularizer):
        print("Regularizer must be a subclass of tf.keras.regularizers.Regularizer")
        return model

    for layer in model.layers:
        for attr in ['kernel_regularizer']:
            if hasattr(layer, attr):
                setattr(layer, attr, regularizer)

    return model


def create_keras_app_model(architecture, pretrained_model=None, num_classes=None, input_shape=None,
                           image_data_format='channels_first', weight_decay=0.0, dropout_rate=0.0):
    if num_classes is None or num_classes == 0:
        raise AssertionError("The model must have a non-zero or not None "
                             "number of classes.")
    logging.info('Image data format specified: ' + image_data_format)
    # tf.keras.backend.set_image_data_format(image_data_format)
    logging.info('Image data format in keras backend: ' + tf.keras.backend.image_data_format())
    if architecture.MODEL in keras_models.keys():
        keras_model = keras_models[architecture.MODEL]
        if image_data_format == 'channels_first':
            input_shape = (input_shape[2], input_shape[0], input_shape[1])
        elif image_data_format == 'channels_last':
            input_shape = (input_shape[0], input_shape[1], input_shape[2])
        else:
            logging.error('Image data format not implemented: (' + image_data_format + ')')
        if architecture.FC_BEFORE_LOGITS:
            base_model = keras_model(weights=pretrained_model,
                                     input_shape=input_shape, include_top=False, pooling='avg')
            x = tf.keras.layers.Dense(128, activation='relu')(base_model.output)
            # and a logistic layer -- let's say we have 10 classes
            logits = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
            model = tf.keras.models.Model(name=architecture.MODEL + '_w_fc', inputs=base_model.input, outputs=logits)
        else:
            model = keras_model(weights=pretrained_model,
                                input_shape=input_shape, include_top=True, classes=num_classes)
    else:
        raise AssertionError("The model specified in the flags "
                             "is not yet implemented.")

    model = add_regularization_keras_app(model, regularizer=tf.keras.regularizers.l2(weight_decay))
    model_json = model.to_json()
    model = tf.keras.models.model_from_json(model_json)

    return model


def create_resnet_model(version='v2', num_classes=None, input_shape=None,
                        image_data_format='channels_first', depth=110,
                        weight_decay=0.0, dropout_rate=0.0,
                        survival_strength=0.0, survival_threshold=0.0,
                        pretrained_model=None):
    if num_classes is None or num_classes == 0:
        raise AssertionError("The model must have a non-zero or not None "
                             "number of classes.")
    logging.info('Image data format specified: ' + image_data_format)
    # tf.keras.backend.set_image_data_format(image_data_format)
    logging.info('Image data format in keras backend: ' + tf.keras.backend.image_data_format())
    if image_data_format == 'channels_first':
        #input_shape = (None, input_shape[2], input_shape[0], input_shape[1])
        bn_axis = 1
    elif image_data_format == 'channels_last':
        #input_shape = (None, input_shape[0], input_shape[1], input_shape[2])
        bn_axis = 3
    else:
        logging.error('Image data format not implemented: (' + image_data_format + ')')

    # Model name, depth and version
    model_type = 'ResNet{}_{}'.format(depth, version)
    logging.info('Creating ' + model_type + ' model')
    logging.info('Depth: {}'.format(depth))
    if version == 'v1':
        # model = ResNetV1(depth=20, num_classes=num_classes, weight_decay=weight_decay,
        #                 bn_axis=bn_axis, name=model_type)
        model = resnet_v1(input_shape=input_shape, depth=depth, num_classes=num_classes)
    elif version == 'v2':
        #model = ResNetV2(depth=depth, num_classes=num_classes, weight_decay=weight_decay,
        #                 bn_axis=bn_axis, name=model_type)
        model = resnet_v2(input_shape=input_shape, depth=depth, num_classes=num_classes,
                          weight_decay=weight_decay, bn_axis=bn_axis,
                          survival_strength=survival_strength, survival_threshold=survival_threshold)

    else:
        raise AssertionError("The model specified in the flags "
                             "is not yet implemented.")

    model.build(input_shape=input_shape)
    return model


def create_noirnet_model(num_classes=None, input_shape=None,
                         image_data_format='channels_first', num_blocks=15,
                         num_filters=36, weight_decay=0.0, dropout_rate=0.0,
                         version=1, pretrained_model=None):
    if num_classes is None or num_classes == 0:
        raise AssertionError("The model must have a non-zero or not None "
                             "number of classes.")
    logging.info('Image data format specified: ' + image_data_format)
    # tf.keras.backend.set_image_data_format(image_data_format)
    logging.info('Image data format in keras backend: ' + tf.keras.backend.image_data_format())

    if image_data_format == 'channels_first':
        input_shape = (None, input_shape[2], input_shape[0], input_shape[1])
        bn_axis = 1
    elif image_data_format == 'channels_last':
        # input_shape = (None, input_shape[0], input_shape[1], input_shape[2])
        bn_axis = 3
    else:
        logging.error('Image data format not implemented: (' + image_data_format + ')')

    if version == 1:
        model_type = 'NoirNet_v{}'.format(version)
        logging.info('Creating ' + model_type + ' model')
        model = NoirNetV1(num_classes=num_classes, num_blocks=num_blocks,
                          num_filters=num_filters, dropout_rate=dropout_rate,
                          bn_axis=bn_axis, name=model_type)
    else:
        raise AssertionError("The version of the model specified in the flags "
                             "is not yet implemented.")
    return model
