"""
models/builder.py
=================
Factory functions for building ResNet50V2-based classifiers
for CIFAR-10 and CIFAR-100.
"""

import logging
from typing import List

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import ResNet50V2

logger = logging.getLogger(__name__)


def build_cifar10_model(
    upsample_size: int = 3,
    dense_units: int = 256,
    dropout_rate: float = 0.5,
    backbone_trainable: bool = True,
    learning_rate: float = 1e-4,
) -> tf.keras.Model:
    """
    Build a ResNet50V2 transfer-learning model for CIFAR-10.

    Architecture
    ------------
    Input (32×32×3)
      → UpSampling2D (96×96×3)
      → ResNet50V2 backbone (ImageNet weights)
      → GlobalAveragePooling2D
      → Dense(dense_units, relu) → BatchNorm → Dropout
      → Dense(10, softmax)

    Parameters
    ----------
    upsample_size : int
        Upsampling factor. Default 3 → 96×96, the minimum for ResNet.
    dense_units : int
        Number of units in the classification head dense layer.
    dropout_rate : float
        Dropout probability in the classification head.
    backbone_trainable : bool
        Whether to unfreeze the ResNet backbone for fine-tuning.
    learning_rate : float
        Adam optimiser learning rate.

    Returns
    -------
    tf.keras.Model
        Compiled Keras model ready for training.
    """
    inputs = layers.Input(shape=(32, 32, 3))
    x = layers.UpSampling2D(size=(upsample_size, upsample_size))(inputs)

    base_model = ResNet50V2(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
    )
    base_model.trainable = backbone_trainable

    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(10, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(
        "CIFAR-10 model built  backbone_trainable=%s  params=%s",
        backbone_trainable,
        model.count_params(),
    )
    return model


def build_cifar100_model(
    upsample_size: int = 7,
    dense_units: List[int] = None,
    dropout_rates: List[float] = None,
    backbone_trainable: bool = True,
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """
    Build a ResNet50V2 transfer-learning model for CIFAR-100.

    Architecture
    ------------
    Input (32×32×3)
      → UpSampling2D (224×224×3)  ← matches native ImageNet resolution
      → ResNet50V2 backbone (ImageNet weights)
      → GlobalAveragePooling2D
      → Dense(1024, relu) → BatchNorm → Dropout(0.4)
      → Dense(512, relu)  → BatchNorm → Dropout(0.3)
      → Dense(100, softmax)

    Parameters
    ----------
    upsample_size : int
        Upsampling factor. Default 7 → 224×224.
        Use 5 (→160×160) if GPU RAM is limited.
    dense_units : list[int]
        Units for each dense layer in the classification head.
    dropout_rates : list[float]
        Dropout rate after each dense layer in the head.
    backbone_trainable : bool
        Whether to unfreeze the ResNet backbone for fine-tuning.
    learning_rate : float
        Adam optimiser learning rate.

    Returns
    -------
    tf.keras.Model
        Compiled Keras model ready for training.
    """
    if dense_units is None:
        dense_units = [1024, 512]
    if dropout_rates is None:
        dropout_rates = [0.4, 0.3]

    if len(dense_units) != len(dropout_rates):
        raise ValueError(
            "dense_units and dropout_rates must have the same length; "
            f"got {len(dense_units)} and {len(dropout_rates)}"
        )

    inputs = layers.Input(shape=(32, 32, 3))
    x = layers.UpSampling2D(size=(upsample_size, upsample_size))(inputs)

    base_model = ResNet50V2(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
    )
    base_model.trainable = backbone_trainable

    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)

    for units, drop in zip(dense_units, dropout_rates):
        x = layers.Dense(units, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(drop)(x)

    outputs = layers.Dense(100, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(
        "CIFAR-100 model built  backbone_trainable=%s  params=%s",
        backbone_trainable,
        model.count_params(),
    )
    return model
