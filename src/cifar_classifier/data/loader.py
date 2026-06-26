"""
data/loader.py
==============
Data loading, preprocessing, and augmentation for CIFAR datasets.
"""

import logging
from typing import Tuple

import numpy as np
from tensorflow.keras.datasets import cifar10, cifar100
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

logger = logging.getLogger(__name__)


def load_cifar10() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Load and normalise the CIFAR-10 dataset.

    Returns
    -------
    (X_train, y_train_cat), (X_test, y_test_cat)
        Normalised float32 images and one-hot encoded labels.
    """
    logger.info("Loading CIFAR-10 dataset …")
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()

    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)

    logger.info("CIFAR-10  train=%s  test=%s", X_train.shape, X_test.shape)
    return (X_train, y_train_cat), (X_test, y_test_cat)


def load_cifar100() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Load and normalise the CIFAR-100 dataset.

    Returns
    -------
    (X_train, y_train_cat), (X_test, y_test_cat)
        Normalised float32 images and one-hot encoded labels.
    """
    logger.info("Loading CIFAR-100 dataset …")
    (X_train, y_train), (X_test, y_test) = cifar100.load_data()

    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    y_train_cat = to_categorical(y_train, 100)
    y_test_cat = to_categorical(y_test, 100)

    logger.info("CIFAR-100 train=%s  test=%s", X_train.shape, X_test.shape)
    return (X_train, y_train_cat), (X_test, y_test_cat)


def build_augmentor(cfg: dict) -> ImageDataGenerator:
    """
    Create an ImageDataGenerator from an augmentation config dict.

    Parameters
    ----------
    cfg : dict
        Keys mirror Keras ImageDataGenerator arguments
        (rotation_range, width_shift_range, …).

    Returns
    -------
    ImageDataGenerator
        Fitted generator (call `.fit(X_train)` separately).
    """
    return ImageDataGenerator(**cfg)
