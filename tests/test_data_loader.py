"""
tests/test_data_loader.py
=========================
Unit tests for the data loading module.
"""

import numpy as np
import pytest


def test_build_augmentor_returns_generator():
    from cifar_classifier.data.loader import build_augmentor

    cfg = {"rotation_range": 15, "horizontal_flip": True, "zoom_range": 0.1}
    gen = build_augmentor(cfg)
    # Should be an ImageDataGenerator
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    assert isinstance(gen, ImageDataGenerator)


def test_build_augmentor_invalid_key():
    from cifar_classifier.data.loader import build_augmentor

    with pytest.raises(TypeError):
        build_augmentor({"nonexistent_param": 999})
