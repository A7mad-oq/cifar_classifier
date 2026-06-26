"""
tests/test_model_builder.py
============================
Unit tests for the model factory.
"""

import pytest


def test_cifar10_model_output_shape():
    from cifar_classifier.models.builder import build_cifar10_model

    model = build_cifar10_model(upsample_size=3, dense_units=64, dropout_rate=0.3)
    assert model.output_shape == (None, 10)


def test_cifar100_model_output_shape():
    from cifar_classifier.models.builder import build_cifar100_model

    model = build_cifar100_model(
        upsample_size=5,
        dense_units=[128, 64],
        dropout_rates=[0.3, 0.2],
    )
    assert model.output_shape == (None, 100)


def test_cifar100_model_mismatched_units_and_dropout():
    from cifar_classifier.models.builder import build_cifar100_model

    with pytest.raises(ValueError, match="same length"):
        build_cifar100_model(
            dense_units=[128, 64],
            dropout_rates=[0.3],   # length mismatch
        )


def test_cifar10_model_is_compiled():
    from cifar_classifier.models.builder import build_cifar10_model

    model = build_cifar10_model()
    # A compiled model has an optimizer attribute
    assert model.optimizer is not None
