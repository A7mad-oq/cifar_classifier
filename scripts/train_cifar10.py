#!/usr/bin/env python3
"""
scripts/train_cifar10.py
========================
CLI entrypoint for training the CIFAR-10 ResNet50V2 classifier.

Usage
-----
    python scripts/train_cifar10.py
    python scripts/train_cifar10.py --config configs/cifar10.yaml
    python scripts/train_cifar10.py --config configs/cifar10.yaml --log-level DEBUG
"""

import argparse
import sys
from pathlib import Path

# Allow running from the project root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cifar_classifier.callbacks.factory import build_callbacks
from cifar_classifier.data.loader import build_augmentor, load_cifar10
from cifar_classifier.models.builder import build_cifar10_model
from cifar_classifier.utils.config import load_config
from cifar_classifier.utils.logging_setup import setup_logging
from cifar_classifier.utils.metrics import evaluate_model
from cifar_classifier.utils.plotting import plot_training_curves


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 classifier")
    parser.add_argument(
        "--config",
        default="configs/cifar10.yaml",
        help="Path to YAML config file (default: configs/cifar10.yaml)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)

    # --- Config ---
    cfg = load_config(args.config)
    ds_cfg  = cfg["dataset"]
    mdl_cfg = cfg["model"]
    aug_cfg = cfg["augmentation"]
    trn_cfg = cfg["training"]
    out_cfg = cfg["output"]

    # --- Data ---
    (X_train, y_train_cat), (X_test, y_test_cat) = load_cifar10()

    datagen = build_augmentor(aug_cfg)
    datagen.fit(X_train)

    # --- Model ---
    model = build_cifar10_model(
        upsample_size=ds_cfg["upsample_size"],
        dense_units=mdl_cfg["dense_units"],
        dropout_rate=mdl_cfg["dropout_rate"],
        backbone_trainable=mdl_cfg["backbone_trainable"],
        learning_rate=trn_cfg["learning_rate"],
    )
    model.summary()

    # --- Callbacks ---
    callbacks = build_callbacks(cfg)

    # --- Training ---
    history = model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=trn_cfg["batch_size"]),
        epochs=trn_cfg["epochs"],
        validation_data=(X_test, y_test_cat),
        callbacks=callbacks,
        verbose=1,
    )

    # --- Evaluation ---
    evaluate_model(
        model=model,
        X_test=X_test,
        y_test_cat=y_test_cat,
        history=history,
        target_accuracy=out_cfg["target_accuracy"],
        dataset_name="CIFAR-10",
    )

    # --- Plots ---
    plot_training_curves(
        history,
        save_path=out_cfg.get("plot_path"),
        title="CIFAR-10 Training Curves",
    )

    # --- Save model ---
    model_path = out_cfg["model_path"]
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    main()
