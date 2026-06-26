#!/usr/bin/env python3
"""
scripts/train_cifar100.py
=========================
CLI entrypoint for training the CIFAR-100 ResNet50V2 classifier.

Usage
-----
    python scripts/train_cifar100.py
    python scripts/train_cifar100.py --config configs/cifar100.yaml
    python scripts/train_cifar100.py --upsample 5   # 160x160 if RAM is tight
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cifar_classifier.callbacks.factory import build_callbacks
from cifar_classifier.data.loader import build_augmentor, load_cifar100
from cifar_classifier.models.builder import build_cifar100_model
from cifar_classifier.utils.config import load_config
from cifar_classifier.utils.logging_setup import setup_logging
from cifar_classifier.utils.metrics import evaluate_model
from cifar_classifier.utils.plotting import plot_training_curves


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-100 classifier")
    parser.add_argument(
        "--config",
        default="configs/cifar100.yaml",
        help="Path to YAML config file (default: configs/cifar100.yaml)",
    )
    parser.add_argument(
        "--upsample",
        type=int,
        default=None,
        help="Override upsample_size (e.g. 5 → 160×160 to save RAM)",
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

    upsample = args.upsample or ds_cfg["upsample_size"]

    # --- Data ---
    (X_train, y_train_cat), (X_test, y_test_cat) = load_cifar100()

    datagen = build_augmentor(aug_cfg)
    datagen.fit(X_train)

    # --- Model ---
    model = build_cifar100_model(
        upsample_size=upsample,
        dense_units=mdl_cfg["dense_units"],
        dropout_rates=mdl_cfg["dropout_rates"],
        backbone_trainable=mdl_cfg["backbone_trainable"],
        learning_rate=trn_cfg["learning_rate"],
    )
    model.summary()

    # --- Callbacks ---
    best_path = out_cfg.get("best_model_path")
    callbacks = build_callbacks(cfg, checkpoint_path=best_path)

    # --- Training ---
    history = model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=trn_cfg["batch_size"]),
        epochs=trn_cfg["epochs"],
        validation_data=(X_test, y_test_cat),
        callbacks=callbacks,
        verbose=1,
    )

    # --- Load best checkpoint for evaluation ---
    import tensorflow as tf
    if best_path and Path(best_path).exists():
        print(f"\nLoading best checkpoint from {best_path} …")
        model = tf.keras.models.load_model(best_path)

    # --- Evaluation ---
    evaluate_model(
        model=model,
        X_test=X_test,
        y_test_cat=y_test_cat,
        history=history,
        target_accuracy=out_cfg["target_accuracy"],
        dataset_name="CIFAR-100",
    )

    # --- Plots ---
    plot_training_curves(
        history,
        save_path=out_cfg.get("plot_path"),
        title="CIFAR-100 Training Curves",
    )

    # --- Save final model ---
    model_path = out_cfg["model_path"]
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    main()
