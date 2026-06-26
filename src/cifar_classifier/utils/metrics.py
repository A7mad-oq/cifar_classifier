"""
utils/metrics.py
================
Evaluation helpers: compute metrics and print a summary report.
"""

import logging
from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

logger = logging.getLogger(__name__)


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test_cat: np.ndarray,
    history,
    target_accuracy: float = 0.90,
    dataset_name: str = "CIFAR",
) -> Dict[str, float]:
    """
    Run inference on the test set and return a metrics dict.

    Parameters
    ----------
    model : tf.keras.Model
    X_test : np.ndarray
    y_test_cat : np.ndarray  one-hot encoded labels
    history : keras History object
    target_accuracy : float   threshold for the success banner
    dataset_name : str        used in printed output

    Returns
    -------
    dict with keys: train_accuracy, test_accuracy, f1_score
    """
    logger.info("Evaluating %s model …", dataset_name)

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test_cat, axis=1)

    test_acc = float(accuracy_score(y_true, y_pred))
    train_acc = float(history.history["accuracy"][-1])
    f1 = float(f1_score(y_true, y_pred, average="weighted"))

    print(f"\n{'='*48}")
    print(f"  {dataset_name} — FINAL RESULTS")
    print(f"{'='*48}")
    print(f"  Training Accuracy : {train_acc * 100:.2f}%")
    print(f"  Test Accuracy     : {test_acc  * 100:.2f}%")
    print(f"  F1-Score (weighted): {f1       * 100:.2f}%")
    print(f"{'='*48}")

    if test_acc >= target_accuracy:
        print(f"  ✅  SUCCESS — target {target_accuracy*100:.0f}% met!")
    else:
        delta = (target_accuracy - test_acc) * 100
        print(f"  ⚠️  {delta:.1f}% below target. Try more epochs.")

    print(f"\nDetailed Classification Report:\n")
    print(classification_report(y_true, y_pred))

    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "f1_score": f1,
    }
