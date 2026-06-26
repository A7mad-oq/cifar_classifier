"""
utils/plotting.py
=================
Training curve visualisation helpers.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def plot_training_curves(history, save_path: str = None, title: str = "Training") -> None:
    """
    Plot accuracy and loss curves from a Keras History object.

    Parameters
    ----------
    history : keras History
    save_path : str, optional
        If given, the figure is saved to this path (PNG recommended).
    title : str
        Figure super-title.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed — skipping plot generation.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Accuracy
    ax1.plot(history.history["accuracy"], label="Train")
    ax1.plot(history.history["val_accuracy"], label="Validation")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history["loss"], label="Train")
    ax2.plot(history.history["val_loss"], label="Validation")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Training curves saved to %s", save_path)
    else:
        plt.show()

    plt.close(fig)
