"""
callbacks/factory.py
====================
Helpers to create standard Keras training callbacks from config dicts.
"""

import logging
from pathlib import Path
from typing import List, Optional

import tensorflow as tf

logger = logging.getLogger(__name__)


def build_callbacks(
    cfg: dict,
    checkpoint_path: Optional[str] = None,
) -> List[tf.keras.callbacks.Callback]:
    """
    Build a list of Keras callbacks from a training config dict.

    Expected config keys (all optional)
    ------------------------------------
    callbacks.early_stopping
        monitor, patience, restore_best_weights
    callbacks.reduce_lr
        monitor, factor, patience, min_lr
    callbacks.checkpoint
        filepath, monitor, save_best_only
        (overridden by *checkpoint_path* if supplied)

    Parameters
    ----------
    cfg : dict
        The full training config (as loaded from a YAML file).
    checkpoint_path : str, optional
        Override the checkpoint filepath in cfg.

    Returns
    -------
    list[tf.keras.callbacks.Callback]
    """
    cb_cfg = cfg.get("callbacks", {})
    callbacks: List[tf.keras.callbacks.Callback] = []

    # --- EarlyStopping ---
    es_cfg = cb_cfg.get("early_stopping")
    if es_cfg:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=es_cfg.get("monitor", "val_accuracy"),
                patience=es_cfg.get("patience", 10),
                restore_best_weights=es_cfg.get("restore_best_weights", True),
                verbose=1,
            )
        )
        logger.debug("Added EarlyStopping  monitor=%s", es_cfg.get("monitor"))

    # --- ReduceLROnPlateau ---
    lr_cfg = cb_cfg.get("reduce_lr")
    if lr_cfg:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=lr_cfg.get("monitor", "val_loss"),
                factor=lr_cfg.get("factor", 0.2),
                patience=lr_cfg.get("patience", 3),
                min_lr=lr_cfg.get("min_lr", 1e-7),
                verbose=1,
            )
        )
        logger.debug("Added ReduceLROnPlateau  monitor=%s", lr_cfg.get("monitor"))

    # --- ModelCheckpoint ---
    ckpt_cfg = cb_cfg.get("checkpoint")
    path = checkpoint_path or (ckpt_cfg.get("filepath") if ckpt_cfg else None)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=path,
                monitor=(ckpt_cfg or {}).get("monitor", "val_accuracy"),
                save_best_only=(ckpt_cfg or {}).get("save_best_only", True),
                verbose=1,
            )
        )
        logger.debug("Added ModelCheckpoint  path=%s", path)

    return callbacks
