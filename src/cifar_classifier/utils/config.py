"""
utils/config.py
===============
YAML configuration loader.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(path: str) -> Dict[str, Any]:
    """
    Load a YAML config file and return it as a plain dict.

    Parameters
    ----------
    path : str
        Path to the YAML file.

    Returns
    -------
    dict
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r") as fh:
        cfg = yaml.safe_load(fh)

    logger.info("Config loaded from %s", config_path)
    return cfg
