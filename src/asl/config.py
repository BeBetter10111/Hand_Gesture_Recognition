"""Tiny config + reproducibility helpers shared by every script and notebook."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = REPO_ROOT / "configs" / "default.yaml") -> dict[str, Any]:
    """Load a YAML config. Relative paths under `paths:` are resolved against the repo root."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for key, value in (cfg.get("paths") or {}).items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else REPO_ROOT / p
    return cfg


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and — if installed in this environment — PyTorch and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def repo_relative(path: str | Path) -> str:
    """Path as stored in split tables: relative to the repo root, with '/' (portable across OSes)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:  # outside the repo (e.g. data on another drive): keep it absolute
        return p.as_posix()


def from_repo(path: str | Path) -> Path:
    """Inverse of `repo_relative`: absolute Path for a path read from a split table."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
