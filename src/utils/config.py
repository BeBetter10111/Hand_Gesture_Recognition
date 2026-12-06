from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve(path) -> Path:
    """Turn a project-relative path into an absolute one."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(resolve(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)