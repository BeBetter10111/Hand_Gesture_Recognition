"""Google - Isolated Sign Language Recognition (Kaggle competition "asl-signs").

~94k clips of 250 signs from 21 signers, already converted to MediaPipe Holistic
landmarks (543 points per frame, see asl.landmarks). There are no videos.
Download needs a Kaggle account that has accepted the competition rules.

Layout after `scripts/download_islr.py`:
    data/raw/islr/train.csv                          path, participant_id, sequence_id, sign
    data/raw/islr/sign_to_prediction_index_map.json
    data/raw/islr/train_landmark_files/<participant_id>/<sequence_id>.parquet
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from asl.config import REPO_ROOT

COMPETITION = "asl-signs"
#: Copy of the competition's sign_to_prediction_index_map.json (250 signs, index order),
#: kept in configs/ so the sign lists can be chosen before downloading ISLR.
VOCAB_FILE = REPO_ROOT / "configs" / "islr_vocab.json"


def load_vocab(path: Path = VOCAB_FILE) -> list[str]:
    """The 250 ISLR sign names, ordered by their official prediction index."""
    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    return [s for s, _ in sorted(mapping.items(), key=lambda kv: kv[1])]


def load_train_csv(root: Path) -> pd.DataFrame:
    """Kaggle train.csv with `signer` (= participant_id) and an absolute `path` column."""
    csv = root / "train.csv"
    if not csv.exists():
        raise FileNotFoundError(f"{csv} missing — run scripts/download_islr.py")
    df = pd.read_csv(csv)
    df["signer"] = df["participant_id"].astype(str)
    df["path"] = [str(root / p) for p in df["path"]]
    return df


def signer_split(df: pd.DataFrame, n_val_signers: int = 3, seed: int = 42) -> pd.Series:
    """Assign whole signers to 'train' or 'val' so no person appears in both.

    ISLR is only used for pre-training; the real test set is ASL Citizen's test signers.
    """
    signers = np.array(sorted(df["signer"].unique()))
    if n_val_signers >= len(signers):
        raise ValueError(f"only {len(signers)} signers, cannot hold out {n_val_signers}")
    val = set(np.random.default_rng(seed).choice(signers, size=n_val_signers, replace=False))
    return df["signer"].map(lambda s: "val" if s in val else "train").rename("split")
