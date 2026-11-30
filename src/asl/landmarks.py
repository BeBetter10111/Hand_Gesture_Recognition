"""Google ISLR 543-landmark layout and conversion helpers.

The Kaggle "Google - Isolated Sign Language Recognition" (asl-signs) dataset stores one
parquet file per clip. Each frame has 543 rows, always in this order:

    face        468 rows  (landmark_index 0..467)   MediaPipe Face Mesh, no iris refinement
    left_hand    21 rows  (landmark_index 0..20)
    pose         33 rows  (landmark_index 0..32)
    right_hand   21 rows  (landmark_index 0..20)

Columns: frame, row_id ("{frame}-{type}-{landmark_index}"), type, landmark_index, x, y, z.
A part that MediaPipe did not detect in a frame keeps its rows, with x/y/z = NaN.

Because the row order is fixed, a clip can be loaded as an array of shape [T, 543, 3]
with a plain reshape. All extraction in this project writes the same layout, so models
can be pre-trained on ISLR and fine-tuned on our own extracted data without changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# (part name, number of landmarks) in ISLR row order.
ISLR_PARTS: tuple[tuple[str, int], ...] = (
    ("face", 468),
    ("left_hand", 21),
    ("pose", 33),
    ("right_hand", 21),
)
N_LANDMARKS = sum(n for _, n in ISLR_PARTS)  # 543
COLUMNS = ["frame", "row_id", "type", "landmark_index", "x", "y", "z"]


def _part_slices() -> dict[str, slice]:
    out, start = {}, 0
    for name, n in ISLR_PARTS:
        out[name] = slice(start, start + n)
        start += n
    return out


#: Index ranges of each part inside the 543 axis, e.g. arr[:, PART_SLICES["left_hand"]].
PART_SLICES: dict[str, slice] = _part_slices()

# Attribute names on a legacy `mp.solutions.holistic` result, keyed by ISLR part name.
_HOLISTIC_ATTRS = {
    "face": "face_landmarks",
    "left_hand": "left_hand_landmarks",
    "pose": "pose_landmarks",
    "right_hand": "right_hand_landmarks",
}


def holistic_to_array(results: Any) -> np.ndarray:
    """Convert one MediaPipe Holistic result into a [543, 3] float32 array (NaN = missing).

    Expects `refine_face_landmarks=False` (468 face points), like ISLR. Raises if the
    face mesh has a different size, so a wrong Holistic setting is caught immediately.
    """
    arr = np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)
    for name, n in ISLR_PARTS:
        lms = getattr(results, _HOLISTIC_ATTRS[name], None)
        if lms is None:
            continue
        pts = lms.landmark
        if len(pts) != n:
            raise ValueError(
                f"{name}: got {len(pts)} landmarks, expected {n}. "
                "Use Holistic(refine_face_landmarks=False) to match the ISLR layout."
            )
        arr[PART_SLICES[name]] = [(p.x, p.y, p.z) for p in pts]
    return arr


def array_to_islr_dataframe(arr: np.ndarray, first_frame: int = 0) -> pd.DataFrame:
    """Turn a [T, 543, 3] array into a DataFrame with exactly the ISLR columns and row order."""
    arr = np.asarray(arr)
    if arr.ndim != 3 or arr.shape[1:] != (N_LANDMARKS, 3):
        raise ValueError(f"expected shape [T, {N_LANDMARKS}, 3], got {arr.shape}")
    t = arr.shape[0]

    types = np.concatenate([[name] * n for name, n in ISLR_PARTS])
    lm_index = np.concatenate([np.arange(n) for _, n in ISLR_PARTS]).astype(np.int16)
    frames = np.repeat(np.arange(first_frame, first_frame + t, dtype=np.int16), N_LANDMARKS)
    types_t = np.tile(types, t)
    lm_t = np.tile(lm_index, t)
    flat = arr.reshape(-1, 3).astype(np.float64)

    row_id = [f"{f}-{ty}-{i}" for f, ty, i in zip(frames, types_t, lm_t)]
    return pd.DataFrame(
        {
            "frame": frames,
            "row_id": row_id,
            "type": types_t,
            "landmark_index": lm_t,
            "x": flat[:, 0],
            "y": flat[:, 1],
            "z": flat[:, 2],
        },
        columns=COLUMNS,
    )


def save_islr_parquet(arr: np.ndarray, path: str | Path, first_frame: int = 0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array_to_islr_dataframe(arr, first_frame).to_parquet(path, index=False)
    return path


def validate_islr_dataframe(df: pd.DataFrame) -> None:
    """Raise ValueError if `df` does not follow the ISLR layout."""
    if list(df.columns) != COLUMNS:
        raise ValueError(f"columns {list(df.columns)} != {COLUMNS}")
    if len(df) % N_LANDMARKS:
        raise ValueError(f"{len(df)} rows is not a multiple of {N_LANDMARKS}")
    t = len(df) // N_LANDMARKS
    expected_types = np.tile(np.concatenate([[name] * n for name, n in ISLR_PARTS]), t)
    if not np.array_equal(df["type"].to_numpy(), expected_types):
        raise ValueError("part order inside a frame is not face, left_hand, pose, right_hand")
    expected_idx = np.tile(np.concatenate([np.arange(n) for _, n in ISLR_PARTS]), t)
    if not np.array_equal(df["landmark_index"].to_numpy(), expected_idx):
        raise ValueError("landmark_index sequence does not match the ISLR layout")
    frames = df["frame"].to_numpy().reshape(t, N_LANDMARKS)
    if not (frames == frames[:, :1]).all():
        raise ValueError("a frame block contains mixed frame numbers")


def load_islr_parquet(path: str | Path) -> np.ndarray:
    """Load any ISLR-layout parquet (Kaggle's or ours) as a [T, 543, 3] float32 array."""
    df = pd.read_parquet(path, columns=["x", "y", "z"])
    if len(df) % N_LANDMARKS:
        raise ValueError(f"{path}: {len(df)} rows is not a multiple of {N_LANDMARKS}")
    return df.to_numpy(dtype=np.float32).reshape(-1, N_LANDMARKS, 3)


def detection_rates(arr: np.ndarray) -> dict[str, float]:
    """Fraction of frames in which each part was detected (any non-NaN landmark)."""
    return {
        name: float((~np.isnan(arr[:, sl, 0])).any(axis=1).mean()) if len(arr) else 0.0
        for name, sl in PART_SLICES.items()
    }
