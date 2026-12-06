"""On-disk fields and atomic writes for the Session 3 clip format."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

SCHEMA_VERSION = 1
EMBEDDING_SIZE = 576
# (degrees counterclockwise, horizontal mirror), in the order used in saved features.
SPATIAL_VARIANTS = ((0, False), (-10, False), (10, False), (0, True))
EMBEDDING_KEYS = ("hand_features", "hand_features_rotate_minus", "hand_features_rotate_plus", "hand_features_mirror")
CORE_FIELDS = {"landmarks", "landmark_mask", "frame_mask", "hand_mask", "crop_source", "frame_indices",
               "image_size", "fps", "source", "stats", "schema_version", "hand_features"}


def source_stamp(path: Path) -> np.ndarray:
    info = path.stat()
    return np.asarray((info.st_size, info.st_mtime_ns), dtype=np.int64)


def cached_stats(path: Path, stamp: np.ndarray, has_video: bool) -> tuple[int, int] | None:
    try:
        with np.load(path, allow_pickle=False) as saved:
            required = CORE_FIELDS | (set(EMBEDDING_KEYS) if has_video else set())
            if (required <= set(saved.files) and int(saved["schema_version"]) == SCHEMA_VERSION
                    and np.array_equal(saved["source"], stamp)):
                frames, crops = saved["stats"]
                return int(frames), int(crops)
    except (OSError, EOFError, ValueError, KeyError, BadZipFile):
        pass
    return None


def save_clip(path: Path, arrays: dict, stamp: np.ndarray) -> tuple[int, int]:
    """Attach masks and publish a complete archive in one rename."""
    points = arrays["landmarks"]
    landmark_mask = np.isfinite(points).all(axis=2)
    hand_mask = arrays["crop_source"] != 0
    frame_mask = landmark_mask.any(axis=1) | hand_mask.any(axis=1)
    stats = (len(points), int(hand_mask.sum()))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            np.savez_compressed(tmp, **arrays, landmark_mask=landmark_mask, hand_mask=hand_mask,
                                frame_mask=frame_mask, source=stamp, stats=np.asarray(stats, np.int32),
                                schema_version=np.int32(SCHEMA_VERSION))
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return stats
