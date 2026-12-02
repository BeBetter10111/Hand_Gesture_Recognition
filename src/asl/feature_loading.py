"""Load saved features for either framework with synchronized training augmentation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from asl.config import from_repo
from asl.feature_store import EMBEDDING_KEYS, SCHEMA_VERSION, SPATIAL_VARIANTS
from asl.landmarks import N_LANDMARKS, PART_SLICES

# Each range pairs corresponding vertices reflected in the canonical MediaPipe v0.10.21
# mesh across x=0. Coordinates match exactly and the remaining vertices lie on x=0.
_FACE_MIRROR_RANGES = ((3, 248, 1), (7, 249, 1), (20, 250, 74), (95, 324, 56),
                       (153, 380, 11), (165, 391, 3), (169, 394, 6), (176, 400, 19),
                       (196, 419, 1), (198, 420, 1), (201, 421, 47))
_POSE_MIRROR_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                      (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32))


def _mirror_map() -> np.ndarray:
    indices = np.arange(N_LANDMARKS)
    for a, b, size in _FACE_MIRROR_RANGES:
        indices[a:a + size] = np.arange(b, b + size)
        indices[b:b + size] = np.arange(a, a + size)
    pose = PART_SLICES["pose"].start
    for a, b in _POSE_MIRROR_PAIRS:
        indices[pose + a], indices[pose + b] = pose + b, pose + a
    left, right = PART_SLICES["left_hand"], PART_SLICES["right_hand"]
    indices[left] = np.arange(right.start, right.stop)
    indices[right] = np.arange(left.start, left.stop)
    return indices


MIRROR_LANDMARKS = _mirror_map()


def transform_landmarks(points: np.ndarray, image_size: np.ndarray, spatial_variant: int,
                        mirror_indices: np.ndarray = MIRROR_LANDMARKS) -> np.ndarray:
    """Rotate in pixel space or reflect and reindex the given landmark layout."""
    angle, mirror = SPATIAL_VARIANTS[spatial_variant]
    if angle:
        points = points.copy()
        width, height = image_size if (image_size > 0).all() else (1, 1)
        radians = np.deg2rad(angle)
        cosine, sine = np.cos(radians), np.sin(radians)
        x = (points[..., 0] - 0.5) * width
        y = (points[..., 1] - 0.5) * height
        points[..., 0] = 0.5 + (cosine * x + sine * y) / width
        points[..., 1] = 0.5 + (-sine * x + cosine * y) / height
    if mirror:
        points = points[:, mirror_indices]
        points[..., 0] = 1 - points[..., 0]
    return points


def load_clip_features(path: str | Path, *, speed: float = 1.0, spatial_variant: int = 0) -> dict:
    """Read one archive and apply the requested spatial variant and temporal resampling."""
    if not np.isfinite(speed) or not 0.5 <= speed <= 2:
        raise ValueError("speed must be between 0.5 and 2")
    if not 0 <= spatial_variant < len(SPATIAL_VARIANTS):
        raise ValueError("invalid spatial variant")
    with np.load(path, allow_pickle=False) as stored:
        if int(stored["schema_version"]) != SCHEMA_VERSION:
            raise ValueError(f"unsupported feature schema in {path}")
        points = stored["landmarks"]
        landmark_mask = stored["landmark_mask"]
        hand_mask = stored["hand_mask"]
        crop_source = stored["crop_source"]
        frame_mask = stored["frame_mask"]
        frame_indices = stored["frame_indices"]
        image_size = stored["image_size"]
        fps = float(stored["fps"])
        embeddings_key = EMBEDDING_KEYS[spatial_variant]
        if embeddings_key not in stored.files and not hand_mask.any():
            # Landmark-only ISLR archives have a single, zero-filled embedding array.
            embeddings_key = EMBEDDING_KEYS[0]
        embeddings = stored[embeddings_key]

    points = transform_landmarks(points, image_size, spatial_variant)
    if SPATIAL_VARIANTS[spatial_variant][1]:
        landmark_mask = landmark_mask[:, MIRROR_LANDMARKS]
        hand_mask = hand_mask[:, ::-1]
        crop_source = crop_source[:, ::-1]

    # Nearest-neighbor sampling keeps masks and crop appearance from the same source frame.
    if not len(points):
        raise ValueError(f"empty feature archive {path}")
    positions = np.arange(0, len(points), speed)
    take = np.rint(positions).astype(np.intp).clip(max=len(points) - 1)
    return {
        "landmarks": np.where(landmark_mask[take, :, None], points[take], 0),
        "hand_features": embeddings[take].astype(np.float32),
        "landmark_mask": landmark_mask[take], "hand_mask": hand_mask[take],
        "frame_mask": frame_mask[take], "crop_source": crop_source[take],
        "frame_indices": frame_indices[take], "image_size": image_size, "fps": fps,
    }


class FeatureDataset:
    """Index a Session 3 manifest and augment training samples reproducibly by epoch."""

    def __init__(self, manifest: str | Path, split: str, *, seed: int = 42, augment: bool = True):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        self.augment = augment and split == "train"
        self.seed = seed
        self.epoch = 0
        with Path(manifest).open(encoding="utf-8", newline="") as handle:
            self.rows = [row for row in csv.DictReader(handle) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"no {split} clips in {manifest}")
        if any(row["status"] not in {"saved", "cached"} for row in self.rows):
            raise ValueError(f"incomplete {split} features in {manifest}. Resume extraction first.")

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        speed, variant = 1.0, 0
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, index % len(self.rows)])
            speed = float(rng.uniform(0.8, 1.25))
            variant = int(rng.integers(len(SPATIAL_VARIANTS)))
        clip = load_clip_features(from_repo(row["features_path"]), speed=speed, spatial_variant=variant)
        return {**clip, "label": int(row["label"]), "sign": row["sign"], "signer": row["signer"]}
