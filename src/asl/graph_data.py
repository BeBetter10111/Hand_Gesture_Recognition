"""Align graph inputs and archived crop embeddings for Session 5."""

from __future__ import annotations

import numpy as np
from torch.utils.data import Dataset

from asl.baseline_data import LANDMARK_IDS, prepare_sequence, read_landmarks, sequence_indices
from asl.feature_store import EMBEDDING_KEYS, EMBEDDING_SIZE, SCHEMA_VERSION, SPATIAL_VARIANTS
from asl.landmarks import N_LANDMARKS


class GraphClips(Dataset):
    def __init__(self, clips, *, crops: bool, training: bool, seed: int, reference_frames: int, max_frames: int,
                 compact: bool = False):
        self.clips = clips
        self.crops = crops
        self.compact = compact
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.reference_frames = reference_frames
        self.max_frames = max_frames
        self.cache = {}

    def __len__(self):
        return len(self.clips)

    def _load(self, path):
        if not self.crops:
            points, size = read_landmarks(path)
            if self.compact:
                if len(points) > self.max_frames:
                    take = sequence_indices(len(points), self.max_frames, self.max_frames, 1.0)
                    points = points[take]
                # Keep the ISLR pretraining cache small on CPU notebook runners.
                points = points.astype(np.float16)
            return points, size, None, None

        with np.load(path, allow_pickle=False) as archive:
            if int(archive["schema_version"]) != SCHEMA_VERSION:
                raise ValueError(f"unsupported feature schema in {path}")
            points = archive["landmarks"]
            size = archive["image_size"]
            keys = EMBEDDING_KEYS if self.training else EMBEDDING_KEYS[:1]
            crops = [archive[key] for key in keys]
            hand_mask = archive["hand_mask"]
        if not len(points) or points.shape[1:] != (N_LANDMARKS, 3):
            raise ValueError(f"expected nonempty ISLR-layout landmarks in {path}")
        if hand_mask.shape != (len(points), 2) or any(x.shape != (len(points), 2, EMBEDDING_SIZE) for x in crops):
            raise ValueError(f"crop arrays are not frame-aligned in {path}")
        return points[:, LANDMARK_IDS], size, crops, hand_mask

    def __getitem__(self, index):
        clip = self.clips[index]
        if index not in self.cache:
            self.cache[index] = self._load(clip.path)
        points, size, crops, hand_mask = self.cache[index]
        speed, variant = 1.0, 0
        if self.training:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            speed = float(rng.uniform(0.8, 1.25))
            variant = int(rng.integers(len(SPATIAL_VARIANTS)))
        sequence, frame_mask = prepare_sequence(points.astype(np.float32, copy=False), size,
                                               reference_frames=self.reference_frames, max_frames=self.max_frames,
                                               speed=speed, variant=variant)
        sample = {"landmarks": sequence.reshape(self.max_frames, len(LANDMARK_IDS), 4), "frame_mask": frame_mask}
        if crops is not None:
            take = sequence_indices(len(points), self.reference_frames, self.max_frames, speed)
            mask = hand_mask[take]
            if SPATIAL_VARIANTS[variant][1]:
                # The archive already stores the mirrored crop vectors in mirrored side order.
                mask = mask[:, ::-1]
            embedding = np.zeros((self.max_frames, 2, EMBEDDING_SIZE), dtype=np.float32)
            observed = np.zeros((self.max_frames, 2), dtype=bool)
            embedding[:len(take)] = np.where(mask[..., None], crops[variant][take], 0)
            observed[:len(take)] = mask
            sample.update(hand_features=embedding, hand_mask=observed, frame_mask=frame_mask | observed.any(axis=1))
        return sample, clip.label
