"""Prepare the graph classifier inputs shared by training and CPU inference."""

from __future__ import annotations

import numpy as np

from asl.baseline_data import LANDMARK_IDS, prepare_sequence, sequence_indices
from asl.feature_store import EMBEDDING_SIZE, SPATIAL_VARIANTS


def prepare_graph_inputs(points, size, *, reference_frames, max_frames, speed=1.0, variant=0,
                         hand_features=None, hand_mask=None):
    sequence, frame_mask = prepare_sequence(points.astype(np.float32, copy=False), size,
                                           reference_frames=reference_frames, max_frames=max_frames,
                                           speed=speed, variant=variant)
    sample = {"landmarks": sequence.reshape(max_frames, len(LANDMARK_IDS), 4), "frame_mask": frame_mask}
    if hand_features is not None:
        take = sequence_indices(len(points), reference_frames, max_frames, speed)
        mask = hand_mask[take]
        if SPATIAL_VARIANTS[variant][1]:
            # Mirrored feature arrays already store embeddings in mirrored side order.
            mask = mask[:, ::-1]
        embedding = np.zeros((max_frames, 2, EMBEDDING_SIZE), dtype=np.float32)
        observed = np.zeros((max_frames, 2), dtype=bool)
        embedding[:len(take)] = np.where(mask[..., None], hand_features[take], 0)
        observed[:len(take)] = mask
        sample.update(hand_features=embedding, hand_mask=observed, frame_mask=frame_mask | observed.any(axis=1))
    return sample
