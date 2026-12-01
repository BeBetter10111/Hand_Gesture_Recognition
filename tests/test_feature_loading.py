import csv

import numpy as np
import pytest

from asl.feature_loading import FeatureDataset, MIRROR_LANDMARKS, load_clip_features
from asl.feature_store import EMBEDDING_KEYS, cached_stats, save_clip
from asl.landmarks import N_LANDMARKS, PART_SLICES


@pytest.fixture
def saved_clip(tmp_path):
    path = tmp_path / "clip.npz"
    points = np.full((4, N_LANDMARKS, 3), np.nan, np.float32)
    left = PART_SLICES["left_hand"].start
    pose_left = PART_SLICES["pose"].start + 15
    points[0, [33, left, pose_left]] = (0.75, 0.5, 0.1)
    sources = np.array([[1, 0], [0, 0], [0, 2], [1, 1]], np.uint8)
    embeddings = np.zeros((4, 2, 576), np.float16)
    embeddings[sources != 0] = 1
    arrays = {
        "landmarks": points, "crop_source": sources, "frame_indices": np.arange(4),
        "image_size": np.array([640, 320]), "fps": np.float32(30),
        **{key: embeddings * (index + 1) for index, key in enumerate(EMBEDDING_KEYS)},
    }
    arrays[EMBEDDING_KEYS[-1]] = arrays[EMBEDDING_KEYS[-1]][:, ::-1]
    stamp = np.array([123, 456])
    assert save_clip(path, arrays, stamp) == (4, 4)
    return path, stamp


def test_resume_uses_matching_source_and_rejects_corrupt_archives(saved_clip):
    path, stamp = saved_clip
    assert cached_stats(path, stamp, has_video=True) == (4, 4)
    assert cached_stats(path, stamp + 1, has_video=True) is None
    path.write_bytes(b"interrupted write")
    assert cached_stats(path, stamp, has_video=True) is None


def test_mirror_and_speed_keep_landmarks_hands_and_masks_synchronized(saved_clip):
    path, _ = saved_clip
    clip = load_clip_features(path, spatial_variant=3, speed=2)
    np.testing.assert_array_equal(MIRROR_LANDMARKS[MIRROR_LANDMARKS], np.arange(N_LANDMARKS))
    np.testing.assert_array_equal(clip["frame_indices"], [0, 2])
    np.testing.assert_array_equal(clip["crop_source"], [[0, 1], [2, 0]])
    np.testing.assert_array_equal(clip["hand_mask"], [[False, True], [True, False]])
    np.testing.assert_array_equal(clip["hand_features"][:, :, 0], [[0, 4], [4, 0]])
    right = PART_SLICES["right_hand"].start
    pose_right = PART_SLICES["pose"].start + 16
    np.testing.assert_allclose(clip["landmarks"][0, [263, right, pose_right]], [[0.25, 0.5, 0.1]] * 3)
    assert not clip["landmark_mask"][1].any()
    assert clip["frame_mask"].all()  # the second frame still has a valid crop


def test_rotation_uses_pixel_aspect_and_matching_crop_features(saved_clip):
    path, _ = saved_clip
    clip = load_clip_features(path, spatial_variant=2)
    angle = np.deg2rad(10)
    np.testing.assert_allclose(clip["landmarks"][0, 33],
                               [0.5 + np.cos(angle) / 4, 0.5 - np.sin(angle) / 2, 0.1])
    assert clip["hand_features"][0, 0, 0] == 3
    assert not clip["frame_mask"][1]
    assert not clip["landmarks"][1].any()


def test_validation_loads_original_features_even_when_augmentation_is_enabled(saved_clip, tmp_path):
    path, _ = saved_clip
    manifest = tmp_path / "features.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "status", "features_path", "label", "sign", "signer"])
        writer.writerow(["val", "saved", path, 7, "test-sign", "test-signer"])
    val = FeatureDataset(manifest, "val")
    val.set_epoch(5)
    actual = val[0]
    expected = load_clip_features(path)
    for key in ("landmarks", "hand_features", "frame_mask", "frame_indices"):
        np.testing.assert_array_equal(actual[key], expected[key])
    assert actual["label"] == 7
