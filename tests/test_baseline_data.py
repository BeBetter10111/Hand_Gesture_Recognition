import numpy as np
import pytest

from asl.baseline_data import LANDMARK_IDS, N_CHANNELS, load_cohort, prepare_sequence


def test_selected_landmarks_preserve_missing_frames_and_padding():
    points = np.full((3, len(LANDMARK_IDS), 3), np.nan, dtype=np.float32)
    points[[0, 2], 0] = (0.5, 0.5, 0)
    values, mask = prepare_sequence(points, np.array([640, 480]), reference_frames=3, max_frames=5)

    assert values.shape == (5, N_CHANNELS)
    np.testing.assert_array_equal(mask, [True, False, True, False, False])
    np.testing.assert_array_equal(values[:, 3], mask)
    assert np.isfinite(values).all()
    assert not values[~mask].any()
    assert np.isnan(points[1]).all()


def test_baseline_requires_signer_disjoint_canonical_labels(tmp_path):
    source_a = tmp_path / "a.npz"
    source_b = tmp_path / "b.npz"
    source_a.touch()
    source_b.touch()
    common = dict(dataset="asl_citizen", label="0", sign="nose", status="saved")
    rows = [dict(common, split="train", signer="P1", features_path=str(source_a)),
            dict(common, split="val", signer="P2", features_path=str(source_b))]

    cohort = load_cohort(rows, ["nose"], dataset="asl_citizen", splits=("train", "val"))
    assert cohort["val"][0].label == 0
    with pytest.raises(ValueError, match="multiple splits"):
        load_cohort([rows[0], dict(rows[1], signer="P1")], ["nose"], dataset="asl_citizen", splits=("train", "val"))
    with pytest.raises(ValueError, match="label mapping"):
        load_cohort([rows[0], dict(rows[1], label="1")], ["nose"], dataset="asl_citizen", splits=("train", "val"))
