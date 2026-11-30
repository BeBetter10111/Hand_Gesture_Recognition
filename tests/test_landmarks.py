import numpy as np
import pandas as pd
import pytest

from asl.landmarks import (
    COLUMNS,
    N_LANDMARKS,
    PART_SLICES,
    array_to_islr_dataframe,
    detection_rates,
    holistic_to_array,
    load_islr_parquet,
    save_islr_parquet,
    validate_islr_dataframe,
)


class _LM:
    def __init__(self, n, value):
        self.landmark = [type("P", (), {"x": value, "y": value, "z": value})() for _ in range(n)]


class _Results:
    def __init__(self, face=None, left=None, pose=None, right=None):
        self.face_landmarks = face
        self.left_hand_landmarks = left
        self.pose_landmarks = pose
        self.right_hand_landmarks = right


def test_layout_constants():
    assert N_LANDMARKS == 543
    assert PART_SLICES["face"] == slice(0, 468)
    assert PART_SLICES["left_hand"] == slice(468, 489)
    assert PART_SLICES["pose"] == slice(489, 522)
    assert PART_SLICES["right_hand"] == slice(522, 543)


def test_holistic_to_array_fills_parts_and_nan():
    arr = holistic_to_array(_Results(face=_LM(468, 0.1), right=_LM(21, 0.9)))
    assert arr.shape == (543, 3) and arr.dtype == np.float32
    assert np.allclose(arr[PART_SLICES["face"]], 0.1)
    assert np.allclose(arr[PART_SLICES["right_hand"]], 0.9)
    assert np.isnan(arr[PART_SLICES["left_hand"]]).all()
    assert np.isnan(arr[PART_SLICES["pose"]]).all()


def test_refined_face_is_rejected():
    with pytest.raises(ValueError, match="refine_face_landmarks"):
        holistic_to_array(_Results(face=_LM(478, 0.1)))


def test_dataframe_matches_islr_format(tmp_path):
    rng = np.random.default_rng(0)
    arr = rng.random((3, N_LANDMARKS, 3)).astype(np.float32)
    arr[1, PART_SLICES["left_hand"]] = np.nan
    df = array_to_islr_dataframe(arr, first_frame=20)

    assert list(df.columns) == COLUMNS
    assert len(df) == 3 * N_LANDMARKS
    assert df.loc[0, "row_id"] == "20-face-0"
    assert df.loc[468, "row_id"] == "20-left_hand-0"
    assert df.loc[489, "row_id"] == "20-pose-0"
    assert df.loc[542, "row_id"] == "20-right_hand-20"
    assert df["frame"].dtype == np.int16 and df["landmark_index"].dtype == np.int16
    validate_islr_dataframe(df)

    path = save_islr_parquet(arr, tmp_path / "clip.parquet", first_frame=20)
    back = load_islr_parquet(path)
    assert np.allclose(back, arr, equal_nan=True)
    rates = detection_rates(back)
    assert rates["left_hand"] == pytest.approx(2 / 3) and rates["face"] == 1.0


def test_validate_catches_wrong_order():
    df = array_to_islr_dataframe(np.zeros((1, N_LANDMARKS, 3), np.float32))
    shuffled = pd.concat([df.iloc[468:], df.iloc[:468]], ignore_index=True)
    with pytest.raises(ValueError):
        validate_islr_dataframe(shuffled)
