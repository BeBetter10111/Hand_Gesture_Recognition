import numpy as np

from asl.feature_store import EMBEDDING_SIZE
from asl.landmarks import N_LANDMARKS, PART_SLICES
from asl.live_recognition import HandFrame, SignSegmenter


def hand_frame(x):
    points = np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)
    pose = PART_SLICES["pose"].start
    points[pose + 11] = [0.35, 0.4, 0]
    points[pose + 12] = [0.65, 0.4, 0]
    if x is not None:
        points[PART_SLICES["right_hand"]] = [x, 0.45, 0]
    return HandFrame(points, np.zeros((2, EMBEDDING_SIZE), np.float16), np.array([False, x is not None]))


def test_pause_finishes_sign_and_retains_only_short_trailing_context():
    segmenter = SignSegmenter()
    positions = [0.4] * 5 + [0.43, 0.46, 0.49, 0.52, 0.55] + [0.55] * 9
    events = []
    for i, position in enumerate(positions):
        event = segmenter.push(i / 12, hand_frame(position), 0.75)
        if event is not None:
            events.append(event)
    assert len(events) == 1
    assert 5 < len(events[0]) < 15
    assert not segmenter.signing


def test_capture_gap_does_not_join_unrelated_hand_frames():
    segmenter = SignSegmenter()
    for i, position in enumerate([0.4, 0.43, 0.46, 0.49]):
        segmenter.push(i / 12, hand_frame(position), 0.75)
    assert segmenter.signing
    assert segmenter.push(2.0, hand_frame(None), 0.75) is None
    assert not segmenter.signing
