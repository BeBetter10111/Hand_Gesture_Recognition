import numpy as np

from asl.hand_detection import HandTracker


def test_crossing_hands_follow_anatomical_references():
    tracker = HandTracker(max_gap=2, width=100, height=100)
    boxes = np.array([[20, 40, 40, 60, 0.9], [60, 40, 80, 60, 0.8]])
    hands = np.array([[30, 50], [70, 50]])
    missing = np.full((2, 2), np.nan)

    first, first_matches = tracker.update(0, boxes, hands, missing)
    crossed, crossed_matches = tracker.update(1, boxes, hands[::-1], missing)

    np.testing.assert_allclose(first, boxes)
    np.testing.assert_allclose(crossed, boxes[::-1])
    assert first_matches.all() and crossed_matches.all()


def test_dropout_keeps_identity_without_inventing_boxes():
    tracker = HandTracker(max_gap=1, width=100, height=100)
    box = np.array([[20, 40, 40, 60, 0.9]])
    hands = np.array([[np.nan, np.nan], [30, 50]])
    missing = np.full((2, 2), np.nan)

    tracker.update(0, box, hands, missing)
    dropped, matches = tracker.update(1, np.empty((0, 5)), missing, missing)
    assert np.isnan(dropped).all() and not matches.any()
    resumed, matches = tracker.update(2, box, missing, missing)
    assert np.isnan(resumed[0]).all() and not matches.any()
    np.testing.assert_allclose(resumed[1], box[0])
    expired, _ = tracker.update(5, box, missing, missing)
    assert np.isnan(expired).all()


def test_one_box_cannot_claim_both_hands():
    tracker = HandTracker(max_gap=2, width=100, height=100)
    box = np.array([[20, 40, 40, 60, 0.9]])
    hands = np.array([[31, 50], [35, 50]])
    tracked, matches = tracker.update(0, box, hands, np.full((2, 2), np.nan))

    np.testing.assert_array_equal(matches, [True, False])
    assert np.isnan(tracked[1]).all()
