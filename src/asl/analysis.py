"""Per-clip statistics computed from a [T, 543, 3] landmark array (used by the pilot and notebook)."""

from __future__ import annotations

import numpy as np

from asl.landmarks import PART_SLICES


def hand_path_length(arr: np.ndarray, hand: str) -> float:
    """Total distance travelled by the hand's centre (normalised image units).

    Only consecutive frames where the hand was detected count, so a hand that is
    missing most of the time also gets a small value.
    """
    pts = arr[:, PART_SLICES[hand], :2]
    ok = ~np.isnan(pts[:, :, 0]).all(axis=1)  # frames where the hand was detected
    centre = np.full((len(pts), 2), np.nan)
    centre[ok] = np.nanmean(pts[ok], axis=1)
    both = ok[1:] & ok[:-1]
    if not both.any():
        return 0.0
    steps = np.linalg.norm(np.diff(centre, axis=0), axis=1)
    return float(steps[both].sum())


def dominant_hand(arr: np.ndarray, ratio: float = 1.5) -> str:
    """'right' / 'left' if one hand moves clearly more (by `ratio`), 'both' if similar, 'none' if no hands.

    Uses MediaPipe's labels, which name the signer's own hands (unmirrored video), so a
    right-handed signer normally gives 'right'.
    """
    r, l = hand_path_length(arr, "right_hand"), hand_path_length(arr, "left_hand")
    if r == 0 and l == 0:
        return "none"
    if r >= ratio * l:
        return "right"
    if l >= ratio * r:
        return "left"
    return "both"


def clip_stats(arr: np.ndarray) -> dict[str, float | str | int]:
    """Detection rate of every part, hand movement and the dominant hand of one clip."""
    out: dict[str, float | str | int] = {"n_frames": int(len(arr))}
    for name, sl in PART_SLICES.items():
        out[f"det_{name}"] = float((~np.isnan(arr[:, sl, 0])).any(axis=1).mean()) if len(arr) else 0.0
    hands = ~np.isnan(arr[:, PART_SLICES["left_hand"], 0]).all(axis=1) | ~np.isnan(
        arr[:, PART_SLICES["right_hand"], 0]
    ).all(axis=1)
    out["det_any_hand"] = float(hands.mean()) if len(arr) else 0.0
    out["path_left"] = hand_path_length(arr, "left_hand")
    out["path_right"] = hand_path_length(arr, "right_hand")
    out["dominant"] = dominant_hand(arr)
    return out


def signer_handedness(dominant_per_clip: list[str]) -> str:
    """Majority vote of clip-level 'left'/'right' labels for one signer ('unknown' if no votes)."""
    votes = [d for d in dominant_per_clip if d in ("left", "right")]
    if not votes:
        return "unknown"
    return "left" if votes.count("left") > votes.count("right") else "right"
