"""Run MediaPipe Holistic over a whole video and return ISLR-layout landmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from asl.landmarks import N_LANDMARKS, holistic_to_array


def new_holistic(holistic_cfg: dict[str, Any]):
    import mediapipe as mp

    return mp.solutions.holistic.Holistic(**holistic_cfg)


def extract_video(path: str | Path, holistic, max_frames: int = 0) -> tuple[np.ndarray, dict[str, float]]:
    """Return ([T, 543, 3] float32 landmarks, video info: fps, width, height, n_frames, duration_s).

    Pass a fresh Holistic instance (see `new_holistic`) for every clip: in video mode it
    tracks landmarks from frame to frame, and the legacy API has no reset, so reusing one
    would carry the previous clip's tracking into the next. Creating one is cheap.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    info = {"fps": fps, "width": cap.get(cv2.CAP_PROP_FRAME_WIDTH), "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        frames.append(holistic_to_array(holistic.process(rgb)))
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    arr = np.stack(frames) if frames else np.empty((0, N_LANDMARKS, 3), np.float32)
    info["n_frames"] = len(arr)
    info["duration_s"] = len(arr) / fps if fps else float("nan")
    return arr, info
