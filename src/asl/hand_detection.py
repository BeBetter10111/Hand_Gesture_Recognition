"""CPU YOLO boxes and anatomical hand tracks for unmirrored signing videos."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import import_module
from itertools import product
from pathlib import Path
from typing import Iterator, Protocol

import cv2
import numpy as np

from asl.analysis import dominant_hand
from asl.extract import new_holistic
from asl.landmarks import PART_SLICES, holistic_to_array

SIDES = ("left", "right")


class HandBoxDetector(Protocol):
    def detect(self, frames: list[np.ndarray]) -> list[np.ndarray]: ...


def hand_class_ids(names: dict[int, str]) -> list[int]:
    return [index for index, name in names.items()
            if name.strip().lower().replace("-", "_").replace(" ", "_")
            in {"hand", "hands", "left_hand", "right_hand"}]


class YoloHands:
    def __init__(self, weights: Path, *, image_size: int, confidence: float, iou: float, cpu_threads: int):
        # With these Windows wheels, Holistic's native DLL must load before PyTorch.
        if sys.platform == "win32":
            import_module("mediapipe")
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(cpu_threads)
        self.model = YOLO(str(weights), task="detect")
        self.classes = hand_class_ids(self.model.names)
        if self.model.task != "detect" or not self.classes:
            raise ValueError(f"{weights} must be a YOLO object detector with a hand class")
        self.options = dict(device="cpu", imgsz=image_size, conf=confidence, iou=iou, max_det=8,
                            classes=self.classes, agnostic_nms=True, verbose=False)

    def detect(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Return pixel XYXY boxes and confidences for each BGR frame."""
        results = self.model.predict(frames, **self.options)
        return [np.column_stack((result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()))
                for result in results]


@dataclass
class Track:
    box: np.ndarray
    frame: int
    velocity: np.ndarray


class HandTracker:
    """Associate current detections with two fixed slots, the signer's left and right."""

    def __init__(self, max_gap: int, width: int, height: int):
        self.max_gap = max_gap
        self.diagonal = np.hypot(width, height)
        self.tracks: dict[int, Track] = {}

    def update(self, frame: int, detections: np.ndarray, hands: np.ndarray,
               wrists: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return [left, right] detections and which are directly anchored by hand landmarks."""
        tracked = np.full((2, 5), np.nan, dtype=np.float32)
        anchored = np.zeros(2, dtype=bool)
        if not len(detections):
            return tracked, anchored

        centres = (detections[:, :2] + detections[:, 2:4]) / 2
        sizes = np.maximum(detections[:, 2:4] - detections[:, :2], 1)
        half_sizes = sizes / 2
        # Outcomes are ordered by hand-landmark matches, total matches, then fit.
        unmatched = (-1, False, 0.0)
        choices = [[unmatched], [unmatched]]
        for side in range(2):
            if np.isfinite(hands[side]).all():
                distance = np.linalg.norm((centres - hands[side]) / half_sizes, axis=1)
                choices[side].extend((i, True, distance[i]) for i in np.flatnonzero(distance <= 1.25))
                continue

            previous = self.tracks.get(side)
            distance = np.full(len(detections), np.inf)
            if previous is not None and frame - previous.frame <= self.max_gap + 1:
                gap = frame - previous.frame
                previous_centre = (previous.box[:2] + previous.box[2:4]) / 2
                allowed = np.minimum(0.65 * sizes.max(axis=1) + gap * self.diagonal * 0.01,
                                     self.diagonal * 0.13)
                predicted = previous_centre + previous.velocity * min(gap, 2)
                distance = np.linalg.norm(centres - predicted, axis=1) / allowed

            if np.isfinite(wrists[side]).all():
                # A wrist can sit just outside the visible hand box.
                wrist_distance = np.linalg.norm((centres - wrists[side]) / half_sizes, axis=1) / 1.5
                distance = np.minimum(distance, wrist_distance)
            choices[side].extend((i, False, distance[i]) for i in np.flatnonzero(distance <= 1))

        assignments = (pair for pair in product(*choices) if pair[0][0] < 0 or pair[0][0] != pair[1][0])
        best = max(assignments, key=lambda pair: (
            sum(anchor for _, anchor, _ in pair),
            sum(i >= 0 for i, _, _ in pair),
            -sum(cost - 0.05 * detections[i, 4] for i, _, cost in pair if i >= 0),
        ))
        for side, (index, anchor, _) in enumerate(best):
            if index < 0:
                continue
            previous = self.tracks.get(side)
            velocity = np.zeros(2)
            if previous is not None and frame - previous.frame <= self.max_gap + 1:
                previous_centre = (previous.box[:2] + previous.box[2:4]) / 2
                velocity = (centres[index] - previous_centre) / (frame - previous.frame)
            tracked[side] = detections[index]
            anchored[side] = anchor
            self.tracks[side] = Track(detections[index], frame, velocity)
        return tracked, anchored


def label_references(result, landmarks: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    hands = np.full((2, 2), np.nan)
    wrists = np.full((2, 2), np.nan)
    for i, side in enumerate(SIDES):
        points = landmarks[PART_SLICES[f"{side}_hand"], :2]
        valid = np.isfinite(points).all(axis=1)
        if valid.any():
            hands[i] = np.median(points[valid], axis=0) * (width, height)
        if result.pose_landmarks:
            wrist = result.pose_landmarks.landmark[15 + i]
            if wrist.visibility >= 0.65 and 0 <= wrist.x <= 1 and 0 <= wrist.y <= 1:
                wrists[i] = (wrist.x * width, wrist.y * height)
    return hands, wrists


@dataclass
class TrackedFrame:
    index: int
    bgr: np.ndarray
    landmarks: np.ndarray
    boxes: np.ndarray
    yolo_count: int
    reference: np.ndarray
    matched: np.ndarray
    fps: float


def iter_tracked_frames(path: Path, detector: HandBoxDetector, holistic_cfg: dict, *, batch_size: int,
                        max_gap: int, stride: int = 1, detector_stride: int = 1,
                        single_thread_decode: bool = False) -> Iterator[TrackedFrame]:
    """Yield pixels, 543 landmarks and tracked boxes from the same decoded frame."""
    if single_thread_decode:
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    else:
        cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open video {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames, indices = [], []
        frame_index, processed = 0, 0
        tracker = None
        with new_holistic(holistic_cfg) as holistic:
            while True:
                ok = cap.grab()
                if ok:
                    if frame_index % stride == 0:
                        ok, frame = cap.retrieve()
                        if not ok:
                            raise OSError(f"cannot retrieve frame {frame_index} from {path}")
                        frames.append(frame)
                        indices.append(frame_index)
                    frame_index += 1
                    if len(frames) < batch_size:
                        continue
                if frames:
                    if tracker is None:
                        height, width = frames[0].shape[:2]
                        tracker = HandTracker(max_gap // stride, width, height)
                    first_detection = (-processed) % detector_stride
                    keyframes = frames[first_detection::detector_stride]
                    predictions = detector.detect(keyframes) if keyframes else []
                    if len(predictions) != len(keyframes):
                        raise ValueError("detector returned the wrong number of frame results")
                    found = iter(predictions)
                    for index, bgr in zip(indices, frames, strict=True):
                        boxes = next(found) if processed % detector_stride == 0 else np.empty((0, 5), dtype=np.float32)
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        rgb.flags.writeable = False
                        result = holistic.process(rgb)
                        points = holistic_to_array(result)
                        hands, wrists = label_references(result, points, width, height)
                        tracked, anchored = tracker.update(processed, boxes, hands, wrists)
                        processed += 1
                        yield TrackedFrame(index, bgr, points, tracked, len(boxes),
                                           np.isfinite(hands).all(axis=1), anchored, fps)
                    frames.clear()
                    indices.clear()
                if not ok:
                    break
    finally:
        cap.release()


def detect_video(path: Path, detector: HandBoxDetector, holistic_cfg: dict, *, batch_size: int,
                 max_gap: int, stride: int = 1) -> dict:
    """Analyze every stride-th decoded frame, storing its original frame index."""
    indices, landmarks, tracks, counts, references, matches = [], [], [], [], [], []
    for frame in iter_tracked_frames(path, detector, holistic_cfg, batch_size=batch_size,
                                     max_gap=max_gap, stride=stride):
        if not tracks:
            height, width = frame.bgr.shape[:2]
            fps = frame.fps
        indices.append(frame.index)
        landmarks.append(frame.landmarks)
        tracks.append(frame.boxes)
        counts.append(frame.yolo_count)
        references.append(frame.reference)
        matches.append(frame.matched)
    if not tracks:
        raise OSError(f"no frames decoded from {path}")
    tracked = np.stack(tracks)
    return {
        "frame_indices": np.asarray(indices, dtype=np.int32),
        "boxes_xyxy": tracked[:, :, :4], "confidence": tracked[:, :, 4],
        "detected": np.isfinite(tracked[:, :, 4]), "yolo_count": np.array(counts, dtype=np.uint8),
        "mp_reference": np.stack(references), "mp_matched": np.stack(matches),
        "motion_dominant": dominant_hand(np.stack(landmarks)),
        "width": width, "height": height, "fps": fps,
    }
