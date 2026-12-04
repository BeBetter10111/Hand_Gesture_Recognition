"""MediaPipe and ONNX inference for a CPU stream of isolated ASL signs."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from asl.baseline_data import LANDMARK_IDS, source_details
from asl.config import from_repo
from asl.crop_features import HandCropEncoder, crop_box, hand_crop_box
from asl.extract import new_holistic
from asl.feature_store import EMBEDDING_SIZE
from asl.graph_inputs import prepare_graph_inputs
from asl.hand_detection import SIDES, HandTracker, label_references
from asl.landmarks import PART_SLICES, holistic_to_array
from asl.onnx_cpu import OnnxYoloHands, cpu_session

CAPTURE_FPS = 12
CAPTURE_SIZE = 640
_HANDS = tuple(PART_SLICES[f"{side}_hand"] for side in SIDES)
_SHOULDERS = PART_SLICES["pose"].start + np.array([11, 12])


@dataclass
class HandFrame:
    landmarks: np.ndarray
    embeddings: np.ndarray
    crops: np.ndarray


def hand_landmarks_payload(side, points):
    """Keep MediaPipe's point indices and encode missing coordinates as JSON nulls."""
    visible = np.isfinite(points).all(axis=1)
    if not visible.any():
        return None
    return {"side": side, "points": [point.tolist() if valid else None
                                     for point, valid in zip(points, visible, strict=True)]}


def inspect_hand_image(bgr):
    """Find hands in a still image with no pose or motion requirement."""
    from mediapipe.python.solutions.hands import HAND_CONNECTIONS, Hands

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with Hands(static_image_mode=True, max_num_hands=2) as hands:
        result = hands.process(rgb)
    landmarks = []
    for hand, handedness in zip(result.multi_hand_landmarks or (), result.multi_handedness or (), strict=True):
        # MediaPipe Hands assumes a mirrored input. The browser sends the original image.
        side = "left" if handedness.classification[0].label == "Right" else "right"
        points = np.asarray([(point.x, point.y, point.z) for point in hand.landmark], dtype=np.float32)
        payload = hand_landmarks_payload(side, points)
        if payload is not None:
            landmarks.append(payload)
    return {"hand_landmarks": landmarks, "hand_connections": sorted(HAND_CONNECTIONS)}


def hand_speed(previous, current, dt, aspect):
    """Estimate hand motion relative to the shoulders, in shoulder widths per second."""
    coordinates = np.array([1, aspect], dtype=np.float32)
    shoulders = np.stack((previous[_SHOULDERS, :2], current[_SHOULDERS, :2])) * coordinates
    body_delta, scale = np.zeros(2), 0.25
    if np.isfinite(shoulders).all():
        body_delta = (shoulders[1] - shoulders[0]).mean(axis=0)
        scale = np.clip(np.linalg.norm(shoulders[:, 1] - shoulders[:, 0], axis=1).mean(), 0.05, 1.0)
    speeds = [0.0]
    for hand in _HANDS:
        delta = (current[hand, :2] - previous[hand, :2]) * coordinates - body_delta
        valid = np.isfinite(delta).all(axis=1)
        if valid.sum() >= 5:
            speeds.append(float(np.quantile(np.linalg.norm(delta[valid], axis=1), 0.75)) / (dt * scale))
    return max(speeds)


class SignSegmenter:
    """Debounce hand motion, with short context before and after each sign."""

    def __init__(self):
        self.previous = None
        self.history = deque(maxlen=30)
        self.active = None
        self.onset = None
        self.last_motion = None
        self.wait_for_quiet = False

    @property
    def signing(self):
        return self.active is not None

    def push(self, time, frame, aspect):
        speed = 0.0
        if self.previous is not None:
            last_time, last_frame = self.previous
            dt = time - last_time
            if dt <= 0:
                raise ValueError("frame timestamps must increase")
            if dt > 0.9:
                self.__init__()
            else:
                # Cap sensitivity when two camera frames arrive unusually close together.
                speed = hand_speed(last_frame.landmarks, frame.landmarks, max(dt, 0.04), aspect)
        self.previous = (time, frame)
        if self.wait_for_quiet:
            if speed < 0.30:
                self.wait_for_quiet = False
            return None

        if self.signing:
            self.active.append((time, frame))
            if speed >= 0.30:
                self.last_motion = time
            quiet = time - self.last_motion >= 0.38
            if not quiet and time - self.onset < 4.0 and len(self.active) < 65:
                return None
            clip = [item for stamp, item in self.active if stamp <= self.last_motion + 0.13]
            duration = self.last_motion - self.onset
            self.active, self.onset, self.last_motion = None, None, None
            self.wait_for_quiet = not quiet
            return clip if duration >= 0.18 and len(clip) >= 4 else None

        self.history.append((time, frame))
        while self.history[0][0] < time - 0.34:
            self.history.popleft()
        if speed < 0.55:
            self.onset = None
        elif self.onset is None:
            self.onset = time
        elif time - self.onset >= 0.07:
            self.active = list(self.history)
            self.history.clear()
            self.last_motion = time
        return None


class LiveModels:
    def __init__(self, cfg, model_dir: Path, threads: int):
        self.cfg = cfg
        report = json.loads((model_dir / "graph_transformer.json").read_text(encoding="utf-8"))
        model = model_dir / "graph_transformer.onnx"
        if report["landmark_ids"] != LANDMARK_IDS.tolist() or source_details(model)["sha256"] != report["sha256"]:
            raise ValueError("the ONNX classifier and its export metadata do not match")
        self.classes = report["classes"]
        self.frames = report["max_frames"]
        self.reference = report["reference_frames"]
        self.classifier = cpu_session(model, threads)
        self.input_names = {item.name for item in self.classifier.get_inputs()}
        if self.input_names not in ({"landmarks", "frame_mask", "hand_features", "hand_mask"},
                                   {"landmarks", "frame_mask"}):
            raise ValueError("unexpected ONNX classifier inputs")
        options = cfg["hand_detection"]
        self.detector = OnnxYoloHands(from_repo(cfg["features"]["detector"]), image_size=options["image_size"],
                                     confidence=options["confidence"], iou=options["iou"], cpu_threads=threads)
        self.encoder = HandCropEncoder(from_repo(cfg["features"]["encoder"]), threads)

    def classify(self, frames, size):
        crops = "hand_features" in self.input_names
        sample = prepare_graph_inputs(np.stack([frame.landmarks[LANDMARK_IDS] for frame in frames]), size,
                                      reference_frames=self.reference, max_frames=self.frames,
                                      hand_features=np.stack([frame.embeddings for frame in frames]) if crops else None,
                                      hand_mask=np.stack([frame.crops for frame in frames]) if crops else None)
        logits, = self.classifier.run(["logits"], {name: value[None] for name, value in sample.items()})
        logits = logits[0]
        scores = np.exp(logits - logits.max())
        scores /= scores.sum()
        return [{"sign": self.classes[i], "score": float(scores[i])} for i in np.argsort(-scores, kind="stable")[:3]]


class LiveSession:
    def __init__(self, models):
        self.models = models
        self.holistic = new_holistic(models.cfg["holistic"])
        self.segmenter = SignSegmenter()
        self.tracker = None
        self.size = None
        self.index = 0

    def close(self):
        self.holistic.close()

    def push(self, bgr, timestamp, *, include_hand_landmarks=False):
        if not np.isfinite(timestamp) or timestamp < 0:
            raise ValueError("frame timestamp must be finite and nonnegative")
        if self.segmenter.previous is not None and timestamp <= self.segmenter.previous[0]:
            raise ValueError("frame timestamps must increase")
        clock = perf_counter()
        height, width = bgr.shape[:2]
        if self.tracker is None:
            self.size = np.array([width, height], dtype=np.int32)
            self.tracker = HandTracker(self.models.cfg["hand_detection"]["max_gap"], width, height)
        if (width, height) != tuple(self.size):
            raise ValueError("camera dimensions changed during capture. Restart the camera.")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.holistic.process(rgb)
        points = holistic_to_array(result)
        timings = {"mediapipe": (perf_counter() - clock) * 1000}
        step = perf_counter()
        boxes = self.models.detector.detect([bgr])[0] if self.index % 3 == 0 else np.empty((0, 5), np.float32)
        if self.index % 3 == 0:
            timings["yolo"] = (perf_counter() - step) * 1000
        step = perf_counter()
        hands, wrists = label_references(result, points, width, height)
        tracked, _ = self.tracker.update(self.index, boxes, hands, wrists)
        self.index += 1
        vectors = np.zeros((2, EMBEDDING_SIZE), np.float16)
        visible = np.zeros(2, dtype=bool)
        images = []
        for side, name in enumerate(SIDES):
            box, _ = hand_crop_box(tracked[side], points, width, height, name)
            if box is not None:
                visible[side] = True
                images.append(crop_box(bgr, box, self.models.encoder.image_size,
                                       self.models.cfg["features"]["crop_padding"], 0, False))
        timings["tracking_and_crops"] = (perf_counter() - step) * 1000
        if images:
            step = perf_counter()
            vectors[visible] = self.models.encoder.encode(images)
            timings["mobilenet"] = (perf_counter() - step) * 1000

        step = perf_counter()
        frames = self.segmenter.push(timestamp, HandFrame(points, vectors, visible), height / width)
        timings["segmentation"] = (perf_counter() - step) * 1000
        event = {"state": "signing" if self.segmenter.signing else "ready", "hands": int(visible.sum())}
        if include_hand_landmarks:
            event["hand_landmarks"] = [hand for side, part in zip(SIDES, _HANDS, strict=True)
                                       if (hand := hand_landmarks_payload(side, points[part])) is not None]
        if frames is not None:
            step = perf_counter()
            event["predictions"] = self.models.classify(frames, self.size)
            timings["onnx_sign_prediction"] = (perf_counter() - step) * 1000
        timings["frame_pipeline"] = (perf_counter() - clock) * 1000
        return event, timings
