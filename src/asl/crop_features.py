"""Extract two frozen MobileNetV3-Small hand-crop embeddings per video frame."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from asl.hand_detection import SIDES, iter_tracked_frames
from asl.feature_store import EMBEDDING_KEYS, EMBEDDING_SIZE, SPATIAL_VARIANTS
from asl.landmarks import PART_SLICES
from asl.onnx_cpu import cpu_session

RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def export_encoder(weights: Path, out: Path, image_size: int) -> None:
    """Export the ImageNet backbone and global average pool, with no classifier."""
    import torch
    from torchvision.models import mobilenet_v3_small

    torch.set_num_threads(2)
    model = mobilenet_v3_small()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    backbone = torch.nn.Sequential(model.features, model.avgpool, torch.nn.Flatten(1))
    backbone.eval().requires_grad_(False)
    torch.onnx.export(
        backbone, torch.zeros((1, 3, image_size, image_size)), str(out),
        input_names=["images"], output_names=["embeddings"],
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
        opset_version=17, dynamo=False,
    )


class HandCropEncoder:
    def __init__(self, path: Path, threads: int):
        self.session = cpu_session(path, threads)
        input_layer, = self.session.get_inputs()
        output_layer, = self.session.get_outputs()
        _, channels, height, width = input_layer.shape
        if channels != 3 or width != height or not isinstance(width, int) or output_layer.shape[-1] != EMBEDDING_SIZE:
            raise ValueError(f"{path} must be a 576-feature MobileNetV3-Small export with square RGB input")
        self.input_name = input_layer.name
        self.image_size = width

    def encode(self, crops: list[np.ndarray]) -> np.ndarray:
        images = np.asarray(crops, dtype=np.float32)[..., ::-1] / 255
        normalized = (images - RGB_MEAN) / RGB_STD
        batch = np.ascontiguousarray(normalized.transpose(0, 3, 1, 2))
        embeddings, = self.session.run(None, {self.input_name: batch})
        return embeddings.astype(np.float16)


def crop_box(bgr: np.ndarray, box: np.ndarray, image_size: int, padding: float,
             angle: int, mirror: bool) -> np.ndarray:
    """Extract a square, padded crop with the same rotation convention as OpenCV."""
    center = (box[:2] + box[2:]) / 2
    size = max(float((box[2:] - box[:2]).max()), 4) * (1 + 2 * padding)
    transform = cv2.getRotationMatrix2D(tuple(map(float, center)), angle, image_size / size)
    transform[:, 2] += (image_size - 1) / 2 - center
    if mirror:
        transform[0] *= -1
        transform[0, 2] += image_size - 1
    border = tuple(float(value * 255) for value in RGB_MEAN[::-1])
    return cv2.warpAffine(bgr, transform, (image_size, image_size), borderValue=border)


def landmark_hand_box(points: np.ndarray, width: int, height: int, side: str) -> np.ndarray | None:
    """Build the pixel box used when a hand is visible in Holistic landmarks."""
    xy = points[PART_SLICES[f"{side}_hand"], :2]
    xy = xy[np.isfinite(xy).all(axis=1)] * (width, height)
    if len(xy) < 3:
        return None
    xy = xy.clip(0, (width, height))
    low, high = xy.min(axis=0), xy.max(axis=0)
    if (high <= low).any():
        return None
    return np.concatenate((low, high))


def hand_crop_box(tracked, points, width, height, side):
    box = tracked[:4]
    if np.isfinite(box).all() and (box[2:] > box[:2]).all():
        return box, 1  # tracked YOLO box
    box = landmark_hand_box(points, width, height, side)
    return box, 0 if box is None else 2  # MediaPipe landmark box


def extract_clip(path: Path, detector, encoder: HandCropEncoder, holistic: dict, *,
                 detector_batch: int, encoder_batch: int, max_gap: int, padding: float,
                 stride: int = 1, detector_stride: int = 1) -> dict:
    """Extract and synchronize landmarks, crops and masks at the requested cadence."""
    landmarks, indices, sources = [], [], []
    embeddings = [[] for _ in SPATIAL_VARIANTS]
    pending, addresses = [], []

    def encode_pending() -> None:
        if pending:
            for (variant, frame, side), embedding in zip(addresses, encoder.encode(pending), strict=True):
                embeddings[variant][frame][side] = embedding
            pending.clear()
            addresses.clear()

    with closing(iter_tracked_frames(path, detector, holistic, batch_size=detector_batch,
                                     max_gap=max_gap, stride=stride, detector_stride=detector_stride,
                                     single_thread_decode=True)) as frames:
        for frame in frames:
            height, width = frame.bgr.shape[:2]
            fps = frame.fps
            output_frame = len(landmarks)
            landmarks.append(frame.landmarks)
            indices.append(frame.index)
            source = np.zeros(2, dtype=np.uint8)
            for variant in embeddings:
                variant.append(np.zeros((2, EMBEDDING_SIZE), dtype=np.float16))

            for side, name in enumerate(SIDES):
                box, source[side] = hand_crop_box(frame.boxes[side], frame.landmarks, width, height, name)
                if box is None:
                    continue
                for variant, (angle, mirror) in enumerate(SPATIAL_VARIANTS):
                    pending.append(crop_box(frame.bgr, box, encoder.image_size, padding, angle, mirror))
                    addresses.append((variant, output_frame, 1 - side if mirror else side))
                if len(pending) >= encoder_batch:
                    encode_pending()
            sources.append(source)
    if not landmarks:
        raise OSError(f"no frames decoded from {path}")
    encode_pending()
    return {
        "landmarks": np.stack(landmarks),
        "frame_indices": np.asarray(indices, dtype=np.int32),
        "crop_source": np.stack(sources),
        "fps": np.float32(fps / stride),
        "image_size": np.array([width, height], dtype=np.int32),
        **{key: np.stack(values) for key, values in zip(EMBEDDING_KEYS, embeddings, strict=True)},
    }
