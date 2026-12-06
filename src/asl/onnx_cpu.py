"""Batched CPU inference for the project's exported YOLOv8 hand detector."""

from __future__ import annotations

from ast import literal_eval
from pathlib import Path

import cv2
import numpy as np

from asl.hand_detection import hand_class_ids


def cpu_session(path: Path, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class OnnxYoloHands:
    """Use an Ultralytics YOLOv8 detection export with dynamic batch and image size."""

    def __init__(self, path: Path, *, image_size: int, confidence: float, iou: float, cpu_threads: int):
        self.session = cpu_session(path, cpu_threads)
        input_layer = self.session.get_inputs()[0]
        if any(isinstance(dim, int) for dim in (input_layer.shape[0], *input_layer.shape[2:])):
            raise ValueError(f"{path} needs a dynamic YOLO export (dynamic=True)")
        self.input_name = input_layer.name
        metadata = self.session.get_modelmeta().custom_metadata_map
        names = literal_eval(metadata.get("names", "{}"))
        self.classes = hand_class_ids(names)
        if metadata.get("task") != "detect" or not self.classes:
            raise ValueError(f"{path} must be an Ultralytics YOLO detector with a hand class")
        self.class_count = len(names)
        self.stride = int(metadata["stride"])
        self.image_size = ((image_size + self.stride - 1) // self.stride) * self.stride
        self.confidence = confidence
        self.iou = iou

    def detect(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Letterbox and return (x1, y1, x2, y2, score) rows in source pixels."""
        height, width = frames[0].shape[:2]
        scale = self.image_size / max(height, width)
        rw, rh = round(width * scale), round(height * scale)
        pad_x, pad_y = (-rw) % self.stride, (-rh) % self.stride
        left, top = pad_x // 2, pad_y // 2
        images = [cv2.copyMakeBorder(cv2.resize(frame, (rw, rh)), top, pad_y - top,
                                     left, pad_x - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
                  for frame in frames]
        blob = cv2.dnn.blobFromImages(images, scalefactor=1 / 255, swapRB=True)
        output, = self.session.run(None, {self.input_name: blob})
        if output.ndim != 3 or output.shape[1] != 4 + self.class_count:
            raise ValueError("expected a YOLOv8 detection export with nms=False")

        result = []
        for prediction in output.transpose(0, 2, 1):
            probabilities = prediction[:, 4:]
            scores = probabilities.max(axis=1)
            keep = (scores > self.confidence) & np.isin(probabilities.argmax(axis=1), self.classes)
            boxes = prediction[keep, :4].copy()
            scores = scores[keep]
            boxes[:, :2] -= boxes[:, 2:] / 2
            selected = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.confidence, self.iou),
                                  dtype=np.intp).reshape(-1)[:8]
            boxes = boxes[selected]
            boxes[:, 2:] += boxes[:, :2]
            boxes = (boxes - np.array([left, top, left, top], np.float32)) / scale
            boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
            boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
            result.append(np.column_stack((boxes, scores[selected])))
        return result
