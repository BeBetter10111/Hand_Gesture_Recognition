"""Select and normalize MediaPipe landmarks for the Keras sequence baseline."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable

import numpy as np

from asl.config import from_repo, repo_relative
from asl.datasets import islr
from asl.feature_loading import MIRROR_LANDMARKS, transform_landmarks
from asl.feature_store import SCHEMA_VERSION, SPATIAL_VARIANTS
from asl.landmarks import N_LANDMARKS, PART_SLICES, load_islr_parquet

FACE_POINTS = (0, 13, 14, 17, 33, 263, 61, 291, 78, 308, 105, 334, 107, 336, 133, 362, 145, 374, 159, 386, 70, 300)
POSE_POINTS = (0, 7, 8, *range(11, 25))
LANDMARK_IDS = np.array([
    *FACE_POINTS,
    *(PART_SLICES["pose"].start + i for i in POSE_POINTS),
    *range(PART_SLICES["left_hand"].start, PART_SLICES["left_hand"].stop),
    *range(PART_SLICES["right_hand"].start, PART_SLICES["right_hand"].stop),
])
N_CHANNELS = 4 * len(LANDMARK_IDS)
_SELECTED_INDEX = {point: index for index, point in enumerate(LANDMARK_IDS)}
_MIRROR_SELECTED = np.array([_SELECTED_INDEX[MIRROR_LANDMARKS[point]] for point in LANDMARK_IDS])
_SHOULDERS = [_SELECTED_INDEX[PART_SLICES["pose"].start + i] for i in (11, 12)]


@dataclass(frozen=True)
class Clip:
    path: Path
    label: int
    signer: str


def source_details(path: Path) -> dict:
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"table": repo_relative(path), "sha256": checksum}


def read_split_table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save_test_predictions(path, batches, clips, metadata):
    """Publish logits from the best checkpoint in the manifest's test order."""
    truth = np.array([clip.label for clip in clips], dtype=np.int32)
    logits = np.concatenate(batches)
    if logits.shape != (len(truth), len(metadata["classes"])) or not np.isfinite(logits).all():
        raise ValueError("test predictions have unexpected dimensions or nonfinite scores")
    handle = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            np.savez_compressed(handle, logits=logits, truth=truth, checkpoint_sha256=metadata["checkpoint_sha256"],
                                manifest_sha256=metadata["data_source"]["sha256"])
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_cohort(rows: Iterable[dict], names: list[str], *, dataset: str,
                splits: tuple[str, ...]) -> dict[str, list[Clip]]:
    """Validate the vocabulary, available features and signer split before training."""
    cohort: dict[str, list[Clip]] = {split: [] for split in splits}
    sign_to_label = {name: i for i, name in enumerate(names)}
    signer_splits = {}
    sources = set()
    for row in rows:
        if row.get("dataset") != dataset or row.get("split") not in cohort or not row.get("signer"):
            raise ValueError(f"unexpected dataset, split or missing signer in {row}")
        signer, split = str(row["signer"]), row["split"]
        if signer_splits.setdefault(signer, split) != split:
            raise ValueError(f"{dataset} signer {signer} appears in multiple splits")
        if row.get("sign") not in sign_to_label or int(row["label"]) != sign_to_label[row["sign"]]:
            raise ValueError(f"label mapping does not match the vocabulary for {row.get('sign')}")

        has_features = "features_path" in row
        path_field = row.get("features_path" if has_features else "path")
        if not path_field or (has_features and row.get("status") not in {"saved", "cached"}):
            raise ValueError(f"unfinished feature extraction for {row.get('path')}")
        path = from_repo(path_field).resolve()
        expected_suffix = ".npz" if has_features or dataset == "asl_citizen" else ".parquet"
        if path.suffix.lower() != expected_suffix or not path.is_file():
            raise ValueError(f"missing {expected_suffix} input {path}")
        if path in sources:
            raise ValueError(f"duplicate feature path {path}")
        sources.add(path)
        cohort[split].append(Clip(path, int(row["label"]), signer))

    if any(not clips for clips in cohort.values()):
        raise ValueError(f"{dataset} needs nonempty {', '.join(splits)} splits")
    if set(range(len(names))) != {clip.label for clip in cohort["train"]}:
        raise ValueError(f"{dataset} train split must contain all {len(names)} vocabulary signs")
    return cohort


def load_islr_cohort(cfg: dict, names: list[str], *, root: Path | None = None,
                     table: Path | None = None) -> tuple[dict, dict]:
    processed = cfg["paths"]["processed"]
    if table is None and root is None:
        candidates = (processed / "features" / "islr_all.csv", processed / cfg["datasets"]["splits"] / "islr_all.csv")
        table = next((candidate for candidate in candidates if candidate.is_file()), None)
    if table is not None:
        rows = read_split_table(table)
        details = source_details(table)
    else:
        root = root or cfg["paths"]["raw"] / cfg["datasets"]["islr"]
        if not (root / "train.csv").is_file() or not (root / "train_landmark_files").is_dir():
            raise ValueError("Google ISLR is missing. Supply --islr-root with the extracted Kaggle dataset "
                             "or --islr-table with its full 250-sign split table.")
        frame = islr.load_train_csv(root)
        labels = {name: i for i, name in enumerate(names)}
        frame = frame.assign(dataset="islr", split=islr.signer_split(frame, seed=cfg["seed"]),
                             label=frame["sign"].map(labels))
        rows = frame[["dataset", "signer", "sign", "label", "split", "path"]].to_dict("records")
        details = source_details(root / "train.csv") | {"split_seed": cfg["seed"], "val_signers": 3}
    return load_cohort(rows, names, dataset="islr", splits=("train", "val")), details


def read_landmarks(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read only the requested inputs from a Session 3 archive or raw ISLR parquet."""
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            if int(arrays["schema_version"]) != SCHEMA_VERSION:
                raise ValueError(f"unsupported feature schema in {path}")
            points = arrays["landmarks"]
            size = arrays["image_size"]
    else:
        points = load_islr_parquet(path)
        size = np.zeros(2, dtype=np.int32)
    if not len(points) or points.shape[1:] != (N_LANDMARKS, 3):
        raise ValueError(f"expected nonempty ISLR-layout landmarks in {path}")
    return points[:, LANDMARK_IDS], size


def sequence_indices(n_frames: int, reference_frames: int, max_frames: int, speed: float) -> np.ndarray:
    count = min(max_frames, max(1, round(reference_frames / speed)))
    return np.rint(np.linspace(0, n_frames - 1, count)).astype(np.intp)


def prepare_sequence(points: np.ndarray, size: np.ndarray, *, reference_frames: int, max_frames: int,
                     speed: float = 1.0, variant: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Sample the full sign, normalize observed points and right-pad with a frame mask."""
    take = sequence_indices(len(points), reference_frames, max_frames, speed)
    count = len(take)
    points = transform_landmarks(points[take], size, variant, _MIRROR_SELECTED)
    observed = np.isfinite(points).all(axis=-1)
    if (size > 0).all():
        points[..., 1] *= float(size[1]) / size[0]

    shoulders = observed[:, _SHOULDERS].all(axis=1)
    if shoulders.any():
        left, right = points[shoulders][:, _SHOULDERS, :2].transpose(1, 0, 2)
        center = np.median((left + right) / 2, axis=0)
        scale = float(np.clip(np.median(np.linalg.norm(left - right, axis=1)), 0.05, 1.0))
    else:
        center = np.median(points[..., :2][observed], axis=0) if observed.any() else (0.5, 0.5)
        scale = 0.25

    points[..., :2] -= center
    points /= scale
    points = np.where(observed[..., None], np.clip(points, -6, 6), 0)
    values = np.concatenate((points, observed[..., None]), axis=-1)
    sequence = np.zeros((max_frames, N_CHANNELS), dtype=np.float32)
    sequence[:count] = values.reshape(count, N_CHANNELS)
    mask = np.zeros(max_frames, dtype=bool)
    mask[:count] = observed.any(axis=1)
    return sequence, mask


def batches(clips: list[Clip], *, batch_size: int, reference_frames: int, max_frames: int,
            rng: np.random.Generator | None = None, cache: dict | None = None):
    order = rng.permutation(len(clips)) if rng is not None else np.arange(len(clips))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        sequences = np.empty((len(indices), max_frames, N_CHANNELS), dtype=np.float32)
        masks = np.empty((len(indices), max_frames), dtype=bool)
        labels = np.empty(len(indices), dtype=np.int32)
        for i, index in enumerate(indices):
            clip = clips[index]
            if cache is None:
                points, size = read_landmarks(clip.path)
            else:
                if clip.path not in cache:
                    cache[clip.path] = read_landmarks(clip.path)
                points, size = cache[clip.path]
            speed = float(rng.uniform(0.8, 1.25)) if rng is not None else 1.0
            variant = int(rng.integers(len(SPATIAL_VARIANTS))) if rng is not None else 0
            sequences[i], masks[i] = prepare_sequence(points, size, reference_frames=reference_frames,
                                                       max_frames=max_frames, speed=speed, variant=variant)
            labels[i] = clip.label
        yield {"sequence": sequences, "frame_mask": masks}, labels
