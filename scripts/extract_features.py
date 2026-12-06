"""Build resumable per-clip features from ASL Citizen videos or ISLR parquet files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from importlib.metadata import version
from multiprocessing import Pool, freeze_support
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from tqdm import tqdm

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.config import from_repo, load_config, repo_relative  # noqa: E402
from asl.feature_store import EMBEDDING_SIZE, SCHEMA_VERSION, SPATIAL_VARIANTS, cached_stats, save_clip, source_stamp  # noqa: E402

_worker = {}


def init_worker(settings: dict) -> None:
    _worker.clear()
    _worker.update(settings)


def video_models():
    if "models" not in _worker:
        # On Windows, MediaPipe's native DLL must load before pandas and PyTorch.
        import mediapipe  # noqa: F401
        import cv2

        from asl.crop_features import HandCropEncoder
        from asl.onnx_cpu import OnnxYoloHands

        cv2.setNumThreads(1)
        detector = OnnxYoloHands(_worker["detector"], **_worker["detector_settings"])
        encoder = HandCropEncoder(_worker["encoder"], _worker["detector_settings"]["cpu_threads"])
        _worker["models"] = (detector, encoder)
    return _worker["models"]


def islr_arrays(path: Path) -> dict:
    from asl.landmarks import load_islr_parquet

    landmarks = load_islr_parquet(path)
    frames = len(landmarks)
    if not frames:
        raise ValueError(f"no frames in {path}")
    return {
        "landmarks": landmarks, "frame_indices": np.arange(frames, dtype=np.int32),
        "crop_source": np.zeros((frames, 2), dtype=np.uint8),
        "hand_features": np.zeros((frames, 2, EMBEDDING_SIZE), dtype=np.float16),
        "fps": np.float32(np.nan), "image_size": np.array([0, 0], dtype=np.int32),
    }


def process_clip(row: dict) -> dict:
    source = from_repo(row["path"])
    result = {**row, "features_path": "", "status": "missing", "frames": 0, "hand_crops": 0, "error": ""}
    if not source.is_file():
        return result
    has_video = row["dataset"] == "asl_citizen"
    key = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:20]
    dest = _worker["output"] / key[:2] / f"{source.stem}-{key}.npz"
    stamp = source_stamp(source)
    stats = cached_stats(dest, stamp, has_video)
    status = "cached"
    if stats is None:
        if has_video:
            detector, encoder = video_models()
            from asl.crop_features import extract_clip
            from cv2 import error as OpenCVError
        try:
            if has_video:
                arrays = extract_clip(source, detector, encoder, _worker["holistic"], **_worker["extraction"])
            else:
                arrays = islr_arrays(source)
            stats = save_clip(dest, arrays, stamp)
        except Exception as exc:
            # A damaged input clip should not lose the other clips' results.
            known_errors = (OSError, ValueError, RuntimeError, OpenCVError) if has_video else (OSError, ValueError)
            if not isinstance(exc, known_errors):
                raise
            return {**result, "status": "failed", "error": str(exc)}
        status = "saved"
    frames, crops = stats
    return {**result, "status": status, "frames": frames, "hand_crops": crops, "features_path": repo_relative(dest)}


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            writer = csv.DictWriter(tmp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def wait_for_sources(rows, idle_seconds):
    """Feed completed downloads to the worker pool while the other clips arrive."""
    pending = {from_repo(row["path"]): row for row in rows}
    last_ready = time.monotonic()
    while pending:
        parents = {path.parent for path in pending}
        names = {directory: set(os.listdir(directory)) if directory.is_dir() else set() for directory in parents}
        ready = [path for path in pending if path.name in names[path.parent]]
        if ready:
            last_ready = time.monotonic()
            for path in ready:
                yield pending.pop(path)
        elif time.monotonic() - last_ready >= idle_seconds:
            # The usual missing-file handling records the remaining rows in the manifest.
            yield from pending.values()
            return
        else:
            time.sleep(4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help="split CSV from make_splits.py (default aslc_50.csv)")
    parser.add_argument("--out", type=Path, help="output root (default data/processed/features)")
    parser.add_argument("--workers", type=int, help="concurrent clip processes (see configs/default.yaml)")
    parser.add_argument("--clips-per-worker", type=int, help="recycle each worker after this many clips")
    parser.add_argument("--limit", type=int, help="process at most this many rows, for a smoke test")
    parser.add_argument("--stride", type=int, default=1, help="extract every Nth video frame (default: all)")
    parser.add_argument("--detector-stride", type=int, default=1,
                        help="run YOLO on every Nth extracted frame, with MediaPipe crops between")
    parser.add_argument("--wait-for-sources", type=int, default=0,
                        help="idle seconds to wait for videos being downloaded in parallel")
    parser.add_argument("--export-encoder", action="store_true", help="export the frozen MobileNetV3 encoder and exit")
    args = parser.parse_args()
    cfg = load_config()
    feature_cfg = cfg["features"]
    workers = feature_cfg["workers"] if args.workers is None else args.workers
    if workers < 1 or any(value is not None and value < 1 for value in (args.limit, args.clips_per_worker)):
        parser.error("--workers, --limit and --clips-per-worker must be positive")
    if args.stride < 1 or args.detector_stride < 1:
        parser.error("--stride and --detector-stride must be positive")
    if args.wait_for_sources < 0:
        parser.error("--wait-for-sources cannot be negative")
    encoder = from_repo(feature_cfg["encoder"])
    if args.export_encoder:
        from asl.crop_features import export_encoder

        weights = from_repo(feature_cfg["encoder_weights"])
        if not weights.is_file():
            parser.error(f"weights missing: {weights}. See Session 3 in README.md.")
        encoder.parent.mkdir(parents=True, exist_ok=True)
        export_encoder(weights, encoder, feature_cfg["crop_size"])
        print(f"Exported {encoder}")
        return 0

    splits = cfg["paths"]["processed"] / cfg["datasets"]["splits"]
    table = args.table or splits / "aslc_50.csv"
    if not table.is_file():
        parser.error(f"split table missing: {table}. Run scripts/make_splits.py first.")
    with table.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"dataset", "path", "split", "sign", "label", "signer"} <= set(reader.fieldnames or ()):
            parser.error("split CSV needs dataset, path, split, sign, label and signer columns")
        rows = list(reader)[:args.limit]
    if not rows or any(row["dataset"] not in {"asl_citizen", "islr"} or not row["path"] for row in rows):
        parser.error("the split CSV needs ASL Citizen or ISLR rows with a nonempty source path")
    if len({row["path"] for row in rows}) != len(rows):
        parser.error("duplicate paths in split table")

    detector = from_repo(feature_cfg["detector"])
    has_video = any(row["dataset"] == "asl_citizen" for row in rows)
    if has_video and (not detector.is_file() or not encoder.is_file()):
        parser.error("YOLO or MobileNetV3 ONNX model missing. See Session 3 in README.md.")
    yolo = cfg["hand_detection"]
    detector_settings = {key: yolo[key] for key in ("image_size", "confidence", "iou")}
    detector_settings["cpu_threads"] = feature_cfg["threads_per_worker"]
    extraction = dict(detector_batch=yolo["batch_size"], encoder_batch=feature_cfg["encoder_batch"],
                      padding=feature_cfg["crop_padding"], max_gap=yolo["max_gap"])
    if args.stride != 1:
        extraction["stride"] = args.stride
    if args.detector_stride != 1:
        extraction["detector_stride"] = args.detector_stride
    run = {"schema_version": SCHEMA_VERSION, "spatial_variants": SPATIAL_VARIANTS}
    if has_video:
        run.update(detector_sha256=digest(detector), encoder_sha256=digest(encoder), holistic=cfg["holistic"],
                   detector_settings=detector_settings, extraction=extraction,
                   versions={p: version(p) for p in ("mediapipe", "onnxruntime", "opencv-contrib-python")})
    run_key = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()[:16]
    out = (args.out or cfg["paths"]["processed"] / "features").resolve()
    target = out / "clips" / run_key
    target.mkdir(parents=True, exist_ok=True)
    (target / "settings.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    settings = dict(output=target, detector=detector, encoder=encoder, detector_settings=detector_settings,
                    holistic=cfg["holistic"], extraction=extraction)
    os.environ.setdefault("MPLCONFIGDIR", str(cfg["paths"]["models"] / "matplotlib"))
    print(f"Extracting {len(rows)} clips with {workers} CPU worker(s)", flush=True)
    ready = wait_for_sources(rows, args.wait_for_sources) if args.wait_for_sources else rows
    if workers == 1 and args.clips_per_worker is None:
        init_worker(settings)
        results = list(tqdm(map(process_clip, ready), total=len(rows), unit="clip"))
    else:
        with Pool(workers, initializer=init_worker, initargs=(settings,), maxtasksperchild=args.clips_per_worker) as pool:
            mapped = pool.imap_unordered(process_clip, ready) if args.wait_for_sources else pool.imap(process_clip, ready)
            results = list(tqdm(mapped, total=len(rows), unit="clip"))
    if args.wait_for_sources:
        by_path = {row["path"]: row for row in results}
        results = [by_path[row["path"]] for row in rows]
    table_name = table.stem + (f"_first{args.limit}" if args.limit else "")
    manifest = out / f"{table_name}.csv"
    write_manifest(manifest, results)
    for status in ("saved", "cached", "missing", "failed"):
        print(f"{status}: {sum(row['status'] == status for row in results)}")
    print(f"Manifest: {manifest}")
    return int(any(row["status"] in {"missing", "failed"} for row in results))


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
