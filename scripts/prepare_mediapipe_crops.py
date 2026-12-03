"""Build an ASL Citizen feature manifest whose hand crops use only MediaPipe boxes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from extract_features import write_manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.baseline_data import read_split_table, source_details  # noqa: E402
from asl.config import from_repo, load_config, repo_relative  # noqa: E402
from asl.crop_features import HandCropEncoder, crop_box, landmark_hand_box  # noqa: E402
from asl.feature_store import EMBEDDING_KEYS, SPATIAL_VARIANTS, cached_stats, save_clip, source_stamp  # noqa: E402
from asl.hand_detection import SIDES  # noqa: E402


def rebuild_crops(video, arrays, encoder, padding, batch_size):
    sources = arrays["crop_source"]
    width, height = map(int, arrays["image_size"])
    pending, addresses = [], []

    def encode_pending():
        for (key, index, side), vector in zip(addresses, encoder.encode(pending), strict=True):
            arrays[key][index, side] = vector
        pending.clear()
        addresses.clear()

    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open {video}")
        current = -1
        for index in np.flatnonzero((sources == 1).any(axis=1)):
            points = arrays["landmarks"][index]
            sides = np.flatnonzero(sources[index] == 1)
            boxes = {side: landmark_hand_box(points, width, height, SIDES[side]) for side in sides}
            if any(box is not None for box in boxes.values()):
                target = int(arrays["frame_indices"][index])
                while current < target:
                    if not cap.grab():
                        raise OSError(f"cannot read frame {target} from {video}")
                    current += 1
                ok, frame = cap.retrieve()
                if not ok or frame.shape[:2] != (height, width):
                    raise OSError(f"frame {target} does not match the saved dimensions in {video}")
            for side, box in boxes.items():
                sources[index, side] = 0 if box is None else 2
                for key, (angle, mirror) in zip(EMBEDDING_KEYS, SPATIAL_VARIANTS, strict=True):
                    slot = 1 - side if mirror else side
                    if box is None:
                        arrays[key][index, slot] = 0
                    else:
                        pending.append(crop_box(frame, box, encoder.image_size, padding, angle, mirror))
                        addresses.append((key, index, slot))
            if len(pending) >= batch_size:
                encode_pending()
    finally:
        cap.release()
    if pending:
        encode_pending()


def main():
    cfg = load_config()
    features = cfg["features"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=cfg["paths"]["processed"] / "features" / "aslc_50.csv")
    parser.add_argument("--out", type=Path, default=cfg["paths"]["models"] / "session6" / "mediapipe_crops")
    args = parser.parse_args()
    rows = read_split_table(args.manifest)
    if not rows or any(row["dataset"] != "asl_citizen" or row["status"] not in {"saved", "cached"} for row in rows):
        raise ValueError("provide a completed ASL Citizen feature manifest")

    cv2.setNumThreads(1)
    encoder_path = from_repo(features["encoder"])
    encoder = HandCropEncoder(encoder_path, cfg["torch_main"]["cpu_threads"])
    padding = features["crop_padding"]
    signature = {"encoder": source_details(encoder_path), "padding": padding, "version": 1}
    cache_key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    totals = {"clips": len(rows), "clips_with_yolo": 0, "original_yolo_hands": 0, "original_mediapipe_hands": 0,
              "reencoded_mediapipe_hands": 0, "removed_hands": 0}
    fields = ("landmarks", "frame_indices", "image_size", "fps", "crop_source", *EMBEDDING_KEYS)
    for i, row in enumerate(rows, start=1):
        original = from_repo(row["features_path"])
        with np.load(original, allow_pickle=False) as saved:
            sources = saved["crop_source"]
            yolo = int((sources == 1).sum())
            mediapipe = int((sources == 2).sum())
            if yolo + mediapipe != int(row["hand_crops"]) or np.any(sources > 2):
                raise ValueError(f"invalid crop counts in {original}")
            totals["original_mediapipe_hands"] += mediapipe
            if yolo:
                video = from_repo(row["path"])
                stamp = np.concatenate((source_stamp(original), source_stamp(video)))
                new_path = args.out / "clips" / cache_key / original.parent.name / original.name
                stats = cached_stats(new_path, stamp, has_video=True)
                if stats is None:
                    arrays = {key: saved[key] for key in fields}
                    rebuild_crops(video, arrays, encoder, padding, features["encoder_batch"])
                    stats = save_clip(new_path, arrays, stamp)
                with np.load(new_path, allow_pickle=False) as rebuilt:
                    new_sources = rebuilt["crop_source"]
                unchanged = sources != 1
                if (np.any((new_sources != 0) & (new_sources != 2)) or
                        np.any(new_sources[unchanged] != sources[unchanged]) or
                        stats != (int(row["frames"]), np.count_nonzero(new_sources))):
                    raise ValueError(f"invalid MediaPipe-only archive {new_path}")
                replaced = stats[1] - mediapipe
                totals["clips_with_yolo"] += 1
                totals["original_yolo_hands"] += yolo
                totals["reencoded_mediapipe_hands"] += replaced
                totals["removed_hands"] += yolo - replaced
                row.update(features_path=repo_relative(new_path), hand_crops=stats[1], status="saved")
        if i % 250 == 0 or i == len(rows):
            print(f"Checked {i}/{len(rows)} clips, re-encoded {totals['reencoded_mediapipe_hands']} hand slots", flush=True)

    manifest = args.out / args.manifest.name
    write_manifest(manifest, rows)
    audit = {"original_manifest": source_details(args.manifest), "mediapipe_manifest": source_details(manifest),
             **signature, **totals}
    (args.out / "crop_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(audit, flush=True)


if __name__ == "__main__":
    main()
