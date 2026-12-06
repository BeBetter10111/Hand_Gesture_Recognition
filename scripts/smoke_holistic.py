"""Session 0 smoke test: MediaPipe Holistic on a video -> Google ISLR 543-landmark parquet.

Examples (run from the repo root, inside either environment):

    python scripts/smoke_holistic.py --video path/to/clip.mp4
    python scripts/smoke_holistic.py --webcam 0 --max-frames 90 --overlay

Outputs in --out (default data/interim/smoke/):
    <name>.parquet   ISLR layout: frame,row_id,type,landmark_index,x,y,z (543 rows/frame)
    <name>.npy       the same landmarks as a float32 array [T, 543, 3] (NaN = not detected)
    <name>_overlay.mp4  (with --overlay) the video with landmarks drawn, to check by eye

The script re-reads the parquet, checks the layout and the round trip, and exits with
code 1 if anything is wrong. Frames are NOT mirrored, so "left_hand" / "right_hand" keep
MediaPipe's meaning, exactly as in the ISLR data.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.config import load_config  # noqa: E402
from asl.landmarks import (  # noqa: E402
    N_LANDMARKS,
    detection_rates,
    holistic_to_array,
    load_islr_parquet,
    save_islr_parquet,
    validate_islr_dataframe,
)


def open_capture(args: argparse.Namespace) -> tuple[cv2.VideoCapture, str]:
    if args.video:
        path = Path(args.video)
        if not path.is_file():
            sys.exit(f"Video not found: {path}")
        return cv2.VideoCapture(str(path)), path.stem
    # CAP_DSHOW opens Windows webcams much faster than the default backend.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    return cv2.VideoCapture(args.webcam, backend), f"webcam{args.webcam}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="path to a video file")
    src.add_argument("--webcam", type=int, help="webcam index, e.g. 0")
    ap.add_argument("--out", default=None, help="output folder (default data/interim/smoke)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = whole video; webcam default 90)")
    ap.add_argument("--overlay", action="store_true", help="also write a video with landmarks drawn")
    ap.add_argument("--config", default=None, help="config YAML (default configs/default.yaml)")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    out_dir = Path(args.out) if args.out else cfg["paths"]["interim"] / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    max_frames = args.max_frames or (90 if args.webcam is not None else 0)

    cap, name = open_capture(args)
    if not cap.isOpened():
        print("ERROR: could not open the video source.", file=sys.stderr)
        return 1
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

    writer = None
    mp_holistic = mp.solutions.holistic
    draw = mp.solutions.drawing_utils
    frames: list[np.ndarray] = []
    t0 = time.perf_counter()

    with mp_holistic.Holistic(**cfg["holistic"]) as holistic:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            frames.append(holistic_to_array(results))

            if args.overlay:
                if writer is None:
                    h, w = frame_bgr.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out_dir / f"{name}_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h)
                    )
                draw.draw_landmarks(frame_bgr, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                draw.draw_landmarks(frame_bgr, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                draw.draw_landmarks(frame_bgr, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                writer.write(frame_bgr)

            if max_frames and len(frames) >= max_frames:
                break

    elapsed = time.perf_counter() - t0
    cap.release()
    if writer is not None:
        writer.release()

    if not frames:
        print("ERROR: no frames were read from the source.", file=sys.stderr)
        return 1

    arr = np.stack(frames)  # [T, 543, 3]
    parquet_path = save_islr_parquet(arr, out_dir / f"{name}.parquet")
    np.save(out_dir / f"{name}.npy", arr)

    # --- checks -------------------------------------------------------------
    df = pd.read_parquet(parquet_path)
    validate_islr_dataframe(df)
    back = load_islr_parquet(parquet_path)
    assert back.shape == (len(frames), N_LANDMARKS, 3), back.shape
    assert np.allclose(back, arr, equal_nan=True), "parquet round trip changed values"

    rates = detection_rates(arr)
    print(f"source        : {args.video or f'webcam {args.webcam}'}")
    print(f"frames        : {len(frames)}  ({len(frames) / elapsed:.1f} FPS on this CPU)")
    print(f"array shape   : {arr.shape}  -> {parquet_path}")
    print("detected in   : " + ", ".join(f"{k} {v:.0%}" for k, v in rates.items()))
    if rates["left_hand"] == 0 and rates["right_hand"] == 0:
        print("WARNING: no hands detected at all. Use a clip where the upper body and hands are visible.")
    print("OK: ISLR layout verified (columns, part order, 543 rows/frame, round trip).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
