"""Measure each live recognition stage on CPU using held-out video replay."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.baseline_data import prepare_sequence, read_landmarks, read_split_table, source_details  # noqa: E402
from asl.config import from_repo, load_config  # noqa: E402
from asl.live_recognition import CAPTURE_FPS, CAPTURE_SIZE, LiveModels, LiveSession  # noqa: E402

VIDEO_SIGNS = ("blue", "fast", "happy", "no", "nose", "yes")


def replay(path, models, profile):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    events = []
    try:
        if not cap.isOpened():
            raise OSError(f"could not open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30
        stride = max(1, round(fps / CAPTURE_FPS))
        clip_time = 0.65
        size = None
        index = 0
        with closing(LiveSession(models)) as live:
            while True:
                start = perf_counter()
                ok = cap.grab()
                if not ok:
                    break
                if index % stride != 0:
                    index += 1
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise OSError(f"could not decode frame {index} from {path}")
                height, width = frame.shape[:2]
                scale = min(1, CAPTURE_SIZE / max(width, height))
                if size is None:
                    size = (round(width * scale), round(height * scale))
                if scale < 1:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                # Use the same JPEG encode/decode path as the browser. A short, empty
                # lead-in and tail give the segmenter time to observe a pause.
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
                profile["video_decode_resize_and_jpeg"].append((perf_counter() - start) * 1000)
                if index == 0:
                    blank = np.zeros_like(frame)
                    for timestamp in np.arange(0.0, clip_time, 1 / CAPTURE_FPS):
                        live.push(blank, timestamp)
                event, timings = live.push(frame, clip_time + index / fps)
                for name, elapsed in timings.items():
                    profile[name].append(elapsed)
                if "predictions" in event:
                    events.append(event["predictions"])
                index += 1
            if size is None:
                raise OSError(f"no frames decoded from {path}")
            end = clip_time + index / fps
            for timestamp in np.arange(end + 0.02, end + 0.85, 1 / CAPTURE_FPS):
                event, timings = live.push(blank, timestamp)
                if "predictions" in event:
                    profile["onnx_sign_prediction"].append(timings["onnx_sign_prediction"])
                    events.append(event["predictions"])
    finally:
        cap.release()
    return events


def benchmark_tflite(model_dir, rows, threads):
    import tensorflow as tf

    metadata = json.loads((model_dir / "keras_baseline.json").read_text(encoding="utf-8"))
    path = model_dir / "keras_baseline.tflite"
    if source_details(path)["sha256"] != metadata["sha256"]:
        raise ValueError("the TFLite model does not match its metadata")
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=threads)
    run = interpreter.get_signature_runner("serving_default")
    durations = []
    for row in rows:
        points, size = read_landmarks(from_repo(row["features_path"]))
        sequence, mask = prepare_sequence(points, size, max_frames=metadata["max_frames"],
                                          reference_frames=metadata["reference_frames"])
        run(sequence=sequence[None], frame_mask=mask[None])
        for _ in range(5):
            start = perf_counter()
            run(sequence=sequence[None], frame_mask=mask[None])
            durations.append((perf_counter() - start) * 1000)
    return durations


def cpu_name():
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=cfg["paths"]["models"] / "session7")
    parser.add_argument("--threads", type=int, default=cfg["torch_main"]["cpu_threads"])
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    manifest = cfg["paths"]["processed"] / "features" / "aslc_50.csv"
    candidates = [row for row in read_split_table(manifest) if row["split"] == "test"]
    rows = []
    for sign in VIDEO_SIGNS:
        clips = sorted((row for row in candidates if row["sign"] == sign), key=lambda row: int(row["frames"]))
        rows.append(clips[len(clips) // 2])

    cv2.setNumThreads(1)
    profile = defaultdict(list)
    models = LiveModels(cfg, args.model_dir, args.threads)
    replays = []
    for row in rows:
        events = replay(from_repo(row["path"]), models, profile)
        replays.append({"true_sign": row["sign"], "events": events})
        print(f"{row['sign']}: {len(events)} completed segments "
              f"{[[p['sign'] for p in event] for event in events]}", flush=True)
    if not any(item["events"] for item in replays):
        raise ValueError("video replay did not produce a completed sign segment")
    profile["tflite_sign_prediction"] = benchmark_tflite(args.model_dir, rows, args.threads)
    stages = {name: {"samples": len(samples), "median_ms": float(np.median(samples)),
                     "p95_ms": float(np.quantile(samples, .95))} for name, samples in profile.items()}
    report = {"cpu": cpu_name(), "platform": platform.system(), "threads": args.threads, "stages": stages,
              "replays": replays, "source": "ASL Citizen test clips with empty frames before and after each clip"}
    (args.model_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Session 7 CPU benchmark", "",
             f"{report['cpu']} running {report['platform']} with {args.threads} inference threads. "
             f"The live pipeline replayed {len(replays)} held-out videos at a cadence near {CAPTURE_FPS} FPS. "
             "The source was resized to a maximum of 640 pixels per side. Timings exclude the browser and HTTP transfer. "
             "The ONNX stage includes feature normalization and score ranking. The TFLite stage measures warm inference "
             "on prepared 32-frame tensors.", "", "| Stage | Samples | Median (ms) | P95 (ms) |", "|---|---:|---:|---:|"]
    for name, row in stages.items():
        lines.append(f"| {name.replace('_', ' ')} | {row['samples']} | {row['median_ms']:.2f} | {row['p95_ms']:.2f} |")
    lines.extend(["", "| Replay sign | Completed segments | Top three per segment |", "|---|---:|---|"])
    for row in replays:
        rankings = "; ".join(", ".join(prediction["sign"] for prediction in event) for event in row["events"])
        lines.append(f"| {row['true_sign']} | {len(row['events'])} | {rankings or '—'} |")
    (args.model_dir / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(stages, indent=2), flush=True)


if __name__ == "__main__":
    main()
