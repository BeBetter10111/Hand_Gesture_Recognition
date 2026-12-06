"""Run Session 2 on ASL Citizen videos and report frame coverage per sign."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING
from zipfile import BadZipFile

import numpy as np
from tqdm import tqdm

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.config import from_repo, load_config  # noqa: E402

if TYPE_CHECKING:
    import pandas as pd

CACHE_VERSION = 2
COUNTS = (
    "frames", "yolo_any_frames", "yolo_two_frames", "tracked_any_frames", "tracked_both_frames",
    "tracked_left_frames", "tracked_right_frames", "dominant_frames", "non_dominant_frames",
    "role_known_frames", "tracked_hands", "role_labeled_hands", "mp_hands", "mp_matched_hands",
    "mp_both_frames", "mp_both_matched_frames",
)


def clip_counts(tracks) -> dict:
    detected = tracks["detected"]
    count = tracks["yolo_count"]
    return {
        "frames": len(count),
        "yolo_any_frames": int((count > 0).sum()),
        "yolo_two_frames": int((count >= 2).sum()),
        "tracked_any_frames": int(detected.any(axis=1).sum()),
        "tracked_both_frames": int(detected.all(axis=1).sum()),
        "tracked_left_frames": int(detected[:, 0].sum()),
        "tracked_right_frames": int(detected[:, 1].sum()),
        "tracked_hands": int(detected.sum()),
        "mp_hands": int(tracks["mp_reference"].sum()),
        "mp_matched_hands": int(tracks["mp_matched"].sum()),
        "mp_both_frames": int(tracks["mp_reference"].all(axis=1).sum()),
        "mp_both_matched_frames": int(tracks["mp_matched"].all(axis=1).sum()),
        "motion_dominant": str(tracks["motion_dominant"]),
    }


def assign_roles(clips: pd.DataFrame, known_sides: dict[str, str]) -> None:
    from asl.hand_detection import SIDES

    evaluated = clips[clips["status"] == "evaluated"]
    votes = evaluated[evaluated["motion_dominant"].isin(SIDES)]
    votes = votes.groupby(["signer", "motion_dominant"]).size().unstack(fill_value=0)
    votes = votes.reindex(columns=SIDES, fill_value=0)
    clear = votes["left"] != votes["right"]
    estimated = votes.loc[clear].idxmax(axis=1).to_dict() if clear.any() else {}
    sides = {**estimated, **known_sides}
    clips["dominant_side"] = "unknown"
    clips.loc[evaluated.index, "dominant_side"] = evaluated["signer"].map(sides).fillna("unknown")
    clips["dominance_source"] = "unknown"
    clips["role_left"] = "unknown"
    clips["role_right"] = "unknown"
    for side, other in (SIDES, SIDES[::-1]):
        rows = clips["dominant_side"] == side
        clips.loc[rows, "dominance_source"] = np.where(
            clips.loc[rows, "signer"].isin(known_sides), "provided", "motion_vote"
        )
        clips.loc[rows, f"role_{side}"] = "dominant"
        clips.loc[rows, f"role_{other}"] = "non_dominant"
        for dest, src in (("dominant_frames", f"tracked_{side}_frames"),
                          ("non_dominant_frames", f"tracked_{other}_frames"),
                          ("role_known_frames", "frames"), ("role_labeled_hands", "tracked_hands")):
            clips.loc[rows, dest] = clips.loc[rows, src]


def per_sign_report(clips: pd.DataFrame) -> pd.DataFrame:
    by_sign = clips.groupby("sign", sort=False)
    report = by_sign[list(COUNTS)].sum()
    report.insert(0, "clips_in_table", by_sign.size())
    for status in ("evaluated", "missing", "failed"):
        report[f"clips_{status}"] = (clips["status"] == status).groupby(clips["sign"]).sum()
    for label, numerator, denominator in (
        ("yolo_any", "yolo_any_frames", "frames"),
        ("yolo_two", "yolo_two_frames", "frames"),
        ("tracked_any", "tracked_any_frames", "frames"),
        ("tracked_both", "tracked_both_frames", "frames"),
        ("dominant", "dominant_frames", "role_known_frames"),
        ("non_dominant", "non_dominant_frames", "role_known_frames"),
        ("role_labeled", "role_labeled_hands", "tracked_hands"),
        ("mp_hand_match", "mp_matched_hands", "mp_hands"),
        ("mp_both_match", "mp_both_matched_frames", "mp_both_frames"),
    ):
        report[f"{label}_rate"] = report[numerator] / report[denominator].replace(0, np.nan)
    return report


def save_npz(path: Path, arrays: dict) -> None:
    tmp = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            np.savez_compressed(tmp, **arrays)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help="ASL Citizen split CSV (defaults to aslc_50.csv)")
    parser.add_argument("--weights", type=Path, help="trusted YOLO hand checkpoint (defaults to config)")
    parser.add_argument("--split", choices=("train", "val", "test"), nargs="+")
    parser.add_argument("--per-sign", type=int, default=0, help="sample up to N available clips per sign")
    parser.add_argument("--stride", type=int, default=1, help="analyze every Nth video frame (default: all)")
    parser.add_argument("--handedness", type=Path, help="optional CSV with signer,dominant_side columns")
    parser.add_argument("--out", type=Path, help="output folder (defaults to data/interim/hand_detection/<table>)")
    args = parser.parse_args()
    if args.per_sign < 0:
        parser.error("--per-sign must be nonnegative")
    if args.stride < 1:
        parser.error("--stride must be positive")

    cfg = load_config()
    settings = cfg["hand_detection"].copy()
    default_weights = from_repo(settings.pop("weights"))
    weights = args.weights or default_weights
    batch_size = settings.pop("batch_size")
    max_gap = settings.pop("max_gap")
    table = args.table or cfg["paths"]["processed"] / cfg["datasets"]["splits"] / "aslc_50.csv"
    if not table.is_file():
        parser.error(f"split table missing: {table}. Run scripts/make_splits.py first.")
    for env_var, folder in (("YOLO_CONFIG_DIR", "ultralytics"), ("MPLCONFIGDIR", "matplotlib")):
        directory = cfg["paths"]["models"] / folder
        if env_var not in os.environ:
            directory.mkdir(parents=True, exist_ok=True)
            os.environ[env_var] = str(directory)
    if sys.platform == "win32":
        # Load the Holistic DLL before pandas and PyTorch load their native extensions.
        import_module("mediapipe")
    import pandas as pd
    from asl.hand_detection import SIDES, YoloHands, detect_video

    try:
        clips = pd.read_csv(table, dtype={"signer": str}, keep_default_na=False)
    except pd.errors.EmptyDataError:
        parser.error(f"split table is empty: {table}")
    required = {"path", "signer", "sign", "split"}
    if not required <= set(clips) or (clips[list(required)] == "").any().any() or clips["path"].duplicated().any():
        parser.error("the split table needs nonempty path, signer, sign and split values and unique paths")
    if args.split:
        clips = clips[clips["split"].isin(args.split)].copy()
    if clips.empty:
        parser.error("the split table has no clips for this selection")
    known_sides = {}
    if args.handedness:
        handedness = pd.read_csv(args.handedness, dtype=str, keep_default_na=False)
        if (not {"signer", "dominant_side"} <= set(handedness)
                or not handedness["dominant_side"].isin(SIDES).all()
                or (handedness["signer"] == "").any() or handedness["signer"].duplicated().any()):
            parser.error("handedness CSV needs one row per signer, with dominant_side equal to left or right")
        known_sides = handedness.set_index("signer")["dominant_side"].to_dict()

    paths = clips["path"].map(from_repo)
    available = paths.map(Path.is_file)
    selected = clips.loc[available]
    if args.per_sign:
        selected = selected.sample(frac=1, random_state=cfg["seed"])
        selected = selected.loc[~selected.duplicated(["sign", "signer"])].groupby("sign").head(args.per_sign)
    if selected.empty:
        parser.error("no downloaded clips for this selection. Run scripts/download_asl_citizen.py first.")
    if not weights.is_file():
        parser.error(f"hand weights missing: {weights}. See the Session 2 checkpoint in README.md.")

    out = args.out or cfg["paths"]["interim"] / "hand_detection" / table.stem
    with weights.open("rb") as checkpoint:
        weights_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    run = {
        "cache_version": CACHE_VERSION, "weights_sha256": weights_hash, "detector": settings,
        "batch_size": batch_size, "max_gap": max_gap, "stride": args.stride, "holistic": cfg["holistic"],
        "versions": {package: version(package) for package in ("torch", "ultralytics", "mediapipe", "opencv-contrib-python")},
    }
    run_key = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()[:16]
    cache = out / "tracks" / run_key
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "settings.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    clips = clips.assign(**dict.fromkeys(COUNTS, 0), motion_dominant="", track_file="", error="")
    clips["status"] = np.where(available, "not_sampled", "missing")
    detector = None
    print(f"Evaluating {len(selected)} clips across {selected['sign'].nunique()} signs on CPU "
          f"(frame stride {args.stride})", flush=True)
    for index, row in tqdm(selected.iterrows(), total=len(selected), unit="clip"):
        video = paths.at[index]
        path_key = hashlib.sha256(row["path"].encode()).hexdigest()[:16]
        dest = cache / f"{path_key}.npz"
        try:
            stat = video.stat()
            source = np.array([stat.st_size, stat.st_mtime_ns], dtype=np.int64)
            stats = None
            if dest.is_file():
                try:
                    with np.load(dest, allow_pickle=False) as saved:
                        if np.array_equal(saved["source"], source):
                            stats = clip_counts(saved)
                except (OSError, ValueError, KeyError, BadZipFile):
                    pass  # Recompute an incomplete or damaged cache entry.
            if stats is None:
                if detector is None:
                    detector = YoloHands(weights, **settings)
                tracks = detect_video(video, detector, cfg["holistic"], batch_size=batch_size,
                                      max_gap=max_gap, stride=args.stride)
                save_npz(dest, {**tracks, "source": source})
                stats = clip_counts(tracks)
        except (OSError, ValueError, RuntimeError) as exc:
            if detector is None:
                raise
            clips.loc[index, ["status", "error"]] = ["failed", str(exc)]
            tqdm.write(f"Failed {video.name}: {exc}")
            continue
        for key, value in stats.items():
            clips.at[index, key] = value
        clips.loc[index, ["status", "track_file"]] = ["evaluated", dest.relative_to(out).as_posix()]

    assign_roles(clips, known_sides)
    report = per_sign_report(clips)
    clips.to_csv(out / "per_clip.csv", index=False)
    report.to_csv(out / "per_sign.csv", float_format="%.6f")
    print(clips["status"].value_counts().to_string())
    print(f"Measured {int((report['frames'] > 0).sum())}/{len(report)} signs. Reports: {out}")
    return int((clips["status"] == "failed").any() or (report["frames"] == 0).any())


if __name__ == "__main__":
    raise SystemExit(main())
