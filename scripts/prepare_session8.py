"""Prepare the new ASL Citizen clips and reuse existing features for vocabulary growth."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from extract_features import write_manifest

from asl.baseline_data import read_split_table, source_details
from asl.config import REPO_ROOT, from_repo, load_config
from asl.datasets.islr import load_vocab
from asl.vocab import read_sign_list

IDENTITY = ("dataset", "path", "signer", "sign", "label", "split", "gloss", "video")
SPLITS = ("train", "val", "test")


def wait_for_files(paths, seconds):
    deadline = time.monotonic() + seconds
    while missing := [path for path in paths if not path.is_file()]:
        if time.monotonic() >= deadline:
            raise FileNotFoundError(f"missing Session 8 input {missing[0]}")
        time.sleep(min(8, max(0, deadline - time.monotonic())))


def identity(row):
    return tuple(row[key] for key in IDENTITY)


def verify_split(rows, names):
    signers = {}
    labels = {name: str(i) for i, name in enumerate(names)}
    seen = {split: set() for split in SPLITS}
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError("the split contains duplicate videos")
    for row in rows:
        split, signer, name = row["split"], row["signer"], row["sign"]
        if row["dataset"] != "asl_citizen" or split not in seen or labels.get(name) != row["label"] or not signer:
            raise ValueError(f"invalid split row for {row['path']}")
        if signers.setdefault(signer, split) != split:
            raise ValueError(f"signer {signer} appears in more than one split")
        seen[split].add(name)
    if seen["train"] != set(names) or seen["test"] != set(names) or not seen["val"]:
        raise ValueError("the expanded split needs all signs in train and test and a nonempty validation set")


def verify_features(features, expected):
    if [identity(row) for row in features] != [identity(row) for row in expected]:
        raise ValueError("the feature table changes the ordered source clips, signs, or splits")
    for row in features:
        if row["status"] not in {"saved", "cached"} or not row["features_path"] or int(row["frames"]) < 1:
            raise ValueError(f"features are incomplete for {row['path']}")


def extraction_settings(rows):
    runs = {from_repo(row["features_path"]).parent.parent for row in rows}
    if len(runs) != 1:
        raise ValueError("the feature manifest must use a single extraction configuration")
    return json.loads((next(iter(runs)) / "settings.json").read_text(encoding="utf-8"))


def compare_crop_audit(root, original, alternate):
    audit = json.loads((root / "crop_audit.json").read_text(encoding="utf-8"))
    for key, path in (("original_manifest", original), ("mediapipe_manifest", alternate)):
        if audit[key]["sha256"] != source_details(path)["sha256"]:
            raise ValueError(f"MediaPipe crop audit does not match {path}")
    return audit


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("split", "merge", "merge-mediapipe"))
    parser.add_argument("--signs", type=Path, default=REPO_ROOT / "configs" / "signs_100.txt")
    args = parser.parse_args()
    names = read_sign_list(args.signs)
    original = read_sign_list(REPO_ROOT / "configs" / "signs_50.txt")
    if len(names) <= len(original) or names[:len(original)] != original or not set(names) <= set(load_vocab()):
        raise ValueError("the expanded ISLR vocabulary must append signs to the original ordered 50")

    processed = cfg["paths"]["processed"]
    splits = processed / cfg["datasets"]["splits"]
    features = processed / "features"
    base = features / "aslc_50.csv"
    added = processed / "session8_features" / "aslc_added.csv"
    filename = f"aslc_{len(names)}.csv"
    full = features / filename
    out = cfg["paths"]["models"] / "session8"
    old_rows = read_split_table(base)
    rows = read_split_table(splits / filename)
    verify_split(rows, names)
    old = [row for row in rows if int(row["label"]) < len(original)]
    new = [row for row in rows if int(row["label"]) >= len(original)]
    verify_features(old_rows, old)

    if args.stage == "split":
        write_manifest(splits / "aslc_added.csv", new)
        (splits / "signs_added.txt").write_text("\n".join(names[len(original):]) + "\n", encoding="utf-8")
        print(f"Reusing {len(old_rows)} clips and preparing {len(new)} clips for {len(names) - len(original)} new signs.")
        return

    new_rows = read_split_table(added)
    verify_features(new_rows, new)
    if extraction_settings(old_rows) != extraction_settings(new_rows):
        raise ValueError("new features use different extraction settings from the original 50")

    if args.stage == "merge-mediapipe":
        old_dir = cfg["paths"]["models"] / "session6" / "mediapipe_crops"
        new_dir = out / "mediapipe_crops"
        old_mp = old_dir / base.name
        new_mp = new_dir / added.name
        old_audit = compare_crop_audit(old_dir, base, old_mp)
        new_audit = compare_crop_audit(new_dir, added, new_mp)
        if any(old_audit[field] != new_audit[field] for field in ("encoder", "padding", "version")):
            raise ValueError("the new and reused MediaPipe caches use different crop settings")
        old_rows, new_rows = read_split_table(old_mp), read_split_table(new_mp)
        verify_features(old_rows, old)
        verify_features(new_rows, new)
        full = new_dir / filename

    by_path = {row["path"]: row for row in (*old_rows, *new_rows)}
    write_manifest(full, [by_path[row["path"]] for row in rows])
    print(f"Wrote {full} with {len(old_rows)} reused clips and {len(new_rows)} newly processed clips.")


if __name__ == "__main__":
    main()
