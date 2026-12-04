"""Run a group of the expanded-vocabulary CPU experiments with saved ISLR weights."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from evaluate_session6 import ABLATIONS, BASELINES, read_run
from prepare_session8 import wait_for_files

from asl.config import REPO_ROOT, load_config
from asl.vocab import read_sign_list


def islr_checkpoint(models, framework):
    stem, suffix = ("keras_baseline", "keras") if framework == "keras" else ("graph_transformer", "pt")
    previous = json.loads((models / stem / "aslc_transfer" / "metrics.json").read_text(encoding="utf-8"))
    digest = (previous["settings"]["pretrained_checkpoint_sha256"] if framework == "keras"
              else previous["pretrained"]["sha256"])
    return models / stem / "islr_imports" / digest[:12] / f"best.{suffix}"


def already_trained(checkpoint, manifest, names):
    predictions = checkpoint.with_name("test_predictions.npz")
    if not all(path.is_file() for path in (checkpoint, predictions, checkpoint.with_name("metrics.json"))):
        return False
    try:
        metadata = read_run(checkpoint, manifest, names)
        with np.load(predictions, allow_pickle=False) as saved:
            return (str(saved["checkpoint_sha256"]) == metadata["checkpoint_sha256"] and
                    str(saved["manifest_sha256"]) == metadata["data_source"]["sha256"])
    except (OSError, EOFError, KeyError, ValueError, BadZipFile):
        return False


def main():
    cfg = load_config()
    models = cfg["paths"]["models"]
    out = models / "session8"
    groups = {"keras": BASELINES[:2][::-1], "torch": BASELINES[2:][::-1], "ablations": ABLATIONS}
    groups.update({run[0]: (run,) for run in ABLATIONS})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=tuple(groups))
    parser.add_argument("--signs", type=Path, default=REPO_ROOT / "configs" / "signs_100.txt")
    parser.add_argument("--wait-seconds", type=int, default=0, help="allow feature extraction to finish first")
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("--wait-seconds cannot be negative")
    names = read_sign_list(args.signs)
    normal = cfg["paths"]["processed"] / "features" / f"aslc_{len(names)}.csv"
    alternate = out / "mediapipe_crops" / normal.name
    wait_for_files([normal], args.wait_seconds)
    selected = groups[args.group]
    if any(key == "no_yolo" for key, _, _ in selected) and not alternate.is_file():
        added = cfg["paths"]["processed"] / "session8_features" / "aslc_added.csv"
        subprocess.run([sys.executable, "scripts/prepare_mediapipe_crops.py", "--manifest", str(added),
                        "--out", str(alternate.parent)], cwd=REPO_ROOT, check=True)
        subprocess.run([sys.executable, "scripts/prepare_session8.py", "merge-mediapipe", "--signs", str(args.signs)],
                       cwd=REPO_ROOT, check=True)
    for key, label, relative in selected:
        checkpoint = out / relative
        manifest = alternate if key == "no_yolo" else normal
        if already_trained(checkpoint, manifest, names):
            print(f"Reusing completed {key} checkpoint.", flush=True)
            continue
        keras = checkpoint.suffix == ".keras"
        mode = checkpoint.parent.name.removeprefix("aslc_")
        script = "train_keras_baseline.py" if keras else "train_graph_transformer.py"
        command = [sys.executable, str(REPO_ROOT / "scripts" / script),
                   "--experiment" if keras else "--mode", mode, "--signs", str(args.signs),
                   "--aslc-manifest", str(manifest), "--out", str(checkpoint.parent.parent), "--save-test-logits"]
        if mode == "transfer":
            pretrain = islr_checkpoint(models, "keras" if keras else "torch")
            command.extend(("--islr-checkpoint" if keras else "--pretrained", str(pretrain)))
        if key == "no_crops":
            command.append("--no-crops")
        if key == "no_islr":
            command.extend(("--learning-rate", str(cfg["torch_main"]["fine_tune_learning_rate"])))
        print(f"{key} on {len(names)} signs: {label}", flush=True)
        subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
