from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.baseline_data import LANDMARK_IDS, N_CHANNELS, load_cohort, read_split_table  # noqa: E402
from asl.config import REPO_ROOT, load_config, repo_relative  # noqa: E402
from asl.datasets import islr  # noqa: E402
from asl.vocab import read_sign_list  # noqa: E402


def source_details(path: Path) -> dict:
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"table": repo_relative(path), "sha256": checksum}


def read_pretrain_report(checkpoint: Path, names: list[str], options: dict) -> dict:
    if checkpoint.suffix != ".keras" or not checkpoint.is_file():
        raise ValueError(f"expected an ISLR .keras checkpoint at {checkpoint}")
    report = json.loads(checkpoint.with_name("metrics.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("experiment") != "islr_pretrain" or report.get("classes") != names:
        raise ValueError("ISLR checkpoint metadata must contain the full 250-sign vocabulary in order")
    settings = report.get("settings", {})
    if (report.get("landmark_ids") != LANDMARK_IDS.tolist() or report.get("input_channels") != N_CHANNELS
            or not isinstance(settings, dict)
            or any(settings.get(key) != options[key] for key in ("reference_frames", "max_frames"))):
        raise ValueError("ISLR checkpoint preprocessing does not match the ASL Citizen baseline")
    if report.get("checkpoint_sha256") != source_details(checkpoint)["sha256"]:
        raise ValueError("ISLR checkpoint checksum does not match metrics.json from its pretraining run")
    if type(report.get("best_epoch")) is not int or report["best_epoch"] < 1:
        raise ValueError("ISLR checkpoint metadata needs a valid best_epoch")
    return report


def islr_cohort(args, cfg: dict, names: list[str]) -> tuple[dict, dict]:
    processed = cfg["paths"]["processed"]
    table_paths = (processed / "features" / "islr_all.csv", processed / cfg["datasets"]["splits"] / "islr_all.csv")
    table = args.islr_table
    if not table and not args.islr_root:
        table = next((path for path in table_paths if path.is_file()), None)
    if table:
        rows = read_split_table(table)
        details = source_details(table)
    else:
        root = args.islr_root or cfg["paths"]["raw"] / cfg["datasets"]["islr"]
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


def write_comparison(out: Path, data_source: dict) -> None:
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("experiment", "split", "clips", "accuracy", "macro_f1", "best_epoch"))
        writer.writeheader()
        for name in ("aslc_scratch", "aslc_transfer"):
            path = out / name / "metrics.json"
            if path.is_file():
                report = json.loads(path.read_text(encoding="utf-8"))
                if report["data_source"]["sha256"] == data_source["sha256"]:
                    for split, metrics in report["metrics"].items():
                        writer.writerow(dict(experiment=name, split=split, best_epoch=report["best_epoch"], **metrics))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("scratch", "pretrain", "transfer"), default="scratch")
    parser.add_argument("--aslc-manifest", type=Path)
    parser.add_argument("--signs", type=Path, default=REPO_ROOT / "configs" / "signs_50.txt")
    islr_input = parser.add_mutually_exclusive_group()
    islr_input.add_argument("--islr-table", type=Path, help="full 250-sign split or feature CSV")
    islr_input.add_argument("--islr-root", type=Path, help="extracted Google ISLR directory")
    islr_input.add_argument("--islr-checkpoint", type=Path, help="pretrained .keras file beside its metrics.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, help="maximum ASL Citizen epochs")
    parser.add_argument("--pretrain-epochs", type=int, help="maximum ISLR epochs")
    parser.add_argument("--threads", type=int, help="TensorFlow CPU threads")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.epochs, args.pretrain_epochs, args.threads)):
        parser.error("epoch counts and thread count must be positive")
    if args.islr_checkpoint and args.experiment != "transfer":
        parser.error("--islr-checkpoint requires --experiment transfer")

    cfg = load_config()
    options = cfg["keras_baseline"]
    out = args.out or cfg["paths"]["models"] / "keras_baseline"
    manifest = args.aslc_manifest or cfg["paths"]["processed"] / "features" / "aslc_50.csv"
    try:
        if args.experiment != "pretrain":
            names = read_sign_list(args.signs)
            aslc = load_cohort(read_split_table(manifest), names, dataset="asl_citizen", splits=("train", "val", "test"))
            aslc_source = source_details(manifest)
        if args.experiment != "scratch":
            islr_names = islr.load_vocab()
            if args.experiment == "transfer" and not set(names) <= set(islr_names):
                raise ValueError("all ASL Citizen signs must also exist in the Google ISLR vocabulary")
            if args.islr_checkpoint:
                pretrain_report = read_pretrain_report(args.islr_checkpoint, islr_names, options)
            else:
                pretrain, pretrain_source = islr_cohort(args, cfg, islr_names)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["KERAS_BACKEND"] = "tensorflow"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KERAS_HOME", str(out.resolve() / "keras_config"))
    Path(os.environ["KERAS_HOME"]).mkdir(parents=True, exist_ok=True)
    import tensorflow as tf
    from asl.keras_baseline import build_classifier, train

    threads = args.threads or options["cpu_threads"]
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(cfg["seed"])
    settings = {key: options[key] for key in ("reference_frames", "max_frames", "batch_size", "patience", "learning_rate")}
    settings.update(seed=cfg["seed"], epochs=args.epochs or options["epochs"], cpu_threads=threads)

    if args.experiment == "scratch":
        model = build_classifier(settings["max_frames"], names)
        experiment = "aslc_scratch"
    else:
        if args.islr_checkpoint:
            checkpoint = args.islr_checkpoint
            original = tf.keras.models.load_model(checkpoint, compile=False)
        else:
            print(f"Pretraining on {len(islr_names)} Google ISLR signs", flush=True)
            original = build_classifier(settings["max_frames"], islr_names)
            pretrain_settings = settings | {"epochs": args.pretrain_epochs or options["pretrain_epochs"],
                                            "batch_size": options["pretrain_batch_size"]}
            original, pretrain_report = train(original, pretrain, islr_names, out / "islr_pretrain",
                                             experiment="islr_pretrain", data_source=pretrain_source,
                                             settings=pretrain_settings, keep_in_memory=False)
            checkpoint = out / "islr_pretrain" / "best.keras"
        if args.experiment == "pretrain":
            print(f"Saved ISLR checkpoint and metrics under {checkpoint.parent}", flush=True)
            return 0
        model = build_classifier(settings["max_frames"], names, pretrained=original, source_names=islr_names)
        settings.update(learning_rate=options["fine_tune_learning_rate"], pretrained_epoch=pretrain_report["best_epoch"],
                        pretrained_checkpoint=repo_relative(checkpoint),
                        pretrained_checkpoint_sha256=pretrain_report["checkpoint_sha256"])
        experiment = "aslc_transfer"
    sizes = {split: len(clips) for split, clips in aslc.items()}
    print(f"Training {experiment} on {len(names)} ASL Citizen signs with split sizes {sizes}", flush=True)
    train(model, aslc, names, out / experiment, experiment=experiment, data_source=aslc_source,
          settings=settings, keep_in_memory=True)
    write_comparison(out, aslc_source)
    print(f"Saved Session 4 results under {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
