"""Train the CPU graph transformer for Session 5."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.baseline_data import (  # noqa: E402
    LANDMARK_IDS, load_cohort, load_islr_cohort, read_split_table, save_test_predictions, source_details,
)
from asl.config import REPO_ROOT, load_config  # noqa: E402
from asl.datasets.islr import load_vocab  # noqa: E402
from asl.graph_data import GraphClips  # noqa: E402
from asl.graph_transformer import GraphTransformer  # noqa: E402
from asl.vocab import read_sign_list  # noqa: E402

MODEL_KEYS = ("max_frames", "width", "graph_width", "layers", "heads", "dropout")


def load_pretrained(path: Path, target_names: list[str], model_options: dict, reference_frames: int) -> GraphTransformer:
    """Load a matching landmark pretrain and select classifier rows by sign name."""
    report = json.loads(path.with_name("metrics.json").read_text(encoding="utf-8"))
    source_names = load_vocab()
    if report.get("experiment") != "islr_pretrain" or report.get("classes") != source_names:
        raise ValueError("checkpoint must come from the 250-sign PyTorch ISLR pretrain")
    if report.get("architecture") != model_options or report.get("landmark_ids") != LANDMARK_IDS.tolist() \
            or report.get("reference_frames") != reference_frames:
        raise ValueError("pretrained graph architecture or landmark preprocessing differs from this run")
    if report.get("checkpoint_sha256") != source_details(path)["sha256"]:
        raise ValueError("checkpoint checksum does not match the ISLR metrics file")
    if not set(target_names) <= set(source_names):
        raise ValueError("every target sign must appear in the ISLR vocabulary")

    state = torch.load(path, map_location="cpu", weights_only=True)
    model = GraphTransformer(len(target_names), **model_options)
    head = f"classifier.{len(model.classifier) - 1}"
    index = {name: i for i, name in enumerate(source_names)}
    take = [index[name] for name in target_names]
    for field in ("weight", "bias"):
        key = f"{head}.{field}"
        if state[key].shape[0] != len(source_names):
            raise ValueError("checkpoint classifier size does not match the ISLR vocabulary")
        state[key] = state[key][take]
    model.load_state_dict(state, strict=True)
    return model


def run_epoch(model, loader, n_classes: int, optimizer=None, *, logits_batches=None) -> dict:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    true, predicted = [], []
    with torch.set_grad_enabled(training):
        for batch, (inputs, target) in enumerate(loader, start=1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs)
            loss = torch.nn.functional.cross_entropy(logits, target, label_smoothing=0.05 if training else 0)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training or evaluation loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += float(loss.detach()) * len(target)
            true.append(target.numpy())
            predicted.append(logits.detach().argmax(dim=1).numpy())
            if logits_batches is not None:
                logits_batches.append(logits.detach().numpy())
            if training and len(loader) >= 200 and (batch == 1 or batch % 200 == 0):
                print(f"  Batch {batch}/{len(loader)}", flush=True)
    truth, guesses = np.concatenate(true), np.concatenate(predicted)
    return {"clips": len(truth), "loss": loss_sum / len(truth), "accuracy": float(np.mean(truth == guesses)),
            "macro_f1": float(f1_score(truth, guesses, labels=np.arange(n_classes), average="macro", zero_division=0))}


def write_comparison(out: Path, keras_root: Path, source: dict) -> None:
    runs = (("keras_aslc_scratch", keras_root / "aslc_scratch"), ("keras_aslc_transfer", keras_root / "aslc_transfer"),
            ("torch_aslc_scratch", out / "aslc_scratch"), ("torch_aslc_transfer", out / "aslc_transfer"))
    fields = ("experiment", "split", "clips", "accuracy", "macro_f1", "best_epoch")
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, folder in runs:
            metrics = folder / "metrics.json"
            if not metrics.is_file():
                continue
            report = json.loads(metrics.read_text(encoding="utf-8"))
            if report["data_source"]["sha256"] != source["sha256"]:
                continue
            for split, scores in report["metrics"].items():
                writer.writerow(dict(experiment=name, split=split, best_epoch=report["best_epoch"],
                                     **{key: scores[key] for key in ("clips", "accuracy", "macro_f1")}))


def train(model, cohort, names, out, *, mode, architecture, settings, source, seed, pretrained, crops,
          save_test_logits=False):
    datasets = {split: GraphClips(clips, crops=crops, compact=mode == "pretrain", training=split == "train", seed=seed,
                                  reference_frames=settings["reference_frames"], max_frames=architecture["max_frames"])
                for split, clips in cohort.items()}
    loaders = {split: DataLoader(dataset, batch_size=settings["batch_size"], shuffle=split == "train",
                                 generator=torch.Generator().manual_seed(seed), num_workers=0)
               for split, dataset in datasets.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3, min_lr=1e-5)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "best.pt"
    best_loss, best_epoch = float("inf"), 0
    columns = ("epoch", "learning_rate", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_macro_f1")
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for epoch in range(1, settings["epochs"] + 1):
            started = time.perf_counter()
            datasets["train"].epoch = epoch - 1
            lr = optimizer.param_groups[0]["lr"]
            trained = run_epoch(model, loaders["train"], len(names), optimizer)
            validated = run_epoch(model, loaders["val"], len(names))
            val_loss = validated["loss"]
            writer.writerow(dict(epoch=epoch, learning_rate=lr, train_loss=trained["loss"], train_accuracy=trained["accuracy"],
                                 val_loss=val_loss, val_accuracy=validated["accuracy"], val_macro_f1=validated["macro_f1"]))
            handle.flush()
            print(f"Epoch {epoch}/{settings['epochs']} ({time.perf_counter() - started:.1f}s) "
                  f"train={trained['accuracy']:.2%} val={validated['accuracy']:.2%} val_loss={val_loss:.4f}", flush=True)
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                temp = checkpoint.with_suffix(".tmp")
                torch.save(model.state_dict(), temp)
                temp.replace(checkpoint)
            scheduler.step(val_loss)
            if epoch - best_epoch >= settings["patience"]:
                break

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    logits_batches = [] if save_test_logits else None
    scores = {split: run_epoch(model, loader, len(names), logits_batches=logits_batches if split == "test" else None)
              for split, loader in loaders.items() if split != "train"}
    report = {"experiment": out.name, "classes": names, "data_source": source, "architecture": architecture,
              "landmark_ids": LANDMARK_IDS.tolist(), "reference_frames": settings["reference_frames"],
              "settings": settings, "seed": seed, "pretrained": pretrained, "crop_features": crops,
              "torch": str(torch.__version__), "platform": platform.system(),
              "parameters": sum(p.numel() for p in model.parameters()),
              "best_epoch": best_epoch, "epochs_completed": epoch,
              "checkpoint_sha256": source_details(checkpoint)["sha256"],
              "split_sizes": {split: len(clips) for split, clips in cohort.items()},
              "signer_counts": {split: len({clip.signer for clip in clips}) for split, clips in cohort.items()},
              "metrics": scores}
    if save_test_logits:
        save_test_predictions(out / "test_predictions.npz", logits_batches, cohort["test"], report)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for split, score in scores.items():
        print(f"{split}: {score['accuracy']:.2%} accuracy, {score['macro_f1']:.4f} macro-F1", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("scratch", "pretrain", "transfer"), default="scratch")
    parser.add_argument("--aslc-manifest", type=Path)
    parser.add_argument("--signs", type=Path, default=REPO_ROOT / "configs" / "signs_50.txt")
    pretraining_data = parser.add_mutually_exclusive_group()
    pretraining_data.add_argument("--islr-root", type=Path)
    pretraining_data.add_argument("--islr-table", type=Path)
    parser.add_argument("--pretrained", type=Path, help="ISLR best.pt beside its metrics.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--learning-rate", type=float, help="override the configured initial learning rate")
    parser.add_argument("--no-crops", action="store_true", help="use only landmarks from the ASL Citizen archives")
    parser.add_argument("--save-test-logits", action="store_true")
    args = parser.parse_args()
    if any(v is not None and v < 1 for v in (args.epochs, args.threads)):
        parser.error("epochs and threads must be positive")
    if args.learning_rate is not None and (not np.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("learning rate must be finite and positive")
    if (args.mode == "transfer") != (args.pretrained is not None):
        parser.error("--mode transfer requires --pretrained and is its only supported mode")
    if args.mode != "pretrain" and (args.islr_root or args.islr_table):
        parser.error("--islr-root and --islr-table require --mode pretrain")
    if args.save_test_logits and args.mode == "pretrain":
        parser.error("--save-test-logits requires an ASL Citizen experiment")

    cfg = load_config()
    seed = cfg["seed"]
    options = cfg["torch_main"]
    architecture = {key: options[key] for key in MODEL_KEYS}
    settings = {key: options[key] for key in ("reference_frames", "batch_size", "patience", "learning_rate", "weight_decay")}
    settings.update(epochs=args.epochs or options["epochs"], cpu_threads=args.threads or options["cpu_threads"])
    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(seed)
    out = args.out or cfg["paths"]["models"] / "graph_transformer"
    try:
        if args.mode == "pretrain":
            names = load_vocab()
            cohort, source = load_islr_cohort(cfg, names, root=args.islr_root, table=args.islr_table)
            settings.update(epochs=args.epochs or options["pretrain_epochs"], batch_size=options["pretrain_batch_size"])
            experiment = "islr_pretrain"
        else:
            names = read_sign_list(args.signs)
            table = args.aslc_manifest or cfg["paths"]["processed"] / "features" / "aslc_50.csv"
            cohort = load_cohort(read_split_table(table), names, dataset="asl_citizen", splits=("train", "val", "test"))
            source = source_details(table)
            experiment = f"aslc_{args.mode}"
        if args.pretrained:
            model = load_pretrained(args.pretrained, names, architecture, settings["reference_frames"])
            pretrained = source_details(args.pretrained)
            settings["learning_rate"] = options["fine_tune_learning_rate"]
        else:
            model = GraphTransformer(len(names), **architecture)
            pretrained = None
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    if args.learning_rate is not None:
        settings["learning_rate"] = args.learning_rate

    print(f"Training {experiment} for {len(names)} signs on CPU ({settings['cpu_threads']} threads)", flush=True)
    print({split: len(clips) for split, clips in cohort.items()}, flush=True)
    train(model, cohort, names, out / experiment, mode=args.mode, architecture=architecture,
          settings=settings, source=source, seed=seed, pretrained=pretrained,
          crops=args.mode != "pretrain" and not args.no_crops, save_test_logits=args.save_test_logits)
    if args.mode != "pretrain":
        write_comparison(out, cfg["paths"]["models"] / "keras_baseline", source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
