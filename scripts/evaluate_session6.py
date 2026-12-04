"""Evaluate Session 4–6 checkpoints on the same held-out ASL Citizen signers."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.baseline_data import LANDMARK_IDS, N_CHANNELS, load_cohort, read_split_table, source_details  # noqa: E402
from asl.config import REPO_ROOT, load_config  # noqa: E402
from asl.vocab import read_sign_list  # noqa: E402

BASELINES = (
    ("keras_scratch", "TensorFlow / Keras Conv1D–BiGRU from scratch", "keras_baseline/aslc_scratch/best.keras"),
    ("keras_transfer", "TensorFlow / Keras Conv1D–BiGRU with ISLR", "keras_baseline/aslc_transfer/best.keras"),
    ("torch_scratch", "PyTorch Graph Transformer from scratch", "graph_transformer/aslc_scratch/best.pt"),
    ("torch_transfer", "PyTorch Graph Transformer with ISLR", "graph_transformer/aslc_transfer/best.pt"),
)
ABLATIONS = (
    ("no_crops", "Landmarks only", "ablate_no_crops/aslc_transfer/best.pt"),
    ("no_yolo", "MediaPipe-only crops", "ablate_no_yolo/aslc_transfer/best.pt"),
    ("no_islr", "Random initialization at the transfer learning rate", "ablate_no_islr/aslc_scratch/best.pt"),
)
COHORT_FIELDS = ("dataset", "path", "signer", "sign", "label", "split")
SCORE_FIELDS = ("top1_accuracy", "top5_accuracy", "macro_f1")
SUMMARY_FIELDS = ("run", "model", "clips", "signers", "best_epoch", *SCORE_FIELDS)


def logits_torch(checkpoint, metadata, clips):
    import torch
    from torch.utils.data import DataLoader

    from asl.graph_data import GraphClips
    from asl.graph_transformer import GraphTransformer

    settings = metadata["settings"]
    torch.set_num_threads(settings["cpu_threads"])
    model = GraphTransformer(len(metadata["classes"]), **metadata["architecture"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    dataset = GraphClips(clips, crops=metadata.get("crop_features", True), training=False,
                         seed=metadata["seed"], reference_frames=settings["reference_frames"],
                         max_frames=metadata["architecture"]["max_frames"])
    with torch.inference_mode():
        return np.concatenate([model(**inputs).numpy() for inputs, _ in
                               DataLoader(dataset, batch_size=settings["batch_size"], num_workers=0)])


def logits_keras(checkpoint, metadata, clips):
    import keras
    import tensorflow as tf

    from asl.keras_baseline import make_dataset

    settings = metadata["settings"]
    tf.config.threading.set_intra_op_parallelism_threads(settings["cpu_threads"])
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = keras.models.load_model(checkpoint, compile=False)
    options = {key: settings[key] for key in ("reference_frames", "max_frames", "batch_size")}
    dataset = make_dataset(clips, seed=settings["seed"], training=False, keep_in_memory=False, batch_options=options)
    return np.concatenate([model(inputs, training=False).numpy() for inputs, _ in dataset])


def summarize(logits, truth, n_classes):
    if logits.shape != (len(truth), n_classes) or not np.isfinite(logits).all() or n_classes < 5:
        raise ValueError("expected one finite score per class on every test clip and at least five classes")
    top5 = np.argsort(-logits, axis=1, kind="stable")[:, :5]
    predictions = top5[:, 0]
    scores = {"top1_accuracy": float((predictions == truth).mean()),
              "top5_accuracy": float((top5 == truth[:, None]).any(axis=1).mean()),
              "macro_f1": float(f1_score(truth, predictions, labels=np.arange(n_classes),
                                        average="macro", zero_division=0))}
    return scores, predictions


def read_run(checkpoint, manifest, names):
    metadata = json.loads(checkpoint.with_name("metrics.json").read_text(encoding="utf-8"))
    sha256 = source_details(checkpoint)["sha256"]
    if checkpoint.suffix == ".keras" and metadata["experiment"] == "aslc_scratch" and \
            metadata.get("input_channels") == N_CHANNELS:
        # The initial Session 4 report predates checkpoint hashing and landmark-ID logging.
        metadata.setdefault("checkpoint_sha256", sha256)
        metadata.setdefault("landmark_ids", LANDMARK_IDS.tolist())
    if (metadata["checkpoint_sha256"] != sha256 or metadata["classes"] != names or
            metadata["data_source"]["sha256"] != source_details(manifest)["sha256"] or
            metadata["landmark_ids"] != LANDMARK_IDS.tolist()):
        raise ValueError(f"checkpoint, vocabulary or feature manifest does not match {checkpoint}")
    return metadata


def confusion_pairs(matrix, names):
    pairs = [{"sign_a": a, "sign_b": b, "a_predicted_as_b": int(matrix[i, j]),
              "b_predicted_as_a": int(matrix[j, i]), "total": int(matrix[i, j] + matrix[j, i]),
              "support_a": int(matrix[i].sum()), "support_b": int(matrix[j].sum())}
             for i, a in enumerate(names) for j, b in enumerate(names) if i < j and matrix[i, j] + matrix[j, i]]
    return sorted(pairs, key=lambda pair: (-pair["total"], pair["sign_a"], pair["sign_b"]))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_confusion(out, matrix, names, *, title="PyTorch Graph Transformer with ISLR on unseen signers"):
    from matplotlib import pyplot as plt

    write_csv(out / "confusion_matrix.csv", ("true_sign", *names),
              [dict(zip(names, row, strict=True), true_sign=name) for name, row in zip(names, matrix, strict=True)])
    support = matrix.sum(axis=1, keepdims=True)
    fractions = np.divide(matrix, support, out=np.zeros(matrix.shape, dtype=float), where=support != 0)
    height = max(12, 0.18 * len(names))
    fig, ax = plt.subplots(figsize=(height + 1, height), layout="constrained")
    image = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
    ax.set_xticks(np.arange(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(names)), names, fontsize=7)
    ax.set(xlabel="Predicted sign", ylabel="True sign", title=title)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Fraction of clips for each true sign")
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def write_report(out, comparison, ablations, names, matrix, split_signers, audit):
    write_csv(out / "framework_comparison.csv", SUMMARY_FIELDS, comparison)
    delta_fields = tuple(f"delta_{key}_pp" for key in SCORE_FIELDS)
    write_csv(out / "ablations.csv", (*SUMMARY_FIELDS, *delta_fields), ablations)
    pairs = confusion_pairs(matrix, names)
    write_csv(out / "most_confused_pairs.csv", ("sign_a", "sign_b", "a_predicted_as_b", "b_predicted_as_a", "total",
                                             "support_a", "support_b"), pairs)
    write_confusion(out, matrix, names)

    main = comparison[-1]
    lines = ["# Session 6 evaluation", "",
             f"The ASL Citizen test set contains {main['clips']} clips across {len(names)} signs and "
             f"{main['signers']} unseen signers. The train, validation, and test signer sets are disjoint "
             f"({split_signers['train']}, {split_signers['val']}, and {split_signers['test']} signers). "
             "Checkpoints were selected on validation loss.", "",
             "## Framework and model comparison", "", "| Model | Top-1 | Top-5 | Macro-F1 |",
             "|---|---:|---:|---:|"]
    for row in comparison:
        lines.append(f"| {row['model']} | {row['top1_accuracy']:.2%} | {row['top5_accuracy']:.2%} | {row['macro_f1']:.4f} |")
    lines.extend(["", "The original Keras scratch report predates checkpoint hashing. The evaluator hashes "
                  "the current checkpoint and verifies that it reproduces the recorded test accuracy and macro-F1."])
    lines.extend(["", "## PyTorch ablations", "", "Top-1 changes are in percentage points relative to the full model. "
                  "The ablations share the full model's split, seed, and optimization settings.", "",
                  "| Model | Top-1 | Top-5 | Macro-F1 | Top-1 change |", "|---|---:|---:|---:|---:|"])
    for row in ablations:
        lines.append(f"| {row['model']} | {row['top1_accuracy']:.2%} | {row['top5_accuracy']:.2%} | "
                     f"{row['macro_f1']:.4f} | {row['delta_top1_accuracy_pp']:+.2f} pp |")
    kept, removed = audit["reencoded_mediapipe_hands"], audit["removed_hands"]
    lines.extend(["", f"The no-YOLO run re-encoded {kept:,} YOLO hand slots from saved Holistic landmarks. "
                  f"It masked {removed:,} slots without a valid MediaPipe box and reused {audit['original_mediapipe_hands']:,} "
                  "existing MediaPipe crops. Each ablation is a single training run with seed 42.", "",
                  "## Most confused signs in the full model", "",
                  "| Pair | First predicted as second | Second predicted as first | Total |", "|---|---:|---:|---:|"])
    lines.extend(f"| {p['sign_a']} / {p['sign_b']} | {p['a_predicted_as_b']} | {p['b_predicted_as_a']} | {p['total']} |"
                 for p in pairs[:10])
    lines.extend(["", "[Confusion matrix image](confusion_matrix.png) · [Counts](confusion_matrix.csv) · "
                  "[All confused pairs](most_confused_pairs.csv)", ""])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    cfg = load_config()
    models = cfg["paths"]["models"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("keras", "torch", "ablations", "report"))
    parser.add_argument("--out", type=Path, default=models / "session6")
    args = parser.parse_args()
    out = args.out
    names = read_sign_list(REPO_ROOT / "configs" / "signs_50.txt")
    manifest = cfg["paths"]["processed"] / "features" / "aslc_50.csv"
    base_rows = read_split_table(manifest)
    cohort = load_cohort(base_rows, names, dataset="asl_citizen", splits=("train", "val", "test"))
    truth = np.array([clip.label for clip in cohort["test"]])
    if set(truth) != set(range(len(names))):
        raise ValueError("the test split must represent all evaluated signs")
    signers = {split: len({clip.signer for clip in clips}) for split, clips in cohort.items()}

    mp_manifest = out / "mediapipe_crops" / manifest.name
    if args.task in {"ablations", "report"}:
        alternate_rows = read_split_table(mp_manifest)
        if [[row[key] for key in COHORT_FIELDS] for row in base_rows] != [
                [row[key] for key in COHORT_FIELDS] for row in alternate_rows]:
            raise ValueError("the MediaPipe manifest changes the ordered clip cohort")
        mp_cohort = load_cohort(alternate_rows, names, dataset="asl_citizen", splits=("train", "val", "test"))
    runs = {"keras": BASELINES[:2], "torch": BASELINES[2:], "ablations": ABLATIONS,
            "report": (*BASELINES, *ABLATIONS)}[args.task]
    predictions_dir = out / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    results, metadata_by_run = {}, {}
    for key, label, relative in runs:
        checkpoint = (out if key.startswith("no_") else models) / relative
        table = mp_manifest if key == "no_yolo" else manifest
        metadata = read_run(checkpoint, table, names)
        metadata_by_run[key] = metadata
        if metadata["signer_counts"] != signers or metadata["split_sizes"] != {s: len(c) for s, c in cohort.items()}:
            raise ValueError(f"recorded split counts differ for {key}")
        prediction_file = predictions_dir / f"{key}.npz"
        if args.task == "report":
            with np.load(prediction_file, allow_pickle=False) as saved:
                if (str(saved["checkpoint_sha256"]) != metadata["checkpoint_sha256"] or
                        str(saved["manifest_sha256"]) != metadata["data_source"]["sha256"] or
                        not np.array_equal(saved["truth"], truth)):
                    raise ValueError(f"stale or misaligned predictions for {key}")
                logits = saved["logits"]
        else:
            predict = logits_keras if args.task == "keras" else logits_torch
            clips = (mp_cohort if key == "no_yolo" else cohort)["test"]
            logits = predict(checkpoint, metadata, clips)
        scores, guesses = summarize(logits, truth, len(names))
        recorded = metadata["metrics"]["test"]
        if (recorded["clips"] != len(truth) or abs(recorded["accuracy"] - scores["top1_accuracy"]) > 1e-9 or
                abs(recorded["macro_f1"] - scores["macro_f1"]) > 1e-9):
            raise ValueError(f"predictions do not reproduce checkpoint metrics for {key}")
        if args.task != "report":
            handle = NamedTemporaryFile(dir=predictions_dir, suffix=".tmp", delete=False)
            temp = Path(handle.name)
            try:
                with handle:
                    np.savez_compressed(handle, logits=logits, truth=truth,
                                        checkpoint_sha256=metadata["checkpoint_sha256"],
                                        manifest_sha256=metadata["data_source"]["sha256"])
                temp.replace(prediction_file)
            finally:
                temp.unlink(missing_ok=True)
        if key == "torch_transfer":
            matrix = confusion_matrix(truth, guesses, labels=np.arange(len(names)))
        results[key] = {"run": key, "model": label, "clips": len(truth), "signers": signers["test"],
                        "best_epoch": metadata["best_epoch"], **scores}
        print(f"{key}: top-1 {scores['top1_accuracy']:.2%}, top-5 {scores['top5_accuracy']:.2%}, "
              f"macro-F1 {scores['macro_f1']:.4f}", flush=True)

    if args.task == "report":
        full = metadata_by_run["torch_transfer"]
        for key, _, _ in ABLATIONS:
            run = metadata_by_run[key]
            actual_pretrain = (run["pretrained"] or {}).get("sha256")
            expected_pretrain = None if key == "no_islr" else full["pretrained"]["sha256"]
            if (any(run[field] != full[field] for field in ("settings", "architecture", "seed")) or
                    run["crop_features"] != (key != "no_crops") or actual_pretrain != expected_pretrain):
                raise ValueError(f"training control does not match for {key}")
        audit = json.loads((mp_manifest.parent / "crop_audit.json").read_text(encoding="utf-8"))
        if (audit["original_manifest"]["sha256"] != full["data_source"]["sha256"] or
                audit["mediapipe_manifest"]["sha256"] != metadata_by_run["no_yolo"]["data_source"]["sha256"]):
            raise ValueError("crop audit and evaluated manifests differ")
        comparison = [results[key] for key, _, _ in BASELINES]
        ablations = [results["torch_transfer"], *(results[key] for key, _, _ in ABLATIONS)]
        ablations = [row | {f"delta_{key}_pp": 100 * (row[key] - ablations[0][key]) for key in SCORE_FIELDS}
                     for row in ablations]
        write_report(out, comparison, ablations, names, matrix, signers, audit)
        print(f"Saved {out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
