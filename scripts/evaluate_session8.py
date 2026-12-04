"""Measure vocabulary growth on all test clips and on the original matched clips."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from evaluate_session6 import ABLATIONS, BASELINES, SCORE_FIELDS, confusion_pairs, read_run, summarize, write_confusion, write_csv
from prepare_session8 import SPLITS, identity, verify_split, wait_for_files

from asl.baseline_data import read_split_table
from asl.config import REPO_ROOT, load_config
from asl.vocab import read_sign_list


def checked_predictions(path, metadata, truth, n_classes):
    with np.load(path, allow_pickle=False) as saved:
        if (str(saved["checkpoint_sha256"]) != metadata["checkpoint_sha256"] or
                str(saved["manifest_sha256"]) != metadata["data_source"]["sha256"] or
                not np.array_equal(saved["truth"], truth)):
            raise ValueError(f"unaligned or stale test predictions in {path}")
        logits = saved["logits"]
    scores, predictions = summarize(logits, truth, n_classes)
    recorded = metadata["metrics"]["test"]
    if (recorded["clips"] != len(truth) or abs(recorded["accuracy"] - scores["top1_accuracy"]) > 1e-9 or
            abs(recorded["macro_f1"] - scores["macro_f1"]) > 1e-9):
        raise ValueError(f"prediction scores differ from the checkpoint evaluation in {path}")
    return scores, predictions, np.argsort(-logits, axis=1, kind="stable")[:, :5]


def subset_scores(truth, top5):
    return {"top1_accuracy": float((top5[:, 0] == truth).mean()),
            "top5_accuracy": float((top5 == truth[:, None]).any(axis=1).mean()),
            "macro_f1": float(f1_score(truth, top5[:, 0], labels=np.unique(truth), average="macro", zero_division=0))}


def write_report(out, names, original, test_counts, split_counts, metrics, pairs):
    comparison, ablations, details = [], [], []
    for key, description, _ in (*BASELINES, *ABLATIONS):
        blocks = metrics[key]
        details.extend({"run": key, "model": description, "test_cohort": cohort,
                        "classes": len(original) if cohort == "50_class_original" else len(names),
                        "clips": test_counts[cohort], **scores} for cohort, scores in blocks.items())
        full, matched, added = (blocks[name] for name in ("all", "same_original_clips", "added_clips"))
        if key in {run for run, _, _ in BASELINES}:
            previous = blocks["50_class_original"]
            comparison.append({"run": key, "model": description, "top1_at_50": previous["top1_accuracy"],
                               "top1_on_same_clips": matched["top1_accuracy"],
                               "matched_top1_change_pp": 100 * (matched["top1_accuracy"] - previous["top1_accuracy"]),
                               "top1_added_clips": added["top1_accuracy"], **full})
        if key == "torch_transfer" or key in {run for run, _, _ in ABLATIONS}:
            base = metrics["torch_transfer"]["all"]["top1_accuracy"]
            ablations.append({"run": key, "model": description, **full,
                              "top1_change_pp": 100 * (full["top1_accuracy"] - base)})

    write_csv(out / "growth_comparison.csv", tuple(comparison[0]), comparison)
    write_csv(out / "ablations.csv", tuple(ablations[0]), ablations)
    write_csv(out / "cohort_metrics.csv", ("run", "model", "test_cohort", "classes", "clips", *SCORE_FIELDS), details)
    write_csv(out / "most_confused_pairs.csv", ("sign_a", "sign_b", "a_predicted_as_b", "b_predicted_as_a", "total",
                                               "support_a", "support_b"), pairs)

    lines = [f"# Session 8 · {len(original)} to {len(names)} signs", "",
             "The expanded vocabulary keeps the original label indices and official signer splits. The new classifiers "
             "trained on the expanded set using the saved original features and the newly extracted clips. Both transfer "
             "models reused their full-vocabulary ISLR checkpoints.", "", "| Split | Clips | Signers |",
             "|---|---:|---:|"]
    lines.extend(f"| {split} | {count} | {signers} |" for split, (count, signers) in split_counts.items())
    lines.extend(["", f"The test set includes {test_counts['same_original_clips']} original clips and "
                  f"{test_counts['added_clips']} clips for the added signs. The matched comparison evaluates the same "
                  f"original clips against all {len(names)} classifier outputs. Top-5 and macro-F1 in the table cover "
                  "the complete expanded test set.", "",
                  "| Model | Original top-1 | Expanded top-1 on same clips | Change (pp) | Added clips top-1 | "
                  "All clips top-1 | All clips top-5 | All clips macro-F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in comparison:
        lines.append(f"| {row['model']} | {row['top1_at_50']:.2%} | {row['top1_on_same_clips']:.2%} | "
                     f"{row['matched_top1_change_pp']:+.2f} | {row['top1_added_clips']:.2%} | "
                     f"{row['top1_accuracy']:.2%} | {row['top5_accuracy']:.2%} | {row['macro_f1']:.4f} |")
    lines.extend(["", "## PyTorch ablations", "", "Each ablation uses the expanded split and the full model's "
                  "training settings. The outcomes are from one training seed.", "",
                  "| Model | Top-1 | Top-5 | Macro-F1 | Top-1 change (pp) |", "|---|---:|---:|---:|---:|"])
    for row in ablations:
        lines.append(f"| {row['model']} | {row['top1_accuracy']:.2%} | {row['top5_accuracy']:.2%} | "
                     f"{row['macro_f1']:.4f} | {row['top1_change_pp']:+.2f} |")
    lines.extend(["", "## Most-confused pairs in the full model", "", "| Signs | Errors across both directions |", "|---|---:|"])
    lines.extend(f"| {row['sign_a']} / {row['sign_b']} | {row['total']} |" for row in pairs[:10])
    lines.extend(["", "[Confusion matrix image](confusion_matrix.png) · [Confusion counts](confusion_matrix.csv) · "
                  "[All pairs](most_confused_pairs.csv) · [Scores by cohort](cohort_metrics.csv)", ""])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signs", type=Path, default=REPO_ROOT / "configs" / "signs_100.txt")
    parser.add_argument("--wait-seconds", type=int, default=0, help="allow training to finish first")
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("--wait-seconds cannot be negative")
    models = cfg["paths"]["models"]
    out = models / "session8"
    wait_for_files([out / Path(relative).parent / filename for _, _, relative in (*BASELINES, *ABLATIONS)
                    for filename in ("metrics.json", "test_predictions.npz")], args.wait_seconds)
    names = read_sign_list(args.signs)
    original = read_sign_list(REPO_ROOT / "configs" / "signs_50.txt")
    if len(names) <= len(original) or names[:len(original)] != original:
        raise ValueError("the expanded label order differs from the original 50")
    features = cfg["paths"]["processed"] / "features"
    old_manifest = features / "aslc_50.csv"
    manifest = features / f"aslc_{len(names)}.csv"
    mp_manifest = out / "mediapipe_crops" / manifest.name
    old, full, media = map(read_split_table, (old_manifest, manifest, mp_manifest))
    verify_split(full, names)
    if [identity(row) for row in full] != [identity(row) for row in media]:
        raise ValueError("the MediaPipe ablation changed the expanded clip cohort")
    test = [row for row in full if row["split"] == "test"]
    old_test = [row for row in old if row["split"] == "test"]
    truth = np.array([int(row["label"]) for row in test])
    matched = truth < len(original)
    if [identity(row) for row, same in zip(test, matched, strict=True) if same] != list(map(identity, old_test)):
        raise ValueError("the original held-out clips changed position, label, or signer")
    counts = {split: (sum(row["split"] == split for row in full),
                      len({row["signer"] for row in full if row["split"] == split})) for split in SPLITS}
    test_counts = {"all": len(test), "same_original_clips": len(old_test), "50_class_original": len(old_test),
                   "added_clips": int((~matched).sum())}

    metadata, metrics = {}, {}
    for key, _, relative in (*BASELINES, *ABLATIONS):
        checkpoint = out / relative
        info = read_run(checkpoint, mp_manifest if key == "no_yolo" else manifest, names)
        if any((info["split_sizes"][split], info["signer_counts"][split]) != counts[split] for split in SPLITS):
            raise ValueError(f"split counts differ in {key}")
        metadata[key] = info
        all_scores, guesses, top5 = checked_predictions(checkpoint.with_name("test_predictions.npz"), info, truth, len(names))
        metrics[key] = {"all": all_scores, "same_original_clips": subset_scores(truth[matched], top5[matched]),
                        "added_clips": subset_scores(truth[~matched], top5[~matched])}
        if key == "torch_transfer":
            matrix = confusion_matrix(truth, guesses, labels=np.arange(len(names)))
        print(f"{key}: {all_scores['top1_accuracy']:.2%} top-1 on {len(test)} clips", flush=True)

    for key, _, relative in BASELINES:
        original_run = read_run(models / relative, old_manifest, original)
        original_predictions = models / "session6" / "predictions" / f"{key}.npz"
        scores, _, _ = checked_predictions(original_predictions, original_run, truth[matched], len(original))
        metrics[key]["50_class_original"] = scores

    main_model = metadata["torch_transfer"]
    for key, _, _ in ABLATIONS:
        info = metadata[key]
        expected = None if key == "no_islr" else main_model["pretrained"]["sha256"]
        if (any(info[field] != main_model[field] for field in ("settings", "architecture", "seed")) or
                info["crop_features"] != (key != "no_crops") or (info["pretrained"] or {}).get("sha256") != expected):
            raise ValueError(f"{key} differs from the controlled ablation settings")
    write_confusion(out, matrix, names, title=f"PyTorch Graph Transformer with ISLR on {len(names)} signs")
    write_report(out, names, original, test_counts, counts, metrics, confusion_pairs(matrix, names))
    print(f"Saved {out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
