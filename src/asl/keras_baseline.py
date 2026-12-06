"""Train, transfer and evaluate the CPU Conv1D–GRU baseline."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from asl.baseline_data import LANDMARK_IDS, N_CHANNELS, batches, save_test_predictions


def build_classifier(max_frames: int, names: list[str], *, pretrained: keras.Model | None = None,
                     source_names: list[str] | None = None) -> keras.Model:
    if pretrained is None:
        sequence = keras.Input((max_frames, N_CHANNELS), name="sequence")
        mask = keras.Input((max_frames,), dtype="bool", name="frame_mask")
        inputs = {"sequence": sequence, "frame_mask": mask}
        x = keras.layers.Conv1D(64, 5, padding="same", activation="swish")(sequence)
        x = keras.layers.LayerNormalization()(x)
        x = keras.layers.Conv1D(64, 3, padding="same", dilation_rate=2, activation="swish")(x)
        x = keras.layers.Dropout(0.2)(x)
        x = keras.layers.Bidirectional(keras.layers.GRU(48, use_cudnn=False), name="temporal_gru")(x, mask=mask)
        x = keras.layers.Dense(64, activation="swish")(x)
        features = keras.layers.Dropout(0.25, name="sign_embedding")(x)
    else:
        inputs = pretrained.input
        features = pretrained.get_layer("sign_embedding").output

    logits = keras.layers.Dense(len(names), name="logits")
    model = keras.Model(inputs, logits(features), name="conv_gru_baseline")
    if pretrained is not None:
        if source_names is None or not set(names) <= set(source_names):
            raise ValueError("pretraining vocabulary must contain every target sign")
        source_index = {name: i for i, name in enumerate(source_names)}
        columns = [source_index[name] for name in names]
        kernel, bias = pretrained.get_layer("logits").get_weights()
        logits.set_weights([kernel[:, columns], bias[columns]])
    return model


def make_dataset(clips, *, seed: int, training: bool, keep_in_memory: bool, batch_options: dict):
    cache = {} if keep_in_memory else None
    epoch = 0
    length = batch_options["max_frames"]

    def generate():
        nonlocal epoch
        rng = np.random.default_rng([seed, epoch]) if training else None
        epoch += 1
        yield from batches(clips, rng=rng, cache=cache, **batch_options)

    signature = ({"sequence": tf.TensorSpec((None, length, N_CHANNELS), tf.float32),
                  "frame_mask": tf.TensorSpec((None, length), tf.bool)}, tf.TensorSpec((None,), tf.int32))
    dataset = tf.data.Dataset.from_generator(generate, output_signature=signature)
    cardinality = math.ceil(len(clips) / batch_options["batch_size"])
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(cardinality))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)


def evaluate(model: keras.Model, dataset, n_classes: int, *, logits_batches=None) -> dict:
    @tf.function(reduce_retracing=True)
    def predict(inputs):
        logits = model(inputs, training=False)
        guesses = tf.argmax(logits, axis=-1)
        return guesses if logits_batches is None else (guesses, logits)

    labels, predictions = [], []
    for inputs, target in dataset:
        labels.append(target.numpy())
        output = predict(inputs)
        if logits_batches is not None:
            output, logits = output
            logits_batches.append(logits.numpy())
        predictions.append(output.numpy())
    truth, predicted = np.concatenate(labels), np.concatenate(predictions)
    return {"clips": len(truth), "accuracy": float(accuracy_score(truth, predicted)),
            "macro_f1": float(f1_score(truth, predicted, labels=np.arange(n_classes), average="macro", zero_division=0))}


def train(model: keras.Model, cohort: dict, names: list[str], out: Path, *, experiment: str,
          data_source: dict, settings: dict, keep_in_memory: bool, save_test_logits: bool = False) -> tuple[keras.Model, dict]:
    out.mkdir(parents=True, exist_ok=True)
    batch_options = {key: settings[key] for key in ("reference_frames", "max_frames", "batch_size")}
    datasets = {split: make_dataset(clips, seed=settings["seed"], training=split == "train",
                                   keep_in_memory=keep_in_memory, batch_options=batch_options)
                for split, clips in cohort.items()}
    model.compile(optimizer=keras.optimizers.Adam(settings["learning_rate"], clipnorm=1.0),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    checkpoint = out / "best.keras"
    callbacks = [keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", mode="min", save_best_only=True),
                 keras.callbacks.CSVLogger(out / "history.csv"),
                 keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5,
                                                   patience=4, min_lr=1e-5),
                 keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=settings["patience"],
                                               restore_best_weights=False),
                 keras.callbacks.TerminateOnNaN()]
    history = model.fit(datasets["train"], validation_data=datasets["val"], epochs=settings["epochs"],
                        callbacks=callbacks, verbose=2)
    losses = np.asarray(history.history.get("val_loss", []))
    if not np.isfinite(losses).any():
        raise RuntimeError(f"{experiment} did not produce a valid validation loss")
    best_epoch = int(np.argmin(np.where(np.isfinite(losses), losses, np.inf))) + 1
    best = keras.models.load_model(checkpoint, compile=False)
    logits_batches = [] if save_test_logits else None
    scores = {split: evaluate(best, data, len(names), logits_batches=logits_batches if split == "test" else None)
              for split, data in datasets.items() if split != "train"}
    with checkpoint.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {"experiment": experiment, "classes": names, "data_source": data_source, "settings": settings,
              "platform": platform.system(), "python": platform.python_version(),
              "tensorflow": tf.__version__, "keras": keras.__version__, "parameters": model.count_params(),
              "landmark_ids": LANDMARK_IDS.tolist(), "input_channels": N_CHANNELS,
              "checkpoint_sha256": checkpoint_hash, "best_epoch": best_epoch, "epochs_completed": len(losses),
              "split_sizes": {split: len(clips) for split, clips in cohort.items()},
              "signer_counts": {split: len({clip.signer for clip in clips}) for split, clips in cohort.items()},
              "metrics": scores}
    if save_test_logits:
        save_test_predictions(out / "test_predictions.npz", logits_batches, cohort["test"], report)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for split, score in scores.items():
        print(f"{experiment} {split}: {score['accuracy']:.2%} accuracy, {score['macro_f1']:.4f} macro-F1", flush=True)
    return best, report
