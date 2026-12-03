"""Export the trained 50-sign classifiers and check their CPU predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.baseline_data import (  # noqa: E402
    LANDMARK_IDS, N_CHANNELS, Clip, prepare_sequence, read_landmarks, read_split_table, source_details,
)
from asl.config import REPO_ROOT, from_repo, load_config  # noqa: E402
from asl.vocab import read_sign_list  # noqa: E402


def export_onnx(checkpoint, metadata, clips, artifact):
    import onnx
    import torch

    from asl.graph_data import GraphClips
    from asl.graph_transformer import GraphTransformer
    from asl.onnx_cpu import cpu_session

    torch.set_num_threads(metadata["settings"]["cpu_threads"])
    model = GraphTransformer(len(metadata["classes"]), **metadata["architecture"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    frames = metadata["architecture"]["max_frames"]
    dataset = GraphClips(clips, crops=metadata.get("crop_features", True), training=False, seed=metadata["seed"],
                         reference_frames=metadata["reference_frames"], max_frames=frames)
    cases = [{name: value[None] for name, value in sample.items()} for sample, _ in dataset]
    cases.append({name: np.zeros_like(value) for name, value in cases[0].items()})
    inputs = tuple(cases[0])
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():
        torch.onnx.export(model, tuple(torch.from_numpy(cases[0][key]) for key in inputs), str(artifact),
                          input_names=list(inputs), output_names=["logits"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(artifact))
    session = cpu_session(artifact, metadata["settings"]["cpu_threads"])
    with torch.inference_mode():
        expected = [model(**{name: torch.from_numpy(value) for name, value in case.items()}).numpy() for case in cases]
    actual = [session.run(["logits"], case)[0] for case in cases]
    return frames, metadata["reference_frames"], inputs, expected, actual


def export_tflite(checkpoint, metadata, clips, artifact):
    import keras
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    settings = metadata["settings"]
    tf.config.threading.set_intra_op_parallelism_threads(settings["cpu_threads"])
    tf.config.threading.set_inter_op_parallelism_threads(1)
    original = keras.models.load_model(checkpoint, compile=False)

    def clone_layer(layer):
        config = layer.get_config()
        if isinstance(layer, keras.layers.Bidirectional):
            for direction in ("layer", "backward_layer"):
                config[direction]["config"]["unroll"] = True
        return type(layer).from_config(config)

    # The fixed 32-step GRU can use built-in TFLite operators with its loop unrolled.
    model = keras.models.clone_model(original, clone_function=clone_layer)
    model.set_weights(original.get_weights())
    frames = settings["max_frames"]

    @tf.function(input_signature=[tf.TensorSpec((1, frames, N_CHANNELS), tf.float32, "sequence"),
                                  tf.TensorSpec((1, frames), tf.bool, "frame_mask")])
    def serve(sequence, frame_mask):
        return {"logits": model({"sequence": sequence, "frame_mask": frame_mask}, training=False)}

    frozen = convert_variables_to_constants_v2(serve.get_concrete_function(), lower_control_flow=False)

    @tf.function(input_signature=serve.input_signature)
    def serve_frozen(sequence, frame_mask):
        logits, = frozen(sequence, frame_mask)
        return {"logits": logits}

    saved = artifact.parent / "saved_model"
    tf.saved_model.save(tf.Module(), str(saved), signatures={"serving_default": serve_frozen},
                        options=tf.saved_model.SaveOptions(experimental_custom_gradients=False))
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved))
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    artifact.write_bytes(converter.convert())
    interpreter = tf.lite.Interpreter(model_path=str(artifact), num_threads=settings["cpu_threads"])
    run = interpreter.get_signature_runner("serving_default")
    cases = []
    for clip in clips:
        points, size = read_landmarks(clip.path)
        sequence, frame_mask = prepare_sequence(points, size, reference_frames=settings["reference_frames"],
                                                max_frames=frames)
        cases.append({"sequence": sequence[None], "frame_mask": frame_mask[None]})
    cases.append({name: np.zeros_like(value) for name, value in cases[0].items()})
    expected = [original(case, training=False).numpy() for case in cases]
    actual = [run(**case)["logits"] for case in cases]
    return frames, settings["reference_frames"], tuple(cases[0]), expected, actual


def main():
    cfg = load_config()
    models = cfg["paths"]["models"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("onnx", "tflite"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=models / "session7")
    parser.add_argument("--verify-clips", type=int, default=16)
    args = parser.parse_args()
    if args.verify_clips < 1:
        parser.error("--verify-clips must be positive")

    stem, suffix, export = (("graph_transformer", "pt", export_onnx) if args.format == "onnx"
                            else ("keras_baseline", "keras", export_tflite))
    checkpoint = args.checkpoint or models / stem / "aslc_transfer" / f"best.{suffix}"
    metadata = json.loads(checkpoint.with_name("metrics.json").read_text(encoding="utf-8"))
    names = read_sign_list(REPO_ROOT / "configs" / "signs_50.txt")
    digest = source_details(checkpoint)["sha256"]
    manifest = cfg["paths"]["processed"] / "features" / "aslc_50.csv"
    if (metadata["classes"] != names or metadata["landmark_ids"] != LANDMARK_IDS.tolist() or
            metadata["checkpoint_sha256"] != digest or metadata["data_source"]["sha256"] != source_details(manifest)["sha256"]):
        raise ValueError("checkpoint, vocabulary, landmarks or Session 3 manifest differs from training metadata")
    test_rows = sorted((row for row in read_split_table(manifest) if row["split"] == "test"),
                       key=lambda row: int(row["label"]))
    indices = np.linspace(0, len(test_rows) - 1, min(args.verify_clips, len(test_rows)), dtype=int)
    rows = [test_rows[index] for index in indices]
    clips = [Clip(from_repo(row["features_path"]), int(row["label"]), row["signer"]) for row in rows]

    args.out.mkdir(parents=True, exist_ok=True)
    filename = f"{stem}.{args.format}"
    with TemporaryDirectory(dir=args.out) as temp:
        artifact = Path(temp) / filename
        frames, reference, inputs, expected, actual = export(checkpoint, metadata, clips, artifact)
        expected, actual = np.concatenate(expected), np.concatenate(actual)
        if expected.shape != (len(clips) + 1, len(names)) or not np.isfinite(actual).all():
            raise ValueError("export did not return finite logits for the expected test cases")
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)
        if not np.array_equal(expected.argsort(axis=1)[:, -3:], actual.argsort(axis=1)[:, -3:]):
            raise ValueError("export changed a top-three prediction on a verification case")
        report = {"artifact": filename, "sha256": source_details(artifact)["sha256"], "checkpoint_sha256": digest,
                  "classes": names, "landmark_ids": LANDMARK_IDS.tolist(), "max_frames": frames,
                  "reference_frames": reference, "inputs": inputs, "test_clips": len(clips), "empty_input_tested": True,
                  "maximum_logit_error": float(np.abs(expected - actual).max()), "top3_matches": len(expected)}
        sidecar = artifact.with_suffix(".json")
        sidecar.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        artifact.replace(args.out / filename)
        sidecar.replace(args.out / sidecar.name)
    print(f"Verified {filename} on {len(clips)} test clips and an empty input. "
          f"Maximum logit error {report['maximum_logit_error']:.2g}. Top-three predictions match.", flush=True)


if __name__ == "__main__":
    main()
