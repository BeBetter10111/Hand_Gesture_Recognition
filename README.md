# Hand_Gesture_Recognition

ASL isolated sign recognition from video, CPU only:
YOLO hand detection → MediaPipe Holistic landmarks (Google ISLR 543-point layout) → temporal
classifiers in TensorFlow/Keras (baselines, TFLite) and PyTorch (GCN + Transformer, ONNX).
Vocabulary: 50 signs first, then 100+ (ASL Citizen, with Google ISLR for pre-training).

## Layout

```
configs/        default.yaml (paths, seed, Holistic settings); sign lists come in session 1
data/           raw/ interim/ processed/  (contents ignored by git)
notebooks/      analysis notebooks
requirements/   *.in = top-level pins, *.txt = full lock for Windows + Python 3.12
scripts/        setup_envs.ps1, check_env.py, smoke_holistic.py
src/asl/        importable package (landmarks.py = ISLR layout helpers, config.py)
tests/          pytest unit tests
```

## Setup (Windows, Python 3.12, CPU)

Install Python 3.12 from python.org, then from the repo root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_envs.ps1
```

This creates two environments and registers both as Jupyter kernels:

| Env | Used for | Key pins |
|---|---|---|
| `.venv-torch` | YOLO detection, feature extraction, PyTorch models, ONNX | torch 2.7.1, torchvision 0.22.1, ultralytics 8.3.253 |
| `.venv-tf` | Keras baselines, TFLite export | tensorflow 2.18.1, keras 3.8.0 |
| both | landmarks, data | mediapipe 0.10.21, opencv 4.11.0.86, numpy 1.26.4 |

Why these versions:
- **mediapipe 0.10.21** is the last release that has both the legacy `solutions.holistic` API
  (what Google ISLR was made with) and Python 3.12 Windows wheels. Newer releases dropped it.
  It needs numpy < 2 and protobuf < 5, which in turn fixes TF at 2.18.
- `opencv-python` (needed by ultralytics) and `opencv-contrib-python` (needed by mediapipe)
  both provide `cv2`, so they are pinned to the same version.
- PyPI's Windows torch wheels are already CPU-only; no extra index is needed.

## Smoke test

```powershell
.\.venv-torch\Scripts\Activate.ps1
python scripts\check_env.py
python -m pytest
python scripts\smoke_holistic.py --webcam 0 --max-frames 90 --overlay
python scripts\smoke_holistic.py --video path\to\clip.mp4 --overlay
```

Output goes to `data/interim/smoke/`: `<name>.parquet` in the exact ISLR format
(`frame,row_id,type,landmark_index,x,y,z`, 543 rows per frame in the order
face 468 · left_hand 21 · pose 33 · right_hand 21, NaN when a part is not detected),
the same data as `<name>.npy` `[T, 543, 3]`, and an overlay video to check by eye.

Note: frames are not mirrored, so hand labels match ISLR. Keep it that way in the live demo.

## Session 1 · Data

Run from the repo root in `.venv-torch` (any env works; nothing here needs torch or TF):

```powershell
python scripts\download_asl_citizen.py --splits-only           # 4 MB: split CSVs + license
python scripts\select_signs.py                                  # -> configs\signs_50.txt, signs_100.txt, sign_mapping.csv
python scripts\make_splits.py --signs configs\signs_50.txt      # -> data\processed\splits\aslc_50.csv
python scripts\download_asl_citizen.py --signs configs\signs_50.txt   # all 1,529 clips, ~0.9 GB
python scripts\pilot_mediapipe.py --table data\processed\splits\aslc_50.csv --per-sign 6
```
Then open `notebooks/01_data_analysis.ipynb`.

- **ASL Citizen** is one 46 GB zip; `download_asl_citizen.py` reads it with HTTP range
  requests and fetches only the files you ask for. Re-running resumes.
  License: Microsoft Research License, **non-commercial research only, no redistribution**
  of the data or anything derived from it (never commit videos or landmarks).
- **Sign choice** (`configs/sign_selection.yaml`): only signs that exist unambiguously in both
  ISLR and ASL Citizen (175 of 250). Ten look-alike signs are forced in (mom/dad,
  nose/mouth/ear, blue/green/yellow, yes/no); the rest are a seeded random pick.
  `signs_100.txt` starts with the same 50 signs in the same order, so labels never change.
- **Splits are by signer**: ASL Citizen's official splits (no signer in two splits);
  ISLR holds out 3 of its 21 signers for validation (`make_splits.py`, once ISLR is downloaded).
- **Google ISLR**: `python scripts\download_islr.py` (needs a Kaggle token and accepting the
  competition rules — see the script's header). `configs/islr_vocab.json` is its 250-sign map.

## Session 2 · Hand detection and tracking

Session 2 uses pretrained YOLOv8n weights trained to detect hands. [Bingsu/adetailer checkpoint](https://huggingface.co/Bingsu/adetailer/blob/53cc19d/hand_yolov8n.pt)

Download the checkpoint from the repo root after setting up the PyTorch environment.

```powershell
New-Item -ItemType Directory -Force models | Out-Null
curl.exe --fail --location --output models\hand_yolov8n.pt https://huggingface.co/Bingsu/adetailer/resolve/53cc19d/hand_yolov8n.pt
(Get-FileHash models\hand_yolov8n.pt -Algorithm SHA256).Hash
```

Expected SHA-256 `3991202eb69e9ddcb3b9ba80cdeb41e734ffaf844403d6c9f47d515cd88c6f29`.

```powershell
.\.venv-torch\Scripts\python.exe scripts\evaluate_hand_detection.py --per-sign 2 --stride 8
```

The sample uses every eighth frame from up to two available clips per sign from distinct
signers. Omit `--stride 8` for frame-by-frame tracking and `--per-sign 2` to use all downloaded
clips in the split table. `--split test` limits the run to the official test split. Use `--out`
to keep separate reports for different selections. `--handedness` accepts optional signer
metadata with `signer,dominant_side` columns and `left` or `right` values. Otherwise, the
evaluator takes each signer's majority vote across clips with clearly greater MediaPipe hand
motion on one side. Ties and signers without a vote have unknown dominance.

The evaluator saves results under `data/interim/hand_detection/aslc_50/`.

- `per_sign.csv` reports frame-weighted rates for any YOLO box, two or more YOLO boxes, and
  both anatomical hand tracks. It also gives MediaPipe agreement for individual hands and
  for frames where MediaPipe saw both hands. These are coverage and agreement measures.
  ASL Citizen's clip labels do not provide ground-truth hand boxes for precision or recall.
- `per_clip.csv` links videos to their track files and records dominance, missing videos and
  failures. The two role rates use frames from clips with a known or estimated dominant side.
- Each track `.npz` contains original `frame_indices`, pixel `boxes_xyxy` `[T, 2, 4]`, `confidence` and
  `detected` `[T, 2]`, in MediaPipe's `[left, right]` order for the source video orientation. A missing YOLO box
  has a false mask and NaN coordinates. MediaPipe and short motion tracks associate real YOLO
  boxes with each side. Rerunning reuses completed tracks for the same video and settings.

For ONNX Runtime CPU inference, install `onnx==1.17.0` and `onnxruntime==1.22.0` in the
PyTorch environment, then export and evaluate the same checkpoint.

```powershell
.\.venv-torch\Scripts\yolo.exe export model=models/hand_yolov8n.pt format=onnx imgsz=416 dynamic=True simplify=False device=cpu opset=17
.\.venv-torch\Scripts\python.exe scripts\evaluate_hand_detection.py --weights models\hand_yolov8n.onnx --per-sign 2 --stride 8
```

## Session 3 · Saved features

Extract all 1,529 ASL Citizen clips in the 50-sign split on CPU. Use the dynamic YOLO ONNX
export from Session 2 and its ONNX dependencies. Session 3 uses the ImageNet weights for
MobileNetV3-Small. [TorchVision model and weights](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.mobilenet_v3_small.html)

```powershell
$py = '.\.venv-torch\Scripts\python.exe'
& $py scripts\download_asl_citizen.py --signs configs\signs_50.txt
curl.exe --fail --location --output models\mobilenet_v3_small-047dcff4.pth https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth
(Get-FileHash models\mobilenet_v3_small-047dcff4.pth -Algorithm SHA256).Hash
& $py scripts\extract_features.py --export-encoder
& $py scripts\extract_features.py
```

For a faster corpus pass, `--stride 4 --detector-stride 3` saves every fourth source frame
and runs YOLO every third saved frame. MediaPipe supplies crop boxes between YOLO checks.
The archive stores `frame_indices` from the source video and `fps` at the saved cadence.

Expected checkpoint SHA-256 `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f`.
The extractor writes `data/processed/features/aslc_50.csv` with a row for each clip, including
its split, label, archive path, frame count, and extraction status. Each completed archive is
published atomically. Rerunning the same command reuses matching archives and retries missing
or failed clips. `--workers` controls CPU concurrency and `--limit` creates a smoke-test manifest.

Each archive stores `landmarks` `[T, 543, 3]` in ISLR order and `hand_features` `[T, 2, 576]`
in `[left, right]` order. The encoder pools the frozen MobileNetV3-Small backbone over padded
96×96 hand crops. `landmark_mask`, `hand_mask`, and `frame_mask` mark observed landmarks,
available crops, and frames with any usable data. A crop comes from a tracked YOLO box when
available, then from the corresponding MediaPipe hand landmarks. `crop_source` records the choice.

```python
from asl.feature_loading import FeatureDataset

train = FeatureDataset("data/processed/features/aslc_50.csv", "train", seed=42)
train.set_epoch(0)
sample = train[0]
```

The loader resamples training clips at speeds from 0.8× to 1.25× and chooses an original,
−10°, +10°, or mirrored view. It uses matching precomputed crop embeddings for each view and
keeps masks in sync. Mirroring swaps the corresponding face, pose, and hand indices. Validation
and test load the original view. [MediaPipe canonical face mesh](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/modules/face_geometry/data/canonical_face_model.obj)

For Google ISLR, run `scripts/extract_features.py --table data/processed/splits/islr_all.csv`
after the Kaggle download and split creation. ISLR supplies landmarks only, so those archives
have zero-filled crop embeddings and false hand-crop masks. The same loader handles both sources.

## Session 4 · Keras baseline

Use the TensorFlow CPU environment and the Session 3 50-sign manifest.

```powershell
$tf = '.\.venv-tf\Scripts\python.exe'
& $tf scripts\train_keras_baseline.py --experiment scratch
```

The baseline uses two temporal convolutions and a bidirectional GRU. It uses 81 landmarks
from the face, upper body, and both hands. Each point has three coordinates and an observation
flag. The loader samples the full sign at 24 reference frames, normalizes by shoulder width
when shoulders are visible, and pads to 32 frames. Speed changes, rotation, and mirroring
apply to the training split. Validation and test use the original orientation and the
24-frame reference length.
The GRU receives a mask for missing and padded frames. [Keras GRU mask](https://keras.io/api/layers/recurrent_layers/gru/)

The run selects the checkpoint with the lowest validation loss, then records accuracy and
macro-F1 on the signer-disjoint validation and test splits. Under `models/keras_baseline/`,
`comparison.csv` records the ASL Citizen results, and each run has `best.keras`, `history.csv`,
and `metrics.json` with the vocabulary and settings.

Run the transfer experiment with your extracted Google ISLR dataset.

```powershell
& $tf scripts\train_keras_baseline.py --experiment transfer --islr-root C:\path\to\asl-signs
```

The directory needs `train.csv` and `train_landmark_files/`. You can also pass the full
250-sign `islr_all.csv` split or feature manifest with `--islr-table`. With neither flag,
the runner checks the default project paths. It pretrains on 250 ISLR signs, initializes
the ASL Citizen classifier from the corresponding ISLR classes, and fine-tunes the entire
model using the original ASL Citizen splits. Kaggle requires an account and acceptance of
the competition rules to download the 56.43 GB corpus. You can extract it on a separate
drive and point `--islr-root` there. [Google ISLR data](https://www.kaggle.com/c/asl-signs/data)

If Windows Application Control blocks a TensorFlow DLL, Python 3.12 with the pinned TensorFlow
and Keras versions can run on CPU in Docker Desktop's Linux engine. The runner mounts the
input data read-only and writes results to the same `models/keras_baseline/` directory.

```powershell
.\scripts\train_keras_baseline_docker.ps1
.\scripts\train_keras_baseline_docker.ps1 -Experiment transfer -IslrRoot 'E:\datasets\asl-signs'
```

### Pretrain on Kaggle and fine-tune locally

Attach Google ISLR as a competition input to a CPU Kaggle Notebook. Make the project's
`scripts/`, `src/`, and `configs/` available to the notebook. Use Python 3.12, TensorFlow CPU
2.18.1, and Keras 3.8.0 to match the local trainer. Run from the project directory and set
`ISLR_ROOT` to the attached directory containing `train.csv` and `train_landmark_files/`.
[Kaggle notebook metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)

```bash
python scripts/train_keras_baseline.py --experiment pretrain \
  --islr-root "$ISLR_ROOT" --out /kaggle/working/keras_baseline
```

Save the notebook run and download `islr_pretrain/best.keras` and `islr_pretrain/metrics.json`
from its output. Keep the files in the same folder. The transfer command checks the checkpoint
checksum, the vocabulary order, and the landmark settings before training on the local
ASL Citizen split. [Download Kaggle notebook output](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#kaggle-kernels-output)

```powershell
.\scripts\train_keras_baseline_docker.ps1 -Experiment transfer -IslrCheckpoint '.\models\keras_baseline\islr_pretrain\best.keras'
```

## Session 5 · PyTorch graph transformer

The model uses the Session 4 landmark normalization, two spatial graph blocks over the face,
pose, and hand joints, and a temporal Transformer with a frame mask. The ASL Citizen model
combines the landmark stream with the frozen MobileNetV3 crop embeddings from Session 3. The
loader keeps speed, rotation, mirroring, and the missing-crop masks aligned across modalities.

```powershell
$py = '.\.venv-torch\Scripts\python.exe'
& $py scripts\train_graph_transformer.py --mode scratch
& $py scripts\train_graph_transformer.py --mode transfer --pretrained 'C:\path\to\islr_pretrain\best.pt'
```

For ISLR pretraining, attach `asl-signs` to a CPU Kaggle Notebook and run the trainer with
Python 3.12 and CPU PyTorch 2.7.1. Pretraining fits the landmark graph and temporal layers
with a 250-sign classifier. The transfer command checks the
checksum and vocabulary, then copies the classifier rows matching the ASL Citizen signs.

```bash
python scripts/train_graph_transformer.py --mode pretrain \
  --islr-root "$ISLR_ROOT" --out /kaggle/working/graph_transformer
```

Keep the pretraining `best.pt` and `metrics.json` in the same folder. The trainer picks
the checkpoint with the lowest validation loss and records accuracy and macro-F1 in
`models/graph_transformer/comparison.csv` alongside the matching Session 4 runs.

## Session 6 · Held-out signer evaluation

Evaluate the saved Session 4 and 5 ASL Citizen checkpoints using the original Session 3
feature manifest. The evaluator checks the saved vocabulary, feature manifest, and test
metrics for each checkpoint. It checks the training-time checkpoint hash when available.
The report compares top-1, top-5, and macro-F1 on the same unseen signers.

```powershell
$tf = '.\.venv-tf\Scripts\python.exe'
$py = '.\.venv-torch\Scripts\python.exe'
& $tf scripts\evaluate_session6.py keras
& $py scripts\evaluate_session6.py torch
```

On this workstation, start Docker Desktop and use the local `hand-gesture-session6:cpu`
image to run the evaluation if Windows Application Control blocks the native Python
environment. From the repository root, run the following PowerShell commands.

```powershell
$project = (Get-Location).Path
docker run --rm --cpus=4 --network=none --env PYTHONDONTWRITEBYTECODE=1 `
  --mount "type=bind,source=$project,target=/workspace,readonly" `
  --mount "type=bind,source=$project\models\session6,target=/workspace/models/session6" `
  --workdir /workspace hand-gesture-session6:cpu python scripts/evaluate_session6.py torch
```

This runs the trained PyTorch models on the held-out test clips. The webcam command in
the smoke test displays MediaPipe landmarks. Live sign predictions are part of Session 7.

Use the Session 5 ISLR checkpoint with its companion `metrics.json`. The ablations retain
the same learning rate, seed, and signer split as the full PyTorch transfer model. The
MediaPipe-only preparation needs the original ASL Citizen videos, the Session 3 archives,
and the frozen MobileNetV3 ONNX file. It preserves existing MediaPipe crops and rebuilds
YOLO-sourced slots from the corresponding saved Holistic landmarks and video frames.

```powershell
$pretrained = '.\models\graph_transformer\islr_imports\1ab34d2d2f81\best.pt'
& $py scripts\prepare_mediapipe_crops.py
& $py scripts\train_graph_transformer.py --mode transfer --pretrained $pretrained --no-crops --out models/session6/ablate_no_crops
& $py scripts\train_graph_transformer.py --mode transfer --pretrained $pretrained --aslc-manifest models/session6/mediapipe_crops/aslc_50.csv --out models/session6/ablate_no_yolo
& $py scripts\train_graph_transformer.py --mode scratch --learning-rate 0.00035 --out models/session6/ablate_no_islr
& $py scripts\evaluate_session6.py ablations
& $py scripts\evaluate_session6.py report
```

`models/session6/report.md` links the full model's confusion matrix and sign-pair counts.
The directory also contains `framework_comparison.csv`, `ablations.csv`, and the saved
per-clip logits used to build the report.

## Session 7 · Live webcam demo

Start Docker Desktop, then run this command from the repository root in PowerShell.

```powershell
.\scripts\live_demo_docker.ps1
```

Open [the local webcam demo](http://127.0.0.1:8765/), select **Start camera**, and allow camera
access. Keep your face, shoulders, and hands in view. Sign one word, then pause until three
predictions appear. The demo recognizes the 50 signs in `configs/signs_50.txt`. It uses hand
motion and a short pause to detect sign boundaries. Hold a steady position between signs.

The browser sends camera frames to the local container for MediaPipe, YOLO, MobileNetV3,
and ONNX Runtime inference. Frames stay on this computer and the server processes them in
memory. Use **Stop camera** to release the camera. If you started the server in the foreground,
press `Ctrl+C` in PowerShell to stop it. For a background server, run the launcher with
`-Detach` and stop it with `docker stop hand-gesture-live-8765`. `-Port` changes the host port.

The deployment files are `models/session7/graph_transformer.onnx` and
`models/session7/keras_baseline.tflite` with their JSON metadata. The demo uses the PyTorch
Graph Transformer ONNX export. The Keras Conv1D–BiGRU TFLite export uses built-in operators.
Both preserve the saved models' top three predictions on the export verification clips.

To rebuild the exports from the saved Session 4 and 5 checkpoints, build the Session 7 image
using the local Session 6 CPU image as its base, then run the two exporters. The benchmark
replays held-out signing clips and records per-stage median and P95 latency in
`models/session7/benchmark.md` and `models/session7/benchmark.json`.

```powershell
Get-Content Dockerfile.session7 -Raw | docker build -t hand-gesture-session7:cpu -
$project = (Get-Location).Path
New-Item -ItemType Directory -Force -Path "$project\models\session7" | Out-Null
$run = @('run', '--rm', '--cpus=4', '--network=none', '--env', 'CUDA_VISIBLE_DEVICES=-1',
  '--env', 'PYTHONDONTWRITEBYTECODE=1', '--env', 'OPENBLAS_NUM_THREADS=1',
  '--mount', "type=bind,source=$project,target=/workspace,readonly",
  '--mount', "type=bind,source=$project\models\session7,target=/workspace/models/session7",
  '--workdir', '/workspace', 'hand-gesture-session7:cpu', 'python')
docker @run scripts/export_session7.py onnx
docker @run scripts/export_session7.py tflite
docker @run scripts/benchmark_session7.py
```
