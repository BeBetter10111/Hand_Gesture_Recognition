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
