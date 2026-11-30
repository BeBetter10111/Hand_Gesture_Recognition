import argparse
from multiprocessing import Pool

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.config import PROJECT_ROOT, load_config, resolve

NUM_LANDMARKS = 21
LM_COLS = [f"{ax}{i}" for i in range(NUM_LANDMARKS) for ax in ("x", "y", "z")]

_hands = None
_opts = None


def _init_worker(mp_cfg: dict):
    """Each worker process owns its own MediaPipe instance."""
    global _hands, _opts
    _hands = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=mp_cfg["max_num_hands"],
        model_complexity=mp_cfg["model_complexity"],
        min_detection_confidence=mp_cfg["min_detection_confidence"],
    )
    _opts = mp_cfg


def _detect(rgb):
    res = _hands.process(rgb)
    if not res.multi_hand_landmarks:
        return None
    # if several hands were returned, keep the most confident one
    best = max(range(len(res.multi_hand_landmarks)),
               key=lambda i: res.multi_handedness[i].classification[0].score)
    lm = res.multi_hand_landmarks[best].landmark
    coords = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    cls = res.multi_handedness[best].classification[0]
    return coords, cls.label, float(cls.score)


def process_image(task):
    rel_path, label = task
    meta = {"path": rel_path, "label": label}

    img = cv2.imread(str(PROJECT_ROOT / rel_path), cv2.IMREAD_COLOR)
    if img is None:
        return {**meta, "status": "unreadable"}

    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = _detect(rgb)
    padded = False

    if out is None and _opts["retry_with_padding"]:
        pad = int(round(max(h, w) * _opts["padding_fraction"]))
        big = cv2.copyMakeBorder(rgb, pad, pad, pad, pad,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
        out = _detect(big)
        if out is not None:
            coords, hand, score = out
            H, W = big.shape[:2]
            # map coordinates back to the ORIGINAL image frame
            coords[:, 0] = (coords[:, 0] * W - pad) / w
            coords[:, 1] = (coords[:, 1] * H - pad) / h
            coords[:, 2] = coords[:, 2] * (W / w)   # z is scaled like x
            out = (coords, hand, score)
            padded = True

    if out is None:
        return {**meta, "status": "no_hand"}

    coords, hand, score = out
    row = {**meta, "status": "ok", "padded": padded,
           "handedness": hand, "hand_score": score}
    row.update(zip(LM_COLS, coords.ravel().tolist()))
    return row


def find_class_dirs(raw_dir, classes):
    found = {}
    for d in sorted(raw_dir.rglob("*")):
        if d.is_dir() and d.name in classes:
            if d.name in found:
                raise SystemExit(f"Class '{d.name}' found twice:\n  {found[d.name]}\n  {d}")
            found[d.name] = d
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-per-class", type=int, default=None,
                        help="process only N images per class (quick smoke test)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config()
    classes = cfg["data"]["classes"]
    exts = {e.lower() for e in cfg["data"]["image_extensions"]}
    raw_dir = resolve(cfg["paths"]["raw_dir"])
    out_dir = resolve(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    class_dirs = find_class_dirs(raw_dir, classes)
    missing = [c for c in classes if c not in class_dirs]
    if missing:
        raise SystemExit(f"Missing class folders under {raw_dir}: {missing}\n"
                         "Did you unzip the dataset into data/raw/ ?")

    tasks = []
    for cls in classes:
        files = sorted(p for p in class_dirs[cls].iterdir()
                       if p.is_file() and p.suffix.lower() in exts)
        if args.limit_per_class:
            files = files[:args.limit_per_class]
        tasks += [(p.relative_to(PROJECT_ROOT).as_posix(), cls) for p in files]
    print(f"{len(classes)} classes, {len(tasks)} images. Extracting with {args.workers} workers...")

    with Pool(args.workers, initializer=_init_worker, initargs=(cfg["mediapipe"],)) as pool:
        results = list(tqdm(pool.imap(process_image, tasks, chunksize=64),
                            total=len(tasks), unit="img"))

    df = pd.DataFrame(results)
    ok = df[df["status"] == "ok"].copy()
    bad = df[df["status"] != "ok"][["path", "label", "status"]]

    ok = ok[["path", "label", "handedness", "hand_score", "padded"] + LM_COLS]
    ok.to_csv(out_dir / "landmarks.csv", index=False)
    bad.to_csv(out_dir / "extraction_failures.csv", index=False)

    # ---- Report ----
    print("=" * 56)
    print(f"Images processed      : {len(df)}")
    print(f"Hand detected         : {len(ok)}  ({100 * len(ok) / len(df):.1f}%)")
    print(f"  recovered by padding: {int(ok['padded'].sum())}")
    print(f"No hand / unreadable  : {len(bad)}")
    print("=" * 56)
    per_class = pd.DataFrame({
        "total": df.groupby("label").size(),
        "detected": ok.groupby("label").size(),
    }).fillna(0).astype(int)
    per_class["rate_%"] = (100 * per_class["detected"] / per_class["total"]).round(1)
    print(per_class.to_string())
    print(f"\nHandedness counts:\n{ok['handedness'].value_counts().to_string()}")
    print(f"\nSaved -> {out_dir / 'landmarks.csv'}")
    print(f"Saved -> {out_dir / 'extraction_failures.csv'}")


if __name__ == "__main__":
    main()