"""MediaPipe pilot: how well does Holistic find hands / face / body on ASL Citizen clips?

Runs Holistic on clips listed in a split table and writes one row of statistics per clip
(frames, fps, duration, detection rate per part, hand movement, dominant hand).

    python scripts/pilot_mediapipe.py --table data/processed/splits/aslc_50.csv --per-sign 6 --workers 4

Clips that are not downloaded are skipped. Output:
    data/interim/pilot/pilot_stats.csv
    data/interim/landmarks/asl_citizen/<video>.parquet   (ISLR layout, reused in session 3)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Silence MediaPipe/TFLite info logs (must be set before mediapipe is imported).
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.analysis import clip_stats  # noqa: E402
from asl.config import from_repo, load_config  # noqa: E402
from asl.extract import extract_video, new_holistic  # noqa: E402
from asl.landmarks import load_islr_parquet, save_islr_parquet  # noqa: E402

_CFG: dict = {}


def _init(holistic_cfg: dict, lm_dir: str) -> None:
    _CFG.update(holistic=holistic_cfg, lm_dir=Path(lm_dir))


def _run(row: dict) -> dict:
    out_path = _CFG["lm_dir"] / (Path(row["path"]).stem + ".parquet")
    t0 = time.perf_counter()
    try:
        if out_path.exists():  # already extracted earlier: reuse it
            arr, info = load_islr_parquet(out_path), {}
        else:
            with new_holistic(_CFG["holistic"]) as h:
                arr, info = extract_video(row["path"], h)
            save_islr_parquet(arr, out_path)
    except Exception as exc:  # noqa: BLE001 - one bad clip must not stop the pilot
        return {**row, "error": str(exc)}
    return {**row, **info, **clip_stats(arr), "sec": time.perf_counter() - t0, "error": ""}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, required=True, help="split CSV from make_splits.py")
    ap.add_argument("--per-sign", type=int, default=0, help="at most N downloaded clips per sign (0 = all)")
    ap.add_argument("--workers", type=int, default=4, help="parallel processes (about your CPU core count)")
    ap.add_argument("--out", type=Path, default=None, help="stats CSV (default data/interim/pilot/pilot_stats.csv)")
    args = ap.parse_args()

    cfg = load_config()
    interim = cfg["paths"]["interim"]
    out = args.out or interim / "pilot" / "pilot_stats.csv"
    lm_dir = interim / "landmarks" / "asl_citizen"
    out.parent.mkdir(parents=True, exist_ok=True)
    lm_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.table)
    df["path"] = df["path"].map(lambda p: str(from_repo(p)))
    df = df[df["path"].map(lambda p: Path(p).exists())]
    if args.per_sign:
        df = df.groupby("sign", group_keys=False).head(args.per_sign)
    if df.empty:
        sys.exit("No downloaded clips found for this table — run download_asl_citizen.py first.")
    rows = df.to_dict("records")
    print(f"{len(rows)} clips, {df['sign'].nunique()} signs, {args.workers} workers")

    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init, initargs=(cfg["holistic"], str(lm_dir))) as pool:
        results = list(tqdm(pool.imap_unordered(_run, rows), total=len(rows), unit="clip"))
    res = pd.DataFrame(results)
    res.to_csv(out, index=False)

    ok = res[res["error"] == ""]
    print(f"\nwall time {time.perf_counter() - t0:.0f}s; errors: {len(res) - len(ok)}")
    cols = ["det_any_hand", "det_left_hand", "det_right_hand", "det_pose", "det_face"]
    print("mean detection rate:\n" + ok[cols].mean().round(3).to_string())
    print("dominant hand per clip:\n" + ok["dominant"].value_counts().to_string())
    print(f"\nSaved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
