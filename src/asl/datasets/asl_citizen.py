"""ASL Citizen (Microsoft Research, 2023): 83,399 webcam clips, 2,731 signs, 52 signers.

License: Microsoft Research License — non-commercial research only, and the data or
anything derived from it must NOT be redistributed (keep it out of git).

The official splits are already signer-independent (35 train / 6 val / 11 test signers,
no overlap), so we use them as they are.

Layout after `scripts/download_asl_citizen.py`:
    data/raw/asl_citizen/splits/{train,val,test}.csv   Participant ID, Video file, Gloss, ASL-LEX Code
    data/raw/asl_citizen/videos/<id>-<GLOSS>.mp4      640x480, ~30 fps, ~2-3 s
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from asl.datasets.remote_zip import extract_member, open_remote_zip

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
ZIP_ROOT = "ASL_Citizen"
SPLITS = ("train", "val", "test")


def download_splits(root: Path, url: str = URL) -> list[Path]:
    """Fetch the three split CSVs and the license text (a few MB) into `root`."""
    zf = open_remote_zip(url)
    names = [f"splits/{s}.csv" for s in SPLITS] + ["use.txt"]
    return [extract_member(zf, f"{ZIP_ROOT}/{n}", root / n) for n in names]


def load_splits(root: Path) -> pd.DataFrame:
    """All clips with columns: signer, video, gloss, asllex_code, split, path."""
    frames = []
    for s in SPLITS:
        csv = root / "splits" / f"{s}.csv"
        if not csv.exists():
            raise FileNotFoundError(f"{csv} missing — run scripts/download_asl_citizen.py --splits-only")
        frames.append(pd.read_csv(csv).assign(split=s))
    df = pd.concat(frames, ignore_index=True).rename(
        columns={"Participant ID": "signer", "Video file": "video", "Gloss": "gloss", "ASL-LEX Code": "asllex_code"}
    )
    df["path"] = [str(root / "videos" / v) for v in df["video"]]
    return df


def download_videos(root: Path, videos: list[str], url: str = URL, workers: int = 8) -> tuple[int, list[str]]:
    """Download the given video files (names as in the CSVs). Already-complete files are skipped.

    Returns (number downloaded or already present, list of failures). Each thread opens its
    own handle on the remote zip, because `zipfile` objects are not thread-safe.
    """
    local = threading.local()

    def one(name: str) -> str:
        if not hasattr(local, "zf"):
            local.zf = open_remote_zip(url)
        extract_member(local.zf, f"{ZIP_ROOT}/videos/{name}", root / "videos" / name)
        return name

    done, failed = 0, []
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, v): v for v in videos}
        it = as_completed(futures)
        if tqdm:
            it = tqdm(it, total=len(futures), unit="clip")
        for fut in it:
            try:
                fut.result()
                done += 1
            except Exception as exc:  # noqa: BLE001 - keep going, report at the end
                failed.append(f"{futures[fut]}: {exc}")
    return done, failed
