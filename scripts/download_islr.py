"""Download the Google ISLR (Kaggle "asl-signs") landmark data into data/raw/islr/.

One-time setup:
  1. Sign in at kaggle.com, open https://www.kaggle.com/competitions/asl-signs/rules and
     accept the rules (downloads are refused until you do).
  2. Kaggle > Settings > API > "Create New Token" downloads kaggle.json. Put it at
     %USERPROFILE%\\.kaggle\\kaggle.json (Windows) or ~/.kaggle/kaggle.json.
  3. pip install kaggle   (in the environment you run this from)

Then:
    python scripts/download_islr.py              # everything (large: tens of GB unzipped)
    python scripts/download_islr.py --csv-only   # just train.csv + the sign map (small)

The archive is extracted next to itself and then deleted unless --keep-zip is given.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.config import load_config  # noqa: E402
from asl.datasets.islr import COMPETITION  # noqa: E402


def kaggle(*args: str) -> None:
    exe = shutil.which("kaggle")
    if exe is None:
        sys.exit("The `kaggle` command was not found. Run:  pip install kaggle")
    cmd = [exe, "competitions", "download", "-c", COMPETITION, *args]
    print("+", " ".join(cmd))
    if subprocess.run(cmd).returncode != 0:
        sys.exit(
            "Kaggle download failed. Check that kaggle.json is in place and that you accepted "
            f"the rules at https://www.kaggle.com/competitions/{COMPETITION}/rules"
        )


def unzip_all(folder: Path, keep: bool) -> None:
    for z in folder.glob("*.zip"):
        print(f"extracting {z.name} ...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(folder)
        if not keep:
            z.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-only", action="store_true", help="only train.csv and sign_to_prediction_index_map.json")
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    root = cfg["paths"]["raw"] / cfg["datasets"]["islr"]
    root.mkdir(parents=True, exist_ok=True)

    if args.csv_only:
        for f in ("train.csv", "sign_to_prediction_index_map.json"):
            kaggle("-f", f, "-p", str(root))
    else:
        kaggle("-p", str(root))
    unzip_all(root, args.keep_zip)

    n_parquet = sum(1 for _ in (root / "train_landmark_files").rglob("*.parquet")) if not args.csv_only else 0
    print(f"Done: {root}  (train.csv: {(root / 'train.csv').exists()}, parquet files: {n_parquet})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
