"""Download ASL Citizen — only the parts you need — straight out of the 46 GB zip.

Uses HTTP range requests, so nothing else of the archive is downloaded:

    # 1) the split CSVs + license (~4 MB) — needed by select_signs.py
    python scripts/download_asl_citizen.py --splits-only

    # 2) all clips of the chosen signs (50 signs ~= 1,500 clips ~= 0.9 GB)
    python scripts/download_asl_citizen.py --signs configs/signs_50.txt

    # a small sample for the MediaPipe pilot: 6 train clips per sign
    python scripts/download_asl_citizen.py --signs configs/signs_50.txt --split train --per-sign 6

Re-running is safe: finished files are skipped, so an interrupted download just continues.
License: Microsoft Research License (non-commercial research; do not redistribute the data).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.config import REPO_ROOT, load_config  # noqa: E402
from asl.datasets import asl_citizen  # noqa: E402
from asl.vocab import read_sign_list  # noqa: E402


def pick_clips(df: pd.DataFrame, per_sign: int, seed: int) -> pd.DataFrame:
    """Up to `per_sign` clips per gloss, preferring different signers."""
    picked = []
    for _, g in df.groupby("gloss"):
        g = g.sample(frac=1.0, random_state=seed).drop_duplicates("signer")  # one clip per signer first
        picked.append(g.head(per_sign))
    return pd.concat(picked) if picked else df.head(0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits-only", action="store_true", help="only fetch the split CSVs and license")
    ap.add_argument("--signs", type=Path, help="sign list (e.g. configs/signs_50.txt)")
    ap.add_argument("--mapping", type=Path, default=REPO_ROOT / "configs" / "sign_mapping.csv")
    ap.add_argument("--split", choices=asl_citizen.SPLITS, nargs="*", help="limit to these splits (default: all)")
    ap.add_argument("--per-sign", type=int, default=0, help="at most N clips per sign (0 = all)")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    ap.add_argument("--url", default=asl_citizen.URL)
    args = ap.parse_args()

    cfg = load_config()
    root = cfg["paths"]["raw"] / cfg["datasets"]["asl_citizen"]

    print(f"Fetching split CSVs into {root} ...")
    asl_citizen.download_splits(root, args.url)
    if args.splits_only:
        print("Done (splits only).")
        return 0
    if not args.signs:
        ap.error("--signs is required unless --splits-only is given")

    signs = read_sign_list(args.signs)
    mapping = pd.read_csv(args.mapping).dropna(subset=["aslc_gloss"]).set_index("islr_sign")["aslc_gloss"]
    unknown = [s for s in signs if s not in mapping.index]
    if unknown:
        sys.exit(f"Signs without an ASL Citizen gloss in {args.mapping}: {unknown}")
    glosses = set(mapping[signs])

    df = asl_citizen.load_splits(root)
    df = df[df["gloss"].isin(glosses)]
    if args.split:
        df = df[df["split"].isin(args.split)]
    if args.per_sign:
        df = pick_clips(df, args.per_sign, cfg["seed"])

    est_gb = len(df) * 0.6 / 1000
    print(f"{len(signs)} signs -> {len(df)} clips (~{est_gb:.1f} GB). Downloading with {args.workers} workers ...")
    done, failed = asl_citizen.download_videos(root, df["video"].tolist(), args.url, args.workers)
    print(f"OK: {done} clips in {root / 'videos'}")
    if failed:
        print(f"{len(failed)} failed (re-run to retry):", *failed[:10], sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
