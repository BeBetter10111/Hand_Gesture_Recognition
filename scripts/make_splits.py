"""Write the train/val/test tables every later session reads, all split by signer.

    python scripts/make_splits.py --signs configs/signs_50.txt

Writes to data/processed/splits/:
    aslc_<N>.csv   ASL Citizen clips of the N signs, official signer-independent splits
    islr_all.csv   (if ISLR is downloaded) all 250 signs, 3 signers held out for validation
    islr_<N>.csv   (if ISLR is downloaded) the same rows restricted to the N signs

Columns: dataset, signer, sign, label, split, path   (+ gloss, video for ASL Citizen)
`path` is relative to the repo root (use asl.config.from_repo to open it).
`label` is the line index in the sign list (or the ISLR index for islr_all.csv).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.config import REPO_ROOT, from_repo, load_config, repo_relative  # noqa: E402
from asl.datasets import asl_citizen, islr  # noqa: E402
from asl.vocab import read_sign_list  # noqa: E402


def check_signer_disjoint(df: pd.DataFrame, name: str) -> None:
    per = df.groupby("signer")["split"].nunique()
    leaking = per[per > 1].index.tolist()
    if leaking:
        raise SystemExit(f"{name}: signers in more than one split: {leaking}")


def summary(df: pd.DataFrame, name: str) -> None:
    t = df.groupby("split").agg(clips=("path", "size"), signers=("signer", "nunique"), signs=("sign", "nunique"))
    print(f"\n{name}\n{t.reindex(['train', 'val', 'test']).dropna().astype(int).to_string()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signs", type=Path, default=REPO_ROOT / "configs" / "signs_50.txt")
    ap.add_argument("--mapping", type=Path, default=REPO_ROOT / "configs" / "sign_mapping.csv")
    ap.add_argument("--islr-val-signers", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config()
    raw, out = cfg["paths"]["raw"], cfg["paths"]["processed"] / cfg["datasets"]["splits"]
    out.mkdir(parents=True, exist_ok=True)

    signs = read_sign_list(args.signs)
    n = len(signs)
    label = {s: i for i, s in enumerate(signs)}
    mapping = pd.read_csv(args.mapping).dropna(subset=["aslc_gloss"])
    gloss_to_sign = dict(zip(mapping["aslc_gloss"], mapping["islr_sign"]))

    # --- ASL Citizen ---------------------------------------------------------
    a = asl_citizen.load_splits(raw / cfg["datasets"]["asl_citizen"])
    a["sign"] = a["gloss"].map(gloss_to_sign)
    a = a[a["sign"].isin(label)].copy()
    missing = sorted(set(signs) - set(a["sign"]))
    if missing:
        raise SystemExit(f"signs with no ASL Citizen clips: {missing}")
    a["label"] = a["sign"].map(label)
    a["dataset"] = "asl_citizen"
    a["path"] = a["path"].map(repo_relative)
    check_signer_disjoint(a, "asl_citizen")
    a = a[["dataset", "signer", "sign", "label", "split", "path", "gloss", "video"]]
    a.to_csv(out / f"aslc_{n}.csv", index=False)
    summary(a, f"aslc_{n}.csv")
    on_disk = a["path"].map(lambda p: from_repo(p).exists()).mean()
    print(f"videos already downloaded: {on_disk:.0%}")

    # --- Google ISLR (optional) ---------------------------------------------
    islr_root = raw / cfg["datasets"]["islr"]
    if (islr_root / "train.csv").exists():
        i = islr.load_train_csv(islr_root)
        i["split"] = islr.signer_split(i, args.islr_val_signers, cfg["seed"])
        vocab_idx = {s: k for k, s in enumerate(islr.load_vocab())}
        i["label"] = i["sign"].map(vocab_idx)
        i["dataset"] = "islr"
        i["path"] = i["path"].map(repo_relative)
        check_signer_disjoint(i, "islr")
        cols = ["dataset", "signer", "sign", "label", "split", "path"]
        i[cols].to_csv(out / "islr_all.csv", index=False)
        summary(i, "islr_all.csv")
        sub = i[i["sign"].isin(label)].copy()
        sub["label"] = sub["sign"].map(label)
        sub[cols].to_csv(out / f"islr_{n}.csv", index=False)
        summary(sub, f"islr_{n}.csv")
    else:
        print(f"\n(ISLR not found at {islr_root} — skipped; run scripts/download_islr.py first)")

    print(f"\nWritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
