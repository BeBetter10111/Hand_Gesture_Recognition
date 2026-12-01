"""Choose the sign vocabularies (50, then a 100-sign superset) shared by ISLR and ASL Citizen.

Needs only the ASL Citizen split CSVs (download_asl_citizen.py --splits-only) and the ISLR
vocabulary in configs/islr_vocab.json. Writes:

    configs/sign_mapping.csv    every ISLR sign, its ASL Citizen gloss and how it matched
    configs/signs_50.txt        line order = class index
    configs/signs_100.txt       the 50 above + 50 more, same order for the first 50

    python scripts/select_signs.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl.config import REPO_ROOT, load_config  # noqa: E402
from asl.datasets import asl_citizen, islr  # noqa: E402
from asl.vocab import match_vocabularies, select_signs, write_sign_list  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", type=Path, default=REPO_ROOT / "configs" / "sign_selection.yaml")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "configs")
    args = ap.parse_args()

    cfg = load_config()
    rules = yaml.safe_load(args.rules.read_text(encoding="utf-8"))
    df = asl_citizen.load_splits(cfg["paths"]["raw"] / cfg["datasets"]["asl_citizen"])
    vocab = islr.load_vocab()

    m = match_vocabularies(vocab, sorted(df["gloss"].unique()), rules.get("aliases"))
    counts = df.groupby(["gloss", "split"]).size().unstack(fill_value=0)
    m = m.join(counts, on="aslc_gloss")
    for s in asl_citizen.SPLITS:
        m[s] = m[s].fillna(0).astype(int)
    enough = (m[list(rules["min_clips"])] >= list(rules["min_clips"].values())).all(axis=1)
    m["usable"] = m["aslc_gloss"].notna() & enough
    m.insert(1, "islr_index", range(len(m)))
    m.to_csv(args.out_dir / "sign_mapping.csv", index=False)

    usable = m.loc[m["usable"], "islr_sign"].tolist()
    lists = select_signs(usable, [str(s) for s in rules["must_include"]], rules["sizes"], rules["seed"])
    for n, signs in lists.items():
        write_sign_list(
            signs,
            args.out_dir / f"signs_{n}.txt",
            header=(
                f"{n} signs, made by scripts/select_signs.py from configs/sign_selection.yaml.\n"
                "One ISLR sign name per line; line order = class index. Do not edit by hand."
            ),
        )

    print(m["match"].value_counts().to_string(), "\n")
    print(f"usable signs (matched + enough clips): {len(usable)} of {len(vocab)}")
    for n, signs in lists.items():
        print(f"signs_{n}.txt: {', '.join(signs)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
