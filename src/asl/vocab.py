"""Match the Google ISLR vocabulary to ASL Citizen glosses and pick the sign lists.

ISLR uses lowercase names ("thankyou", "mom"); ASL Citizen uses ASL-LEX glosses in upper
case, with a number when several variants of a sign exist ("BANANA1", "BANANA2" are
different ways to sign BANANA). We only keep a match when it is unambiguous:

  exact  - the ISLR name equals exactly one ASL Citizen gloss and that gloss has no numbered
           variants (so we know both datasets mean the same sign).
  alias  - a hand-checked synonym from configs/sign_selection.yaml (e.g. mom -> MOTHER).

Words with several numbered variants (dog -> DOG1..DOG4) or no counterpart are skipped,
because we cannot tell which variant ISLR's clips show.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def normalize(name: str) -> str:
    """Lowercase and drop everything except letters and digits ("Thank-You" -> "thankyou")."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def match_vocabularies(
    islr_signs: list[str], aslc_glosses: list[str], aliases: dict[str, str] | None = None
) -> pd.DataFrame:
    """Return one row per ISLR sign: islr_sign, aslc_gloss (or None), match, note."""
    aliases = aliases or {}
    gloss_set = set(aslc_glosses)
    by_base: dict[str, list[str]] = defaultdict(list)
    for g in aslc_glosses:
        by_base[re.sub(r"\d+$", "", normalize(g))].append(g)

    rows = []
    for sign in islr_signs:
        key = normalize(sign)
        cands = sorted(by_base.get(key, []))
        if sign in aliases:
            gloss = aliases[sign]
            if gloss not in gloss_set:
                raise ValueError(f"alias {sign} -> {gloss}: gloss not in ASL Citizen")
            rows.append((sign, gloss, "alias", ""))
        elif len(cands) == 1 and normalize(cands[0]) == key:
            rows.append((sign, cands[0], "exact", ""))
        elif cands:
            rows.append((sign, None, "ambiguous", " ".join(cands)))
        else:
            rows.append((sign, None, "missing", ""))
    return pd.DataFrame(rows, columns=["islr_sign", "aslc_gloss", "match", "note"])


def select_signs(
    candidates: list[str], must_include: list[str], sizes: list[int], seed: int = 42
) -> dict[int, list[str]]:
    """Pick nested sign lists, e.g. sizes=[50, 100] -> 50 signs, then a 100-sign superset.

    `must_include` signs come first (the look-alike groups), then the remaining candidates
    in one fixed seeded random order. Every larger list is the smaller list plus the next
    signs of that same order, so it is always a superset and earlier work stays valid.
    """
    missing = [s for s in must_include if s not in candidates]
    if missing:
        raise ValueError(f"must_include signs are not usable candidates: {missing}")
    if len(set(must_include)) != len(must_include):
        raise ValueError("must_include has duplicates")
    rest = sorted(set(candidates) - set(must_include))
    order = list(must_include) + list(np.random.default_rng(seed).permutation(rest))
    out = {}
    for n in sorted(sizes):
        if n > len(order):
            raise ValueError(f"asked for {n} signs but only {len(order)} candidates")
        if n < len(must_include):
            raise ValueError(f"size {n} is smaller than must_include ({len(must_include)})")
        out[n] = [str(s) for s in order[:n]]
    return out


def read_sign_list(path: str | Path) -> list[str]:
    """One sign per line; blank lines and lines starting with '#' are ignored. Line order = label index."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    signs = [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if len(set(signs)) != len(signs):
        raise ValueError(f"{path}: duplicate signs")
    return signs


def write_sign_list(signs: list[str], path: str | Path, header: str = "") -> None:
    text = "".join(f"# {h}\n" for h in header.splitlines() if h) + "\n".join(signs) + "\n"
    Path(path).write_text(text, encoding="utf-8")
