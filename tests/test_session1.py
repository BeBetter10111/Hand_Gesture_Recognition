import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from asl.analysis import clip_stats, dominant_hand, signer_handedness
from asl.config import from_repo, repo_relative, REPO_ROOT
from asl.datasets.islr import load_vocab, signer_split
from asl.datasets.remote_zip import HttpRangeFile
from asl.landmarks import N_LANDMARKS, PART_SLICES
from asl.vocab import match_vocabularies, normalize, read_sign_list, select_signs, write_sign_list


# --- vocabulary matching / selection --------------------------------------------------
def test_normalize():
    assert normalize("Thank-You") == "thankyou" and normalize("TV") == "tv"


def test_match_vocabularies_kinds():
    m = match_vocabularies(
        ["apple", "dog", "mom", "zebra", "TV"],
        ["APPLE", "DOG1", "DOG2", "MOTHER", "TV"],
        aliases={"mom": "MOTHER"},
    ).set_index("islr_sign")
    assert m.loc["apple", "match"] == "exact" and m.loc["apple", "aslc_gloss"] == "APPLE"
    assert m.loc["TV", "match"] == "exact"
    assert m.loc["dog", "match"] == "ambiguous" and m.loc["dog", "note"] == "DOG1 DOG2"
    assert m.loc["mom", "match"] == "alias" and m.loc["mom", "aslc_gloss"] == "MOTHER"
    assert m.loc["zebra", "match"] == "missing"


def test_exact_name_with_numbered_variant_is_ambiguous():
    # "BED" alone would match, but BED2 also exists, so we cannot know which one ISLR shows
    m = match_vocabularies(["bed"], ["BED", "BED2"])
    assert m.loc[0, "match"] == "ambiguous"


def test_bad_alias_raises():
    with pytest.raises(ValueError):
        match_vocabularies(["mom"], ["MOM2"], aliases={"mom": "MOTHER"})


def test_select_signs_nested_and_deterministic():
    cands = [f"s{i}" for i in range(30)]
    a = select_signs(cands, ["s5", "s1"], [10, 20], seed=1)
    b = select_signs(cands, ["s5", "s1"], [10, 20], seed=1)
    assert a == b
    assert a[10][:2] == ["s5", "s1"]
    assert a[20][:10] == a[10]  # superset with the same order -> labels of the first 10 unchanged
    assert len(set(a[20])) == 20


def test_select_signs_rejects_unknown_must_include():
    with pytest.raises(ValueError):
        select_signs(["a", "b"], ["c"], [2])


def test_sign_list_roundtrip(tmp_path):
    write_sign_list(["yes", "no"], tmp_path / "s.txt", header="hello\nworld")
    assert read_sign_list(tmp_path / "s.txt") == ["yes", "no"]


def test_repo_files_are_consistent():
    """The committed sign lists must be nested and use usable ISLR names."""
    vocab = load_vocab()
    assert len(vocab) == 250 and vocab[0] == "TV"
    s50 = read_sign_list(REPO_ROOT / "configs" / "signs_50.txt")
    s100 = read_sign_list(REPO_ROOT / "configs" / "signs_100.txt")
    assert len(s50) == 50 and len(s100) == 100 and s100[:50] == s50
    m = pd.read_csv(REPO_ROOT / "configs" / "sign_mapping.csv").set_index("islr_sign")
    assert m.loc[s100, "usable"].all()


# --- splits -----------------------------------------------------------------------------
def test_islr_signer_split_keeps_signers_apart():
    df = pd.DataFrame({"signer": [str(i % 21) for i in range(420)]})
    split = signer_split(df, n_val_signers=3, seed=0)
    assert set(split) == {"train", "val"}
    assert df.assign(split=split).groupby("signer")["split"].nunique().max() == 1
    assert df.loc[split == "val", "signer"].nunique() == 3


def test_repo_relative_roundtrip():
    p = REPO_ROOT / "data" / "raw" / "x.mp4"
    assert repo_relative(p) == "data/raw/x.mp4"
    assert from_repo("data/raw/x.mp4") == p


# --- remote zip reader --------------------------------------------------------------------
def test_http_range_file_reads_zip_members(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a/splits/train.csv", "x,y\n1,2\n")
        zf.writestr("a/videos/big.bin", bytes(range(256)) * 20000)  # ~5 MB -> streamed path
    data = buf.getvalue()

    def fake_init(self, url, block_size=1 << 20, retries=0, timeout=1):
        io.RawIOBase.__init__(self)
        self.url, self.block_size, self.retries, self.timeout = url, 4096, 0, 1
        self.pos, self._cache, self.size = 0, {}, len(data)

    monkeypatch.setattr(HttpRangeFile, "__init__", fake_init)
    monkeypatch.setattr(HttpRangeFile, "_fetch", lambda self, s, e: data[s:e])
    zf = zipfile.ZipFile(io.BufferedReader(HttpRangeFile("http://x"), buffer_size=1000))
    assert zf.read("a/splits/train.csv") == b"x,y\n1,2\n"
    assert zf.read("a/videos/big.bin") == bytes(range(256)) * 20000


# --- clip statistics ----------------------------------------------------------------------
def _clip(right_moves: bool, left_moves: bool, t: int = 20) -> np.ndarray:
    arr = np.full((t, N_LANDMARKS, 3), np.nan, np.float32)
    for hand, moves in (("right_hand", right_moves), ("left_hand", left_moves)):
        x = np.linspace(0.2, 0.8, t) if moves else np.full(t, 0.5)
        arr[:, PART_SLICES[hand], 0] = x[:, None]
        arr[:, PART_SLICES[hand], 1:] = 0.5
    return arr


def test_dominant_hand():
    assert dominant_hand(_clip(True, False)) == "right"
    assert dominant_hand(_clip(False, True)) == "left"
    assert dominant_hand(_clip(True, True)) == "both"
    assert dominant_hand(np.full((5, N_LANDMARKS, 3), np.nan, np.float32)) == "none"


def test_clip_stats_and_signer_vote():
    s = clip_stats(_clip(True, False))
    assert s["n_frames"] == 20 and s["det_right_hand"] == 1.0 and s["det_face"] == 0.0
    assert s["dominant"] == "right"
    assert signer_handedness(["left", "left", "right", "both"]) == "left"
    assert signer_handedness(["both", "none"]) == "unknown"
