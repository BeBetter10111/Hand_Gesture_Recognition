import numpy as np
import pytest

torch = pytest.importorskip("torch")

from asl.baseline_data import Clip
from asl.feature_store import EMBEDDING_KEYS, EMBEDDING_SIZE, SCHEMA_VERSION
from asl.graph_data import GraphClips
from asl.graph_transformer import GraphTransformer, N_NODES


def test_crop_mask_and_temporal_padding_preserve_landmark_logits():
    model = GraphTransformer(3, 4, width=16, graph_width=4, layers=1, heads=2, dropout=0).eval()
    with torch.no_grad():
        model.crop_fusion.bias.copy_(torch.arange(16) / 16)
        inputs = torch.randn(2, 4, N_NODES, 4)
        inputs[..., 3] = 1
        inputs[:, 2:, :, 3] = 0
        frames = torch.tensor([[True, True, False, False], [False, False, False, False]])
        crops = torch.randn(2, 4, 2, EMBEDDING_SIZE)
        hidden = torch.zeros(2, 4, 2, dtype=torch.bool)
        baseline = model(inputs, frames)
        inputs[:, 2:, :, :3] *= 50
        covered = model(inputs, frames, crops, hidden)
        assert torch.isfinite(baseline).all()
        torch.testing.assert_close(covered, baseline)


def test_training_crop_mask_tracks_mirrored_archive_and_frame_padding(tmp_path, monkeypatch):
    path = tmp_path / "clip.npz"
    original = np.ones((2, 2, EMBEDDING_SIZE), np.float16)
    mirrored = original[:, ::-1] * 7
    np.savez(path, schema_version=SCHEMA_VERSION, landmarks=np.full((2, 543, 3), np.nan, np.float32),
             image_size=np.array([640, 480]), hand_mask=[[True, False], [False, False]],
             **dict(zip(EMBEDDING_KEYS, (original, original, original, mirrored), strict=True)))

    class Mirror:
        def uniform(self, *_):
            return 1.0

        def integers(self, *_):
            return 3

    monkeypatch.setattr(np.random, "default_rng", lambda _: Mirror())
    dataset = GraphClips([Clip(path, 0, "signer")], crops=True, training=True, seed=42,
                         reference_frames=2, max_frames=4)
    sample, label = dataset[0]
    assert label == 0
    np.testing.assert_array_equal(sample["hand_mask"], [[False, True], [False, False], [False, False], [False, False]])
    np.testing.assert_array_equal(sample["frame_mask"], [True, False, False, False])
    np.testing.assert_array_equal(sample["hand_features"][:, :, 0], [[0, 7], [0, 0], [0, 0], [0, 0]])


def test_aslc_without_crops_keeps_landmark_precision_and_sampling(tmp_path):
    path = tmp_path / "clip.npz"
    points = np.random.default_rng(42).random((17, 543, 3), dtype=np.float32)
    embeddings = np.zeros((17, 2, EMBEDDING_SIZE), np.float16)
    np.savez(path, schema_version=SCHEMA_VERSION, landmarks=points, image_size=[640, 480],
             hand_mask=np.zeros((17, 2), bool), hand_features=embeddings)
    clips = [Clip(path, 0, "signer")]
    options = dict(training=False, seed=42, reference_frames=3, max_frames=5)
    with_crops, _ = GraphClips(clips, crops=True, **options)[0]
    without_crops, _ = GraphClips(clips, crops=False, **options)[0]
    assert set(without_crops) == {"landmarks", "frame_mask"}
    for key in without_crops:
        np.testing.assert_array_equal(without_crops[key], with_crops[key])
