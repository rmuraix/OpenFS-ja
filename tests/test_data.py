from pathlib import Path

import numpy as np
import pytest
import torch

from openfs_ja.data import (
    AugmentConfig,
    MotionDataset,
    assert_no_overlap,
    collate_motion,
    normalize,
    normalize_torch,
    prepare_poses,
    split_by_group,
)
from openfs_ja.data.adapters import MotionSample, uniform_frame_labels
from openfs_ja.data.collate import pad_sequences
from openfs_ja.data.transforms import _resample_axis0, resample_pose_and_label
from openfs_ja.tokenizer import Tokenizer

BASE = torch.load(Path(__file__).parent / "baseline" / "baseline.pt")


class ListAdapter:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def make_adapter(n=4, seed=0):
    rng = np.random.default_rng(seed)
    words = ["ab", "ba", "abba", "b"]
    return ListAdapter(
        [
            MotionSample(
                poses=rng.normal(size=(6 + i, 21, 3)).astype(np.float32),
                text=words[i % 4],
                name=f"clip{i}",
                is_left=bool(i % 2),
            )
            for i in range(n)
        ]
    )


TOK = Tokenizer(["$", "a", "b"])


def test_normalize_matches_upstream():
    pose = torch.randn(2, 5, 21, 3, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(normalize_torch(pose[..., :2], 0.5), BASE["normalize_torch"])
    out = torch.from_numpy(normalize(pose[0, ..., :2].numpy(), 0.5))
    torch.testing.assert_close(out, BASE["normalize_np"])


def test_prepare_poses_mirror_and_depth():
    p = np.random.default_rng(0).normal(size=(4, 21, 3)).astype(np.float32)
    right, left = prepare_poses(p, False), prepare_poses(p, True)
    np.testing.assert_allclose(left[..., 0], -right[..., 0])
    np.testing.assert_allclose(left[..., 1:], right[..., 1:])
    assert np.allclose(right[:, 9, 2], 0)
    assert right.dtype == np.float32


def test_resample_matches_scipy():
    zoom = pytest.importorskip("scipy.ndimage").zoom
    x = np.random.default_rng(1).normal(size=(10, 21, 3)).astype(np.float32)
    labels = np.repeat(np.arange(5), 2)
    for rate in (0.5, 0.73, 1.0, 1.31, 1.5):
        out_len = int(round(10 * rate))
        np.testing.assert_allclose(
            _resample_axis0(x, out_len, 1), zoom(x, (rate, 1, 1), order=1), atol=1e-5
        )
        np.testing.assert_array_equal(
            _resample_axis0(labels, out_len, 0), zoom(labels, (rate,), order=0)
        )


def test_resample_keeps_pose_label_aligned():
    x = np.zeros((8, 21, 3), np.float32)
    p, y = resample_pose_and_label(x, np.arange(8), np.random.default_rng(0))
    assert len(p) == len(y)


def test_pad_sequences_matches_upstream():
    out = pad_sequences([np.ones((2, 3)), np.ones((4, 3))], -2)
    assert torch.equal(out, BASE["pad"])
    assert out.dtype == torch.float64
    with pytest.raises(ValueError):
        pad_sequences([], 0)


def test_dataset_item_and_collate():
    ds = MotionDataset(make_adapter(), TOK)
    item = ds[0]
    assert item["poses"].shape == (6, 21, 3) and item["poses"].dtype == np.float32
    assert item["frame_label"].tolist() == [1, 1, 1, 2, 2, 2]  # uniform fallback for "ab"
    batch = collate_motion([ds[0], ds[1], ds[2]])
    assert batch["poses"].shape == (3, 8, 21, 3)
    assert batch["lengths"].tolist() == [6, 7, 8]
    assert (batch["poses"][0, 6:] == -2).all()
    assert (batch["frame_label"][0, 6:] == -100).all()
    assert (batch["frame_idx"][0, 6:] == 1024).all()
    assert batch["word"] == ["ab", "ba", "abba"]


def test_two_d_representation():
    assert MotionDataset(make_adapter(), TOK, representation="2d")[0]["poses"].shape[-1] == 2


def test_augmentation_is_seeded_and_label_aligned():
    aug = AugmentConfig(resample_prob=1.0, affine_prob=1.0, reverse_prob=0.5)
    ds = MotionDataset(make_adapter(), TOK, augment=aug)
    torch.manual_seed(3)
    a = [ds[i] for i in range(4)]
    ds2 = MotionDataset(make_adapter(), TOK, augment=aug)
    torch.manual_seed(3)
    b = [ds2[i] for i in range(4)]
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x["poses"], y["poses"])
        assert len(x["poses"]) == len(x["frame_label"])


def test_split_has_no_group_leakage():
    groups = [f"signer{i % 10}" for i in range(100)]
    splits = split_by_group(groups, seed=1)
    assert sum(len(v) for v in splits.values()) == 100
    assert_no_overlap(groups, splits)
    assert splits == split_by_group(groups, seed=1)
    bad = {"train": [0], "val": [10], "test": []}  # both signer0
    with pytest.raises(ValueError):
        assert_no_overlap(groups, bad)


def test_uniform_frame_labels():
    assert uniform_frame_labels(5, [1, 2]).tolist() == [1, 1, 2, 2, 2] or uniform_frame_labels(
        5, [1, 2]
    ).tolist() == [1, 1, 1, 2, 2]
    with pytest.raises(ValueError):
        uniform_frame_labels(5, [])


def test_chicago_adapter_reads_upstream_layout(tmp_path):
    from openfs_ja.data.adapters import ChicagoNpzAdapter

    def obj(items):
        arr = np.empty(len(items), dtype=object)
        for i, x in enumerate(items):
            arr[i] = x
        return arr

    pose = np.random.default_rng(0).normal(size=(5, 21, 3)).astype(np.float32)
    path = tmp_path / "d.npz"
    np.savez(
        path,
        vidnames=np.array(["v0", "v1", "v2"]),
        right_hand_poses=obj([{0: pose}, {}, {0: pose}]),
        left_hand_poses=obj([{}, {0: pose}, {}]),
        words=np.array(["ab", "ba", "ab"]),
        signing_hand=obj([0, 1, None]),  # clip 2 has no signing hand -> dropped
        frame_label=obj([np.array([-1, 1, 1, 2, 2]), np.array([-1, 2, 2, 1, 1]), None]),
    )
    ad = ChicagoNpzAdapter(path, tokenizer=TOK)
    assert len(ad) == 2
    assert ad[1].is_left and ad[0].poses.shape == (5, 21, 3)
    assert ad._labels_match_word(0, TOK)
    ad.words[0] = "ba"  # word now disagrees with its frame labels
    assert not ad._labels_match_word(0, TOK)
    ad.words[0] = "ab"
    assert MotionDataset(ad, TOK)[1]["frame_label"].tolist() == [-1, 2, 2, 1, 1]


def test_split_gives_every_nonzero_ratio_a_group():
    groups = [f"p{i}" for i in range(5)]
    splits = split_by_group(groups, (0.8, 0.1, 0.1), seed=0)
    assert all(len(v) >= 1 for v in splits.values())
    assert_no_overlap(groups, splits)


def test_resample_empty_is_a_clear_error():
    with pytest.raises(ValueError, match="empty"):
        resample_pose_and_label(np.zeros((0, 21, 3), np.float32), None, np.random.default_rng(0))
