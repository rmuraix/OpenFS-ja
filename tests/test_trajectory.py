import numpy as np
import torch

from openfs_ja.checkpoint import build_generator, init_from_pretrained, save_pretrained
from openfs_ja.configuration import ModelConfig
from openfs_ja.data import MotionDataset
from openfs_ja.data.adapters import MotionSample
from openfs_ja.data.transforms import TRAJECTORY_SCALE, hand_trajectory, normalize_hand_torch
from openfs_ja.pipeline import FingerspellingPipeline
from openfs_ja.tokenizer import Tokenizer

TOK = Tokenizer(["$", "a", "b"])


def moving_hand(dx=0.1, frames=5, aspect=2.0):
    """A hand of size 0.2 (in height units) moving right by ``dx`` image widths."""
    xy = np.zeros((frames, 21, 2), np.float32) + 0.4
    xy[:, 1, 1] += 0.2
    xy[..., 0] += np.linspace(0, dx, frames)[:, None]
    return xy, aspect


def test_trajectory_is_in_hand_sizes_with_aspect_correction():
    xy, aspect = moving_hand()
    path = hand_trajectory(xy, aspect)
    np.testing.assert_allclose(path[-1] - path[0], [0.1 * aspect / 0.2, 0], atol=1e-4)
    np.testing.assert_allclose(np.median(path, axis=0), 0, atol=1e-6)


def test_dataset_appends_mirrored_trajectory():
    xy, aspect = moving_hand()
    poses = np.random.default_rng(0).uniform(size=(5, 21, 3)).astype(np.float32)
    path = hand_trajectory(xy, aspect)
    for is_left, sign in ((False, 1), (True, -1)):
        sample = MotionSample(poses, "ab", "c", is_left, trajectory=path)
        item = MotionDataset([sample], TOK, trajectory=True)[0]["poses"]
        assert item.shape == (5, 22, 3)
        np.testing.assert_allclose(item[:, 21, 0], sign * path[:, 0] * TRAJECTORY_SCALE, atol=1e-6)
        assert (item[:, 21, 2] == 0).all()


def test_renormalising_keeps_the_trajectory():
    x = torch.randn(1, 3, 22, 3)
    assert torch.equal(normalize_hand_torch(x)[:, :, 21], x[:, :, 21])


def config(trajectory):
    cfg = ModelConfig()
    cfg.generator.d_model, cfg.generator.nhead = 32, 4
    cfg.generator.num_layers, cfg.generator.dim_feedforward = 1, 64
    cfg.diffusion.T, cfg.diffusion.ddim_steps = 20, 3
    cfg.preprocessing.trajectory = trajectory
    cfg.generator.pose_dim = 63 + 3 * trajectory
    return cfg


def test_init_from_a_model_without_trajectory(tmp_path):
    source = build_generator(config(False), TOK)
    save_pretrained(tmp_path, source, TOK, config(False))
    model = build_generator(config(True), TOK)
    init_from_pretrained(model, TOK, tmp_path)
    s, t = source.state_dict(), model.state_dict()
    assert torch.equal(t["pose_embedding.weight"][:, :63], s["pose_embedding.weight"])
    assert torch.equal(t["encoder_head.weight"][:63], s["encoder_head.weight"])
    assert torch.equal(t["encoder_head.bias"][:63], s["encoder_head.bias"])


def test_pipeline_returns_the_trajectory():
    motion = FingerspellingPipeline(build_generator(config(True), TOK), TOK, config(True))(
        "ab", seed=0
    )
    assert motion.landmarks.shape == (16, 21, 3) and motion.trajectory.shape == (16, 2)
