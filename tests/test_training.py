import json

import numpy as np
import pytest
import torch

from openfs_ja.checkpoint import build_diffusion, build_generator, load_pretrained
from openfs_ja.configuration import ModelConfig
from openfs_ja.data import AugmentConfig, MotionDataset
from openfs_ja.data.adapters import MotionSample
from openfs_ja.evaluation import compute_acc
from openfs_ja.tokenizer import Tokenizer
from openfs_ja.training import TrainConfig, Trainer, resolve_device, seed_everything

TOK = Tokenizer(["$", "a", "b"])


class Adapter:
    def __init__(self, n=6):
        rng = np.random.default_rng(0)
        self.s = [
            MotionSample(rng.normal(size=(6 + i % 3, 21, 3)).astype(np.float32), "ab", f"c{i}")
            for i in range(n)
        ]

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        return self.s[i]


def make_cfg():
    cfg = ModelConfig()
    cfg.generator.d_model, cfg.generator.nhead = 32, 4
    cfg.generator.num_layers, cfg.generator.dim_feedforward = 1, 64
    cfg.diffusion.T = 50
    return cfg


def make_trainer(out, epochs, val=True):
    cfg = make_cfg()
    torch.manual_seed(0)
    model = build_generator(cfg, TOK)
    train = MotionDataset(Adapter(), TOK, augment=AugmentConfig(resample_prob=0.5))
    valid = MotionDataset(Adapter(3), TOK) if val else None
    tc = TrainConfig(epochs=epochs, batch_size=4, eval_every=1, out_dir=str(out), device="cpu")
    return Trainer(model, build_diffusion(cfg), TOK, cfg, train, valid, tc)


def test_cpu_training_writes_expected_files(tmp_path):
    t = make_trainer(tmp_path / "run", epochs=2)
    t.fit()
    run = tmp_path / "run"
    assert {p.name for p in run.iterdir()} == {
        "last.pt", "best", "metrics.jsonl", "train_config.json"
    }  # fmt: skip
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2] and "val_loss" in rows[0]
    model, tok, _ = load_pretrained(run / "best")
    assert tok == TOK


def test_resume_matches_uninterrupted_run(tmp_path):
    full = make_trainer(tmp_path / "full", epochs=3)
    full.fit()
    part = make_trainer(tmp_path / "part", epochs=2)
    part.fit()
    resumed = make_trainer(tmp_path / "part", epochs=3)
    resumed.fit()
    assert resumed.epoch == 3
    for (k, a), (_, b) in zip(
        full.model.state_dict().items(), resumed.model.state_dict().items(), strict=True
    ):
        assert torch.allclose(a, b, atol=1e-6), k


def test_loss_decreases_on_tiny_set(tmp_path):
    t = make_trainer(tmp_path / "r", epochs=15, val=False)
    t.cfg.learning_rate = 1e-3
    for g in t.optimizer.param_groups:
        g["lr"] = 1e-3
    t.fit()
    rows = [json.loads(x) for x in (tmp_path / "r" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["train_loss"] < rows[0]["train_loss"]
    assert (tmp_path / "r" / "best" / "model.safetensors").exists()


def test_amp_falls_back_on_cpu(tmp_path):
    cfg = make_cfg()
    tc = TrainConfig(epochs=1, amp=True, device="cpu", out_dir=str(tmp_path))
    t = Trainer(
        build_generator(cfg, TOK),
        build_diffusion(cfg),
        TOK,
        cfg,
        MotionDataset(Adapter(), TOK),
        None,
        tc,
    )
    assert not t.use_amp
    assert resolve_device("cpu").type == "cpu"


def test_seed_everything_is_reproducible():
    seed_everything(5)
    a = torch.rand(3)
    seed_everything(5)
    assert torch.equal(a, torch.rand(3))


def test_compute_acc_matches_upstream():
    from pathlib import Path

    base = torch.load(Path(__file__).parent / "baseline" / "baseline.pt")
    acc, d, s, i, n = compute_acc(["denvr", "abc"], ["denver", "abd"])
    assert torch.tensor([acc, d, s, i, n], dtype=torch.float64).allclose(base["acc"])
    with pytest.raises(ValueError):
        compute_acc(["a"], [])
