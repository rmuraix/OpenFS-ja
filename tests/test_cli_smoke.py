"""End-to-end on CPU: cache -> scripts/train.py -> FingerspellingPipeline."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hydra")

from openfs_ja import FingerspellingPipeline  # noqa: E402
from openfs_ja.preprocessing import ClipSource, HandDetection, LandmarkCache, extract_to_cache  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Fake:
    name = "fake"

    def __call__(self, frame):
        lm = np.random.default_rng(int(frame.mean())).uniform(size=(21, 3)).astype(np.float32)
        return [HandDetection(lm, lm, 1, 0.9)]

    def close(self):
        pass


@pytest.mark.parametrize("rep, dims", [("3d", 3), ("2d", 2)])
def test_train_then_generate(tmp_path, rep, dims):
    cache = LandmarkCache(tmp_path / "cache")
    sources = [
        ClipSource(f"c{i}", "x", "あい", group=f"p{i}", split="train" if i < 6 else "val")
        for i in range(8)
    ]
    for s in sources:
        s.extra["segments"] = [["あ", 0.0, 0.3], ["い", 0.3, 0.6]]
    frames = lambda _p: ((np.full((4, 4, 3), 1 + i, np.uint8), i * 100.0) for i in range(6))  # noqa: E731
    assert extract_to_cache(sources, Fake(), cache, frames)["done"] == 8

    out = tmp_path / "run"
    overrides = [
        f"data.root={cache.root}",
        f"data.representation={rep}",
        f"train.out_dir={out}",
        "train.device=cpu",
        "train.epochs=2",
        "train.batch_size=4",
        "train.eval_every=1",
        "train.num_workers=0",
        "model.generator.d_model=32",
        "model.generator.num_layers=1",
        "model.generator.dim_feedforward=64",
        "model.diffusion.T=20",
        "model.diffusion.ddim_steps=3",
    ]
    cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), *overrides]
    subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=tmp_path)
    assert (out / "best" / "model.safetensors").exists()

    pipe = FingerspellingPipeline.from_pretrained(out / "best", device="cpu")
    motion = pipe("あい", seed=0)
    assert (
        motion.landmarks.shape == (6, 21, dims)
    )  # 0.3 s letters at the measured 10 fps -> 3 frames each and np.isfinite(motion.landmarks).all()
