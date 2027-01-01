"""End-to-end on CPU: cache -> scripts/train.py -> FingerspellingPipeline."""

import json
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
        ClipSource(
            f"c{i}",
            "x",
            "あい",
            group=f"p{i}",
            split="train" if i < 6 else "val" if i < 8 else "test",
        )
        for i in range(10)
    ]
    for s in sources:
        s.extra["segments"] = [["あ", 0.0, 0.3], ["い", 0.3, 0.6]]
    frames = lambda _p: ((np.full((4, 4, 3), 1 + i, np.uint8), i * 100.0) for i in range(6))  # noqa: E731
    assert extract_to_cache(sources, Fake(), cache, frames)["done"] == 10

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

    rec = tmp_path / "rec"
    small = [
        f"data.root={cache.root}",
        f"data.representation={rep}",
        "train.device=cpu",
        "train.num_workers=0",
        "train.batch_size=4",
    ]
    rec_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_recognizer.py"),
        *small,
        f"train.out_dir={rec}",
        "train.epochs=2",
        "recognizer.d_model=32",
        "recognizer.nhead=4",
        "recognizer.num_encoder_layers=1",
        "recognizer.num_decoder_layers=1",
        "recognizer.dim_feedforward=64",
    ]
    subprocess.run(rec_cmd, check=True, capture_output=True, text=True, cwd=tmp_path)
    assert (rec / "best" / "model.safetensors").exists()

    result = tmp_path / "eval.json"
    eval_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate.py"),
        f"data.root={cache.root}",
        f"data.representation={rep}",
        "device=cpu",
        "batch_size=4",
        f"recognizer={rec / 'best'}",
        f"generator={out / 'best'}",
        f"out={result}",
        "n_boot=20",
    ]
    subprocess.run(eval_cmd, check=True, capture_output=True, text=True, cwd=tmp_path)
    res = json.loads(result.read_text())
    assert set(res) == {"real", "generated", "generated_text"}
    assert res["real"]["n_clips"] == 2 and "p8" in res["real"]["per_signer"]

    pipe = FingerspellingPipeline.from_pretrained(out / "best", device="cpu")
    motion = pipe("あい", seed=0)
    # 0.3 s letters at the measured 10 fps -> 3 frames each
    assert motion.landmarks.shape == (6, 21, dims)
    assert motion.trajectory.shape == (6, 2)
    assert np.isfinite(motion.landmarks).all()
