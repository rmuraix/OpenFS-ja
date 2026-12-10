import subprocess
import sys

import numpy as np
import pytest
import torch

from openfs_ja import FingerspellingPipeline, ModelConfig, Tokenizer
from openfs_ja.checkpoint import (
    build_generator,
    convert_legacy_checkpoint,
    load_pretrained,
    save_pretrained,
)


def tiny_config():
    cfg = ModelConfig()
    cfg.generator.d_model, cfg.generator.nhead = 32, 4
    cfg.generator.num_layers, cfg.generator.dim_feedforward = 2, 64
    cfg.diffusion.ddim_steps = 3
    return cfg


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    tok, cfg = Tokenizer(["$", *"あいう"], normalizer="japanese"), tiny_config()
    torch.manual_seed(0)
    save_pretrained(d, build_generator(cfg, tok), tok, cfg)
    return d


def test_files_layout(saved):
    names = {p.name for p in saved.iterdir()}
    assert {
        "config.json",
        "model.safetensors",
        "tokenizer_config.json",
        "vocabulary.json",
        "README.md",
    } <= names


def test_roundtrip_weights(saved):
    model, tok, cfg = load_pretrained(saved)
    assert tok.chars == ["$", "あ", "い", "う"] and cfg == tiny_config()
    assert not model.training


def test_pipeline_output_and_seed(saved):
    pipe = FingerspellingPipeline.from_pretrained(saved, device="cpu")
    a = pipe("あい", seed=1, frames_per_char=3)
    b = pipe("アイ", seed=1, frames_per_char=3)  # katakana normalised to the same text
    c = pipe("あい", seed=2, frames_per_char=3)
    assert a.landmarks.shape == (6, 21, 3) and a.landmarks.dtype == np.float32
    assert a.frame_labels == [1, 1, 1, 2, 2, 2]
    assert np.abs(a.landmarks[..., :2]).max() <= 0.5 + 1e-5
    np.testing.assert_array_equal(a.landmarks, b.landmarks)
    assert not np.allclose(a.landmarks, c.landmarks)
    assert pipe("あ", frames_per_char=[2], ddim_steps=2).landmarks.shape[0] == 2
    assert pipe("う").seed >= 0


def test_pipeline_validation(saved):
    pipe = FingerspellingPipeline.from_pretrained(saved, device="cpu")
    for bad in ["", "  ", "x", "あ$"]:
        with pytest.raises(ValueError):
            pipe(bad)
    with pytest.raises(ValueError, match="max_chars"):
        pipe("あい", max_chars=1)
    with pytest.raises(ValueError, match="frames"):
        pipe("あ", frames_per_char=2000)
    with pytest.raises(ValueError, match="ddim_steps"):
        pipe("あ", ddim_steps=0)
    with pytest.raises(ValueError):
        pipe("あい", frames_per_char=[1])


def test_missing_local_path():
    with pytest.raises(FileNotFoundError):
        FingerspellingPipeline.from_pretrained("./does-not-exist")


def test_legacy_conversion(tmp_path):
    tok, cfg = Tokenizer.english(), tiny_config()
    torch.manual_seed(0)
    model = build_generator(cfg, tok)
    torch.save(model.state_dict(), tmp_path / "best_model.pth")
    convert_legacy_checkpoint(tmp_path / "best_model.pth", tmp_path / "out", tok, cfg)
    loaded, _, _ = load_pretrained(tmp_path / "out")
    for (k, v), (k2, v2) in zip(
        model.state_dict().items(), loaded.state_dict().items(), strict=True
    ):
        assert k == k2 and torch.equal(v, v2)


def test_inference_import_needs_no_training_deps():
    code = (
        "import sys, openfs_ja.pipeline;"
        "assert not {'hydra','omegaconf','scipy'} & set(sys.modules), sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_input_type_and_seed_validation(saved):
    pipe = FingerspellingPipeline.from_pretrained(saved, device="cpu")
    with pytest.raises(TypeError):
        pipe(None)
    for bad in (2**70, -1, 1.5, True):
        with pytest.raises(ValueError, match="seed"):
            pipe("あ", seed=bad)


def test_typo_in_local_path_is_a_file_error():
    for p in ("runs/ja/best", "./x", "/nonexistent/model"):
        with pytest.raises(FileNotFoundError):
            FingerspellingPipeline.from_pretrained(p)


def test_pipeline_blank_frames(saved):
    pipe = FingerspellingPipeline.from_pretrained(saved, device="cpu")
    assert pipe.config.preprocessing.blank_frames == 0  # default: no blanks, as before
    motion = pipe("あい", seed=0, frames_per_char=2, blank_frames=1)
    assert motion.frame_labels == [0, 1, 1, 0, 2, 2] and motion.landmarks.shape[0] == 6
    assert pipe("あい", frames_per_char=[1, 2], blank_frames=1).frame_labels == [0, 1, 0, 2, 2]
    pipe.config.preprocessing.blank_frames = 2  # stored default is used when not given
    assert pipe("あ", frames_per_char=1).frame_labels == [0, 0, 1]
    assert pipe("あ", frames_per_char=1, blank_frames=0).frame_labels == [1]
    for kwargs in ({"blank_frames": -1}, {"frames_per_char": [1]}):
        with pytest.raises(ValueError):
            pipe("あい", **kwargs)
