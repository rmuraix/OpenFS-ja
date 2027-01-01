import numpy as np
import pytest

from openfs_ja.checkpoint import build_generator, save_pretrained
from openfs_ja.configuration import ModelConfig
from openfs_ja.duration import DurationModel
from openfs_ja.pipeline import FingerspellingPipeline
from openfs_ja.tokenizer import Tokenizer

TOK = Tokenizer(["$", "a", "b"])


def clips():
    """``b`` lasts twice as long as ``a``, the last letter is longer, signer 2 is slower."""
    rng = np.random.default_rng(0)
    out = []
    for signer, tempo in (("1", 1.0), ("2", 2.0)):
        for _ in range(100):
            t, segments = 0.5, []
            word = rng.choice(["a", "b"], size=3)
            for i, c in enumerate(word):
                t += 0.2 * tempo * (i > 0)
                length = (0.4 if c == "b" else 0.2) * (1.5 if i == 2 else 1.0) * tempo
                segments.append((str(c), t, t + length))
                t += length
            out.append((segments, signer))
    return out


def test_learns_letter_and_position_and_leaves_tempo_to_speed():
    model = DurationModel.fit(clips(), ridge=0.01)
    gap, letter = model.predict("aba")
    assert gap[0] == 0
    np.testing.assert_allclose(letter[1] / letter[0], 2, rtol=0.05)
    np.testing.assert_allclose(letter[2] / letter[0], 1.5, rtol=0.05)
    # the average tempo of the two signers (geometric mean)
    np.testing.assert_allclose(letter[0], 0.2 * 2**0.5, rtol=0.05)
    np.testing.assert_allclose(gap[1], 0.28, atol=0.03)
    frames = model.frames("aba", fps=100)
    assert sum(frames) == pytest.approx(100 * (gap.sum() + letter.sum()), abs=1)
    assert sum(model.frames("aba", fps=100, speed=2)) == pytest.approx(sum(frames) / 2, abs=1)


def test_pipeline_uses_the_saved_model(tmp_path):
    cfg = ModelConfig()
    cfg.generator.d_model, cfg.generator.nhead = 32, 4
    cfg.generator.num_layers, cfg.generator.dim_feedforward = 1, 64
    cfg.diffusion.T, cfg.diffusion.ddim_steps = 20, 3
    save_pretrained(tmp_path, build_generator(cfg, TOK), TOK, cfg)
    assert DurationModel.load(tmp_path) is None
    fixed = FingerspellingPipeline.from_pretrained(tmp_path, "cpu")("aba", seed=0)
    assert len(fixed.frame_labels) == 3 * cfg.preprocessing.frames_per_char

    DurationModel.fit(clips(), ridge=0.01).save(tmp_path)
    pipe = FingerspellingPipeline.from_pretrained(tmp_path, "cpu")
    motion = pipe("aba", seed=0)
    a, b = TOK.encode("ab", add_special_tokens=False)
    assert motion.frame_labels.count(b) > motion.frame_labels.count(a) / 2
    assert 0 in motion.frame_labels
    assert len(motion.landmarks) == len(motion.frame_labels)
    assert len(pipe("aba", seed=0, speed=2).frame_labels) < len(motion.frame_labels)
    assert len(pipe("aba", seed=0, frames_per_char=4).frame_labels) == 12
    with pytest.raises(ValueError, match="speed"):
        pipe("aba", speed=0)
