import numpy as np
import pytest

pytest.importorskip("matplotlib")

from openfs_ja.visualization import (  # noqa: E402
    normalize_bone_length,
    render_frame,
    render_sequence,
    save_animation,
)


def hand(t=3, seed=0):
    return np.random.default_rng(seed).normal(scale=0.2, size=(t, 21, 3)).astype(np.float32)


def test_normalize_bone_length():
    out = normalize_bone_length(hand())
    assert np.allclose(out[:, 0], 0)
    np.testing.assert_allclose(np.linalg.norm(out[:, 5] - out[:, 17], axis=-1), 0.4, atol=1e-4)


def test_render_shapes_and_label_validation():
    img = render_frame(hand(1)[0], label="A", size=64)
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8 and img.std() > 0
    assert len(render_sequence(hand(2), size=32)) == 2
    with pytest.raises(ValueError):
        render_sequence(hand(2), labels=["a"])


def test_save_gif(tmp_path):
    pytest.importorskip("imageio")
    out = save_animation(hand(2), tmp_path / "x" / "m.gif", size=32)
    assert out.exists() and out.stat().st_size > 0
