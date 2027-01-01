import numpy as np
import pytest

pytest.importorskip("matplotlib")

from openfs_ja.visualization import (  # noqa: E402
    render_frame,
    render_sequence,
    save_animation,
    stabilize,
)


def hand(t=3, seed=0):
    return np.random.default_rng(seed).normal(scale=0.2, size=(t, 21, 3)).astype(np.float32)


def test_stabilize_undoes_per_frame_scale():
    still = np.repeat(hand(1), 9, axis=0)
    scale = np.array([1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0])[:, None, None]
    trajectory = np.zeros((9, 2), dtype=np.float32)
    out, path = stabilize(still * scale, trajectory)
    assert np.allclose(out[:, 0], 0)
    # the frame blown up 3x comes back to the size of the others (up to the 5-frame median)
    np.testing.assert_allclose(out[[0, -1]], out[[1, -2]], atol=1e-5)
    assert np.ptp(out[0, :, :2], axis=0).max() == pytest.approx(1, abs=1e-4)
    assert path is not None and path.shape == (9, 2)
    assert stabilize(still)[1] is None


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
