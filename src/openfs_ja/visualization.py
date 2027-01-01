"""Rendering of landmark sequences. Kept separate from generation; needs ``openfs-ja[viz]``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

BONES = [(0, 1), (1, 2), (2, 3), (3, 4)]
BONES += [(0, 5), (5, 6), (6, 7), (7, 8)]
BONES += [(0, 9), (9, 10), (10, 11), (11, 12)]
BONES += [(0, 13), (13, 14), (14, 15), (15, 16)]
BONES += [(0, 17), (17, 18), (18, 19), (19, 20)]

FINGER_COLORS = [  # thumb, index, middle, ring, pinky
    (1.0, 140 / 255, 0.0),
    (128 / 255, 0.0, 128 / 255),
    (1.0, 215 / 255, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
]
_CJK_FONTS = [
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "IPAexGothic",
    "IPAGothic",
    "TakaoGothic",
    "Hiragino Sans",
    "Yu Gothic",
    "MS Gothic",
]


def normalize_bone_length(
    landmarks: np.ndarray, length_0_9: float = 0.5, length_5_17: float = 0.4, eps: float = 1e-8
) -> np.ndarray:
    """Display helper (from the upstream demo): root-centre and rescale each frame so the
    wrist-middle-MCP and index-pinky-MCP distances are constant. Input/Output ``(T, 21, 3)``."""
    out = landmarks - landmarks[:, 0:1, :]
    out = out * (length_0_9 / (np.linalg.norm(out[:, 0] - out[:, 9], axis=-1) + eps))[:, None, None]
    out = (
        out * (length_5_17 / (np.linalg.norm(out[:, 5] - out[:, 17], axis=-1) + eps))[:, None, None]
    )
    return out


def _cjk_font() -> str | None:
    from matplotlib import font_manager

    for name in _CJK_FONTS:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    return None


def render_frame(
    landmarks: np.ndarray, label: str | None = None, size: int = 256, limit: float = 0.8
) -> np.ndarray:
    """Draw one hand (``(21, 2+)`` array, y pointing down) and return an ``(size, size, 3)`` uint8
    RGB image. ``label`` is drawn if a CJK-capable font is available (or the text is ASCII)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    xy = np.asarray(landmarks)[:, :2]
    fig, ax = plt.subplots(figsize=(1, 1), dpi=size)
    fig.subplots_adjust(0, 0, 1, 1)
    for f, color in enumerate(FINGER_COLORS):
        for i, j in BONES[f * 4 : f * 4 + 4]:
            ax.plot(xy[[i, j], 0], xy[[i, j], 1], c=color, linewidth=2)
        tips = [BONES[f * 4 + b][1] for b in range(4)]
        ax.scatter(xy[tips, 0], xy[tips, 1], c=[color], s=8, edgecolors="k", linewidths=0.3)
    ax.scatter(xy[0, 0], xy[0, 1], c="k", s=10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(limit, -limit)
    if label:
        font = _cjk_font()
        if font or label.isascii():
            kwargs = {"fontfamily": font} if font else {}
            ax.text(0.03, 0.03, label, transform=ax.transAxes, fontsize=14, **kwargs)  # ty: ignore[invalid-argument-type]
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()  # ty: ignore[missing-attribute]
    plt.close(fig)
    return image


def render_sequence(
    landmarks: np.ndarray,
    labels: list[str] | None = None,
    size: int = 256,
    trajectory: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Render every frame of ``(T, 21, 3)`` landmarks. ``labels`` gives one string per frame,
    ``trajectory`` ``(T, 2)`` moves the hand (``Motion.trajectory``)."""
    if labels is not None and len(labels) != len(landmarks):
        raise ValueError("labels must have one entry per frame")
    limit = 0.8
    if trajectory is not None:
        if len(trajectory) != len(landmarks):
            raise ValueError("trajectory must have one entry per frame")
        landmarks = np.array(landmarks, dtype=np.float32)
        landmarks[..., :2] += np.asarray(trajectory)[:, None, :]
        limit = max(limit, float(np.abs(landmarks[..., :2]).max()) + 0.05)
    return [
        render_frame(landmarks[t], None if labels is None else labels[t], size, limit)
        for t in range(len(landmarks))
    ]


def save_animation(
    landmarks: np.ndarray,
    path: str | Path,
    fps: float = 15.0,
    labels: list[str] | None = None,
    size: int = 256,
    trajectory: np.ndarray | None = None,
) -> Path:
    """Write a GIF (``.gif``) or MP4 (``.mp4``, needs ffmpeg) of the sequence."""
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = render_sequence(landmarks, labels, size, trajectory)
    if path.suffix.lower() == ".gif":
        imageio.mimsave(path, frames, duration=1000 / fps, loop=0)  # ty: ignore[no-matching-overload]
    else:
        imageio.mimsave(path, frames, fps=fps)  # ty: ignore[no-matching-overload]
    return path
