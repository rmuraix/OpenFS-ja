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


def _smooth(x: np.ndarray) -> np.ndarray:
    """[1, 2, 1] / 4 over time."""
    padded = np.concatenate([x[:1], x, x[-1:]])
    return (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4


def stabilize(
    landmarks: np.ndarray, trajectory: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Display helper: wrist-centred ``(T, 21, 3)`` hand at a stable size, lightly smoothed over
    time, and the smoothed ``(T, 2)`` trajectory. The hand size is 1, the unit of the trajectory.

    The model's output is scaled to its bounding box in every frame, so the size is recovered from
    the bone lengths. Foreshortening only shortens bones, hence the upper quantile over bones.
    """
    hand = landmarks - landmarks[:, :1]
    bones = [hand[:, j, :2] - hand[:, i, :2] for i, j in BONES]
    lengths = np.stack([np.linalg.norm(bone, axis=-1) for bone in bones], axis=1)
    reference = np.median(lengths, axis=0) + 1e-6
    for _ in range(2):
        scale = np.percentile(lengths / reference, 75, axis=1) + 1e-6
        reference = np.median(lengths / scale[:, None], axis=0) + 1e-6
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(scale, 2, "edge"), 5)
    hand = hand / np.median(windows, axis=1)[:, None, None]
    hand = hand / np.median(np.ptp(hand[..., :2], axis=1).max(axis=1))
    return _smooth(hand), None if trajectory is None else _smooth(trajectory)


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
    landmarks = np.array(landmarks, dtype=np.float32)
    if trajectory is not None:
        if len(trajectory) != len(landmarks):
            raise ValueError("trajectory must have one entry per frame")
        landmarks[..., :2] += np.asarray(trajectory)[:, None, :]
    low, high = landmarks[..., :2].min(axis=(0, 1)), landmarks[..., :2].max(axis=(0, 1))
    landmarks[..., :2] -= (low + high) / 2
    limit = max(0.8, float((high - low).max()) / 2 + 0.1)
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
