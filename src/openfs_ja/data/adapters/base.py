"""Dataset adapter interface: the only place that knows a dataset's storage format."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class MotionSample:
    """One raw clip. ``poses`` are un-normalised landmarks ``(T, 21, 3)``."""

    poses: np.ndarray
    text: str
    name: str = ""
    is_left: bool = False
    frame_label: np.ndarray | None = None  # per-frame letter ids; None -> derived uniformly
    trajectory: np.ndarray | None = None  # (T, 2), see data.transforms.hand_trajectory


class DatasetAdapter(Protocol):
    """Anything indexable that yields :class:`MotionSample`."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> MotionSample: ...


def uniform_frame_labels(num_frames: int, char_ids: list[int]) -> np.ndarray:
    """Split ``num_frames`` evenly among the characters of a word."""
    if not char_ids:
        raise ValueError("no characters to label")
    bounds = np.linspace(0, num_frames, len(char_ids) + 1).round().astype(int)
    labels = np.empty(num_frames, dtype=np.int64)
    for k, tok in enumerate(char_ids):
        labels[bounds[k] : bounds[k + 1]] = tok
    return labels
