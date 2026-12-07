"""Coordinate transforms and missing-data handling for raw landmarks."""

from __future__ import annotations

import numpy as np


def fill_missing(landmarks: np.ndarray, detected: np.ndarray, max_gap: int | None = None):
    """Fill undetected frames of ``(T, J, D)`` landmarks.

    Interior gaps are linearly interpolated; leading/trailing gaps copy the nearest detected
    frame. Returns ``(filled, ok)``; ``ok`` is False if nothing was detected or an interior gap
    is longer than ``max_gap`` frames (such clips should be dropped).
    """
    detected = np.asarray(detected, bool)
    if not detected.any():
        return landmarks, False
    idx = np.flatnonzero(detected)
    if max_gap is not None:
        gaps = np.diff(idx) - 1
        if len(gaps) and gaps.max() > max_gap:
            return landmarks, False
    t = np.arange(len(landmarks))
    flat = landmarks.reshape(len(landmarks), -1)
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(t, idx, flat[idx, c])  # edges clamp to nearest detection
    return out.reshape(landmarks.shape).astype(landmarks.dtype), True


def to_pixel_coords(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Image-normalised landmarks -> pixels (z scaled like x, as in MediaPipe)."""
    scale = np.array([width, height, width], dtype=landmarks.dtype)
    return landmarks * scale


def mirror_x(landmarks: np.ndarray, center: float = 0.5) -> np.ndarray:
    """Mirror horizontally about ``center`` (0.5 for image-normalised x)."""
    out = landmarks.copy()
    out[..., 0] = 2 * center - out[..., 0]
    return out
