"""Adapter over a :class:`~openfs_ja.preprocessing.LandmarkCache` (lazy, per-clip files)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from openfs_ja.data.transforms import hand_trajectory
from openfs_ja.preprocessing.cache import LandmarkCache
from openfs_ja.preprocessing.landmarks import LEFT
from openfs_ja.preprocessing.transforms import fill_missing
from openfs_ja.tokenizer import Tokenizer

from .base import MotionSample


def _resample_to_fps(
    poses: np.ndarray, timestamps_ms: np.ndarray, fps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate ``(T, J, D)`` poses onto a uniform ``fps`` grid starting at the
    first timestamp. Returns the new poses and their timestamps."""
    t = np.asarray(timestamps_ms, dtype=np.float64)
    if len(t) < 2:
        return poses, t
    n = int((t[-1] - t[0]) * fps / 1000 + 1e-6) + 1
    grid = t[0] + np.arange(n) * (1000 / fps)
    hi = np.clip(np.searchsorted(t, grid, side="right"), 1, len(t) - 1)
    lo = hi - 1
    w = np.clip((grid - t[lo]) / (t[hi] - t[lo]), 0, 1)[:, None, None]
    return poses[lo] * (1 - w) + poses[hi] * w, grid


class CachedLandmarkAdapter:
    """Reads raw landmarks from the cache; fills gaps; decides which hand was used.

    Args:
        split: keep only manifest records with this ``split`` (``None`` keeps all).
        landmark: ``"image"`` (what upstream trained on) or ``"world"``.
        min_detected_ratio: clips with fewer detected frames are dropped.
        max_gap: clips with an interior gap longer than this many frames are dropped (needs a
            cache written with ``max_gap_len``; older caches fail at read time).
        tokenizer: enables frame labels from manifest ``segments`` (e.g. ub-MOJI annotations).
        hand: ``"auto"`` uses the majority detected handedness, or force ``"left"``/``"right"``.
        mirrored_input: MediaPipe labels assume a mirrored (selfie) image. For un-mirrored
            camera footage keep ``False`` so labels are swapped.
        target_fps: resample every clip to this frame rate at load time (after gap filling, so
            ``max_gap`` stays in source frames). ``None`` keeps the source frame rate.
        aspect: width / height of the source footage (ub-MOJI: 1920x1080), needed for the hand
            trajectory, which is only computed from ``"image"`` landmarks.
    """

    def __init__(
        self,
        root: str | Path,
        split: str | None = None,
        landmark: str = "image",
        min_detected_ratio: float = 0.5,
        max_gap: int | None = None,
        hand: str = "auto",
        mirrored_input: bool = False,
        tokenizer: Tokenizer | None = None,
        target_fps: float | None = None,
        aspect: float = 16 / 9,
    ) -> None:
        if landmark not in ("image", "world"):
            raise ValueError("landmark must be 'image' or 'world'")
        if hand not in ("auto", "left", "right"):
            raise ValueError("hand must be 'auto', 'left' or 'right'")
        if target_fps is not None and target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.target_fps, self.aspect = target_fps, aspect
        self.cache = LandmarkCache(root)
        self.landmark, self.max_gap = landmark, max_gap
        self.hand, self.mirrored_input = hand, mirrored_input
        self.tokenizer = tokenizer
        self.records = [
            r
            for r in self.cache.records()
            if (split is None or r.get("split") == split)
            and 0 < r["detected_ratio"]
            and r["detected_ratio"] >= min_detected_ratio
            and (max_gap is None or r.get("max_gap_len", 0) <= max_gap)
        ]
        # image-folder clips have frame indices instead of timestamps, so no time base
        if target_fps is not None and not all(r.get("fps") for r in self.records):
            raise ValueError("target_fps needs video timestamps; some clips have no fps")

    def __len__(self) -> int:
        return len(self.records)

    def stats(self) -> dict[str, float]:
        """Data-derived ``fps``, ``frames_per_char`` and ``blank_frames`` (medians; keys missing
        if unknown), all as seen after ``target_fps`` resampling. ``blank_frames`` is the gap
        between consecutive annotated letters."""
        out: dict[str, float] = {}
        fps = [r["fps"] for r in self.records if r.get("fps")]
        if fps:
            out["fps"] = float(self.target_fps or np.median(fps))
            dur = [
                (end - start) * (self.target_fps or r["fps"])
                for r in self.records
                if r.get("fps")
                for _, start, end in r.get("segments", [])
            ]
            if dur:
                out["frames_per_char"] = max(1, round(float(np.median(dur))))
            gaps = [
                max(0.0, start - end) * (self.target_fps or r["fps"])
                for r in self.records
                if r.get("fps")
                for (_, _, end), (_, start, _) in zip(
                    r.get("segments", []), r.get("segments", [])[1:], strict=False
                )
            ]
            if gaps:
                out["blank_frames"] = round(float(np.median(gaps)))
        return out

    @property
    def groups(self) -> list[str]:
        return [r.get("group") or r["id"] for r in self.records]

    def _is_left(self, handedness: np.ndarray) -> bool:
        if self.hand != "auto":
            return self.hand == "left"
        seen = handedness[handedness >= 0]
        label_left = np.mean(seen == LEFT) > 0.5
        return bool(label_left if self.mirrored_input else not label_left)

    def __getitem__(self, index: int) -> MotionSample:
        rec = self.records[index]
        clip = self.cache.load(rec["id"])
        lm = clip.image_landmarks if self.landmark == "image" else clip.world_landmarks
        lm, ok = fill_missing(lm, clip.detected, self.max_gap)
        if not ok:
            raise ValueError(f"clip {rec['id']} has too many missing frames")
        timestamps = clip.timestamps_ms
        if self.target_fps is not None:
            lm, timestamps = _resample_to_fps(lm, timestamps, self.target_fps)
        return MotionSample(
            poses=lm.astype(np.float32),
            text=rec["text"],
            name=rec["id"],
            is_left=self._is_left(clip.handedness),
            frame_label=self._segment_labels(rec, timestamps),
            trajectory=(
                hand_trajectory(lm[..., :2], self.aspect) if self.landmark == "image" else None
            ),
        )

    def _segment_labels(self, rec: dict, timestamps_ms: np.ndarray) -> np.ndarray | None:
        """Frame-wise labels from ``segments`` (``[char, start_s, end_s]``) in the manifest;
        frames outside every segment get 0 (blank). ``None`` if no segments / no tokenizer."""
        if self.tokenizer is None or not rec.get("segments"):
            return None
        t = timestamps_ms / 1000.0
        labels = np.zeros(len(t), dtype=np.int64)
        for char, start, end in rec["segments"]:
            labels[(t >= start) & (t < end)] = self.tokenizer.char_to_id[char]
        return labels
