"""On-disk landmark cache with resumable extraction.

Layout::

    <root>/manifest.jsonl     one JSON record per finished clip
    <root>/failures.jsonl     clips that could not be processed
    <root>/clips/<id>.npz     raw ClipLandmarks arrays (plain arrays, no pickle)

A clip counts as done only once its manifest line exists, so an interrupted run is simply
re-run: finished clips are skipped, a half-written file is overwritten.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .landmarks import ClipLandmarks, LandmarkExtractor, extract_clip, read_frames

log = logging.getLogger(__name__)

_ARRAYS = ("image_landmarks", "world_landmarks", "handedness", "score", "detected", "timestamps_ms")


@dataclass
class ClipSource:
    """A clip to process. ``group`` (e.g. signer) is used for leakage-free splits."""

    id: str
    path: str
    text: str
    group: str = ""
    split: str = ""
    extra: dict = field(default_factory=dict)


class LandmarkCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        (self.root / "clips").mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.jsonl"

    def records(self) -> list[dict]:
        if not self.manifest_path.exists():
            return []
        with open(self.manifest_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def done_ids(self) -> set[str]:
        return {r["id"] for r in self.records()}

    def clip_path(self, clip_id: str) -> Path:
        if "/" in clip_id or "\\" in clip_id or clip_id.startswith("."):
            raise ValueError(f"unsafe clip id: {clip_id!r}")
        return self.root / "clips" / f"{clip_id}.npz"

    def save(self, source: ClipSource, clip: ClipLandmarks, extractor: str) -> dict:
        path = self.clip_path(source.id)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{k: getattr(clip, k) for k in _ARRAYS})
        os.replace(tmp, path)
        idx = np.flatnonzero(clip.detected)
        max_gap_len = int(np.diff(idx).max() - 1) if len(idx) > 1 else 0  # longest interior gap
        stamps = np.diff(clip.timestamps_ms)
        # only real video timestamps (ms); image folders use frame indices as stamps
        fps = float(1000 / np.median(stamps)) if len(stamps) and np.median(stamps) > 5 else None
        record = {
            "id": source.id,
            "text": source.text,
            "group": source.group,
            "split": source.split,
            "num_frames": len(clip),
            "detected_ratio": float(clip.detected.mean()),
            "extractor": extractor,
            "max_gap_len": max_gap_len,
            "fps": fps,
            **source.extra,
        }
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def load(self, clip_id: str) -> ClipLandmarks:
        with np.load(self.clip_path(clip_id), allow_pickle=False) as z:
            return ClipLandmarks(**{k: z[k] for k in _ARRAYS})

    def log_failure(self, source: ClipSource, error: str) -> None:
        with open(self.root / "failures.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": source.id, "path": source.path, "error": error}) + "\n")


def extract_to_cache(
    sources: Iterable[ClipSource],
    extractor: LandmarkExtractor,
    cache: LandmarkCache,
    frame_reader: Callable = read_frames,
    select: str = "score",
    rest_y: float | None = None,
) -> dict[str, int]:
    """Extract landmarks for every source not yet in the cache. Resumable; per-clip errors are
    recorded in ``failures.jsonl`` instead of aborting. ``select`` / ``rest_y`` choose the hand
    per frame (see :func:`extract_clip`) and are noted in each manifest record. Returns counts."""
    done = cache.done_ids()
    tag = extractor.name
    if select != "score" or rest_y is not None:
        tag += f":{select}:rest_y={rest_y}"
    counts = {"done": 0, "skipped": 0, "failed": 0}
    for src in sources:
        if src.id in done:
            counts["skipped"] += 1
            continue
        try:
            clip = extract_clip(frame_reader(src.path), extractor, select, rest_y)
            cache.save(src, clip, tag)
            counts["done"] += 1
        except Exception as e:  # noqa: BLE001 - one bad clip must not stop a long run
            log.warning("failed %s: %s", src.id, e)
            cache.log_failure(src, f"{type(e).__name__}: {e}")
            counts["failed"] += 1
    return counts
