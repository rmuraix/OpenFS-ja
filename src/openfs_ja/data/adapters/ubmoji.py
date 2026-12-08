"""ub-MOJI (Tokyo Polytechnic University) helpers.

Dataset: https://huggingface.co/datasets/kanglabs/ub-MOJI  (gated, non-commercial research
only, no redistribution; this repository contains none of its data). Layout used here::

    <root>/classes.csv  annotations.toml  participants.csv
    <root>/continuous/videos/{sequences,words}/<content>_<participant>_<yyyymm>_<take>.mp4

``isolated/`` clips are cut out of the ``continuous/`` videos, so never mix the two across
train/val/test splits: split by participant and use ``continuous/`` (this module) for training.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from openfs_ja.preprocessing.cache import ClipSource

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def load_class_map(root: str | Path) -> dict[str, str]:
    """``classes.csv`` -> ``{"ka": "か", ..., "long": "ー"}``."""
    with open(Path(root) / "classes.csv", encoding="utf-8", newline="") as f:
        return {row["class"]: row["hiragana"] for row in csv.DictReader(f)}


def parse_video_id(video_id: str) -> dict:
    """``kamakura_018_202310_t001`` -> content / participant / date / take."""
    content, participant, date, take = video_id.rsplit("_", 3)
    return {"content": content, "participant": participant, "date": date, "take": take}


def build_sources(
    root: str | Path, subsets: tuple[str, ...] = ("sequences", "words")
) -> list[ClipSource]:
    """One :class:`ClipSource` per annotated continuous video that exists on disk.

    ``text`` is the kana string; ``extra["segments"]`` holds per-letter ``[char, start_s, end_s]``
    used to build frame-wise labels. ``group`` is the participant id (split on it).
    """
    root = Path(root)
    classes = load_class_map(root)
    with open(root / "annotations.toml", "rb") as f:
        annotations = tomllib.load(f)
    sources = []
    for video_id, entry in annotations.items():
        path = next(
            (
                root / "continuous" / "videos" / sub / f"{video_id}.mp4"
                for sub in subsets
                if (root / "continuous" / "videos" / sub / f"{video_id}.mp4").exists()
            ),
            None,
        )
        if path is None:
            continue
        units = sorted(entry["annotations"], key=lambda a: a["segment"][0])
        unknown = [u["label"] for u in units if u["label"] not in classes]
        if unknown:
            raise ValueError(f"{video_id}: labels not in classes.csv: {unknown}")
        chars = [classes[u["label"]] for u in units]
        sources.append(
            ClipSource(
                id=video_id,
                path=str(path),
                text="".join(chars),
                group=parse_video_id(video_id)["participant"],
                extra={
                    "segments": [
                        [c, *map(float, u["segment"])] for c, u in zip(chars, units, strict=True)
                    ],
                    "fps": entry.get("fps"),
                },
            )
        )
    return sources


def load_participants(root: str | Path) -> dict[str, dict]:
    """``participants.csv`` rows keyed by participant id string (zero-padding stripped)."""
    with open(Path(root) / "participants.csv", encoding="utf-8", newline="") as f:
        return {str(int(r["participant_id"])): r for r in csv.DictReader(f)}
