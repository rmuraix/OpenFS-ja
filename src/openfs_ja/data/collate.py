"""Padding and batching of variable-length motion samples."""

from __future__ import annotations

import numpy as np
import torch

POSE_PAD = -2.0  # padded pose frames; the models derive attention masks from this value
LABEL_PAD = -100  # padded frame labels (mapped to the tokenizer's pad id before the model)
FRAME_IDX_PAD = 1024  # padded frame indices (positions are masked anyway)


def pad_sequences(seqs: list[np.ndarray], pad_value: float) -> torch.Tensor:
    """Right-pad arrays of shape ``(L_i, ...)`` to ``(B, max L, ...)``; dtype is preserved."""
    if not seqs:
        raise ValueError("cannot collate an empty batch")
    max_len = max(len(s) for s in seqs)
    ref = next((np.asarray(s) for s in seqs if len(s) > 0), None)
    if ref is None:
        raise ValueError("all sequences in the batch are empty")
    out = np.full((len(seqs), max_len, *ref.shape[1:]), pad_value, dtype=ref.dtype)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
    return torch.from_numpy(out)


def collate_motion(items: list[dict]) -> dict:
    """Collate :class:`~openfs_ja.data.MotionDataset` items.

    Returns ``poses (B,L,J,D)``, ``frame_idx (B,L)``, ``frame_label (B,L)`` (if present),
    ``lengths (B,)`` and the string fields ``word`` / ``video_name`` as lists.
    """
    batch = {
        "poses": pad_sequences([i["poses"] for i in items], POSE_PAD),
        "frame_idx": pad_sequences([i["frame_idx"] for i in items], FRAME_IDX_PAD),
        "lengths": torch.tensor([len(i["poses"]) for i in items]),
    }
    if "frame_label" in items[0]:
        batch["frame_label"] = pad_sequences([i["frame_label"] for i in items], LABEL_PAD)
    for key in ("word", "video_name"):
        if key in items[0]:
            batch[key] = [i[key] for i in items]
    return batch
