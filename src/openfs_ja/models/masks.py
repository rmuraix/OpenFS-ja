"""Attention-mask helpers."""

from __future__ import annotations

import torch


def get_batch_attention_mask(seq: torch.Tensor, pad_value: float) -> torch.Tensor:
    """Additive key-padding mask: 0 for valid positions, ``-inf`` for padded ones.

    A position is padding when every element along the trailing dims equals ``pad_value``.
    Accepts ``(B, L)``, ``(B, L, D)`` or ``(B, L, J, D)``; returns ``(B, L)``.
    """
    if seq.dim() == 4:
        valid = (seq != pad_value).any(dim=-1).any(dim=-1)
    elif seq.dim() == 3:
        valid = (seq != pad_value).any(dim=-1)
    elif seq.dim() == 2:
        valid = seq != pad_value
    else:
        raise ValueError(f"Unsupported tensor dimension: {seq.dim()}")
    zero = torch.tensor(0.0, device=seq.device)
    neg_inf = torch.tensor(float("-inf"), device=seq.device)
    return torch.where(valid, zero, neg_inf)


def get_local_attention_mask(
    length: int, window: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """Additive ``(length + 1, length + 1)`` mask for ``length`` frames behind one time token.

    Frames see frames within ``window`` positions and the time token. The time token sees only
    itself: otherwise it would gather the whole sequence and pass it on to every frame.
    """
    pos = torch.arange(length, device=device)
    allowed = torch.zeros(length + 1, length + 1, dtype=torch.bool, device=device)
    allowed[1:, 1:] = (pos[:, None] - pos[None, :]).abs() <= window
    allowed[:, 0] = True
    mask = torch.zeros(length + 1, length + 1, device=device)
    return mask.masked_fill(~allowed, float("-inf"))
