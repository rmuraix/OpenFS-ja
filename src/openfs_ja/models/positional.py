"""Sinusoidal positional encodings."""

from __future__ import annotations

import math

import torch


def sinusoidal_positional_encoding(
    seq_len: int, dim: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """Standard sinusoidal encoding for positions ``0..seq_len-1``; shape ``(seq_len, dim)``."""
    pe = torch.zeros(seq_len, dim, device=device)
    position = torch.arange(0, seq_len, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def positional_encoding_from_idx(
    input_idx: torch.Tensor, dim: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """Sinusoidal encoding for explicit indices of shape ``(B, T)``; returns ``(B, T, dim)``."""
    if not torch.is_tensor(input_idx):
        input_idx = torch.tensor(input_idx, dtype=torch.float32)
    input_idx = input_idx.to(device if device is not None else input_idx.device)
    device = input_idx.device

    B, T = input_idx.shape
    pe = torch.zeros(B, T, dim, device=device)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    angles = input_idx.unsqueeze(-1) * div_term
    pe[:, :, 0::2] = torch.sin(angles)
    pe[:, :, 1::2] = torch.cos(angles)
    return pe
