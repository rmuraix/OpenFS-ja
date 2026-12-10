"""Frame-wise letter-conditioned pose denoiser (x0-prediction Transformer encoder)."""

from __future__ import annotations

import torch
from torch import nn

from .masks import get_batch_attention_mask, get_local_attention_mask
from .positional import positional_encoding_from_idx


class EncoderTransformer(nn.Module):
    """Predicts clean poses ``x0`` from noised poses, per-frame letter labels and frame indices.

    Parameter names are identical to the upstream OpenFS ``EncoderTransformer`` so that
    upstream checkpoints load unchanged.

    Args:
        char_size: Padding id of the label embedding; also the embedding table size minus one.
            Equals ``len(vocab) + 1`` (see ``Tokenizer.pad_id``).
        pose_dim: Flattened pose size per frame (``21 joints * 3``).
        attention_window: If set, each layer attends only to frames at most this many positions
            away (and to the time token), so an output frame depends on labels and poses within
            ``num_layers * attention_window`` frames. ``None`` is full attention (upstream).
            Adds no parameters.
    """

    def __init__(
        self,
        char_size: int,
        pose_dim: int = 21 * 3,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        attention_window: int | None = None,
    ) -> None:
        super().__init__()
        if attention_window is not None and attention_window < 1:
            raise ValueError("attention_window must be a positive integer or None")
        self.attention_window = attention_window
        self.char_size = char_size
        self.pose_dim = pose_dim
        self.d_model = d_model

        self.time_embedding = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )
        self.pose_embedding = nn.Linear(pose_dim, d_model // 2)
        self.char_embedding = nn.Embedding(char_size + 1, d_model // 2, padding_idx=char_size)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.encoder_head = nn.Linear(d_model, pose_dim)

    def forward(
        self,
        timesteps: torch.Tensor,
        poses_noised: torch.Tensor,
        frame_label: torch.Tensor,
        frame_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            timesteps: ``(B,)`` diffusion step per sample.
            poses_noised: ``(B, L, J, D)`` with ``J * D == pose_dim``.
            frame_label: ``(B, L)`` letter ids; ``char_size`` marks padding.
            frame_idx: ``(B, L)`` frame indices used for positional encoding.

        Returns:
            ``{"output": (B, L, J, D), "encoded_features": (B, L + 1, d_model)}``.
        """
        B, L, J, D = poses_noised.shape
        device = poses_noised.device

        poses_noised = poses_noised.reshape(B, L, J * D)
        time_emb = self.time_embedding(
            positional_encoding_from_idx(timesteps.reshape(B, 1), self.d_model, device=device)
        )
        frame_idx_enc = positional_encoding_from_idx(frame_idx, self.d_model, device=device)
        src = torch.cat(
            [self.pose_embedding(poses_noised), self.char_embedding(frame_label)], dim=2
        )
        src = src + frame_idx_enc
        src = torch.cat([time_emb, src], dim=1)  # prepend the time token

        pad_mask = get_batch_attention_mask(frame_label, self.char_size)
        pad_mask = torch.cat([torch.zeros(B, 1, device=device), pad_mask], dim=1)
        attn_mask = None
        if self.attention_window is not None:
            attn_mask = get_local_attention_mask(L, self.attention_window, device=device)
        encoded = self.encoder(src, mask=attn_mask, src_key_padding_mask=pad_mask)
        x0_pred = self.encoder_head(encoded)[:, 1:].reshape(B, L, J, D)
        return {"output": x0_pred, "encoded_features": encoded}
