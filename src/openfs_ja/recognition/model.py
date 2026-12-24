"""Single-hand recognizer: pose sequence -> letters.

Used to score generated motion; not needed for inference. Upstream's recognizer also takes both
hands and detects the signing one; ub-MOJI has a single hand, already mirrored into the
right-hand convention by :func:`~openfs_ja.data.prepare_poses`, so none of that is needed here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from openfs_ja.data.collate import POSE_PAD
from openfs_ja.data.transforms import normalize_torch
from openfs_ja.models.positional import positional_encoding_from_idx, sinusoidal_positional_encoding
from openfs_ja.tokenizer import Tokenizer


@dataclass
class RecognizerConfig:
    pose_dim: int = 63  # joints x coordinates (3d: 63, 2d: 42)
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 2048
    dropout: float = 0.1
    activation: str = "gelu"
    max_chars: int = 32  # longest word to decode


def renormalize(poses: torch.Tensor) -> torch.Tensor:
    """Per-frame xy normalisation of ``(B, L, J, D)`` poses, leaving padded frames untouched.

    Idempotent on dataset poses; needed for raw generator output (the pipeline does the same).
    """
    pad = (poses == POSE_PAD).flatten(2).all(-1)
    out = poses.clone()
    out[..., :2] = normalize_torch(poses[..., :2], 0.5)
    return out.masked_fill(pad[..., None, None], POSE_PAD)


class Recognizer(nn.Module):
    """Transformer encoder over frames, autoregressive decoder over letters.

    Token ids follow :class:`~openfs_ja.tokenizer.Tokenizer`: ``0`` EOS, ``vocab_size`` BOS,
    ``vocab_size + 1`` PAD. Padded pose frames are those equal to ``POSE_PAD`` everywhere.
    """

    def __init__(self, config: RecognizerConfig, vocab_size: int) -> None:
        super().__init__()
        self.config, self.vocab_size = config, vocab_size
        self.bos_id, self.pad_id, self.eos_id = vocab_size, vocab_size + 1, 0
        d = config.d_model
        self.pose_embedding = nn.Sequential(
            nn.Linear(config.pose_dim, d),
            nn.LayerNorm(d),
            nn.ReLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.ReLU(),
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d,
                config.nhead,
                config.dim_feedforward,
                config.dropout,
                config.activation,
                batch_first=True,
            ),
            config.num_encoder_layers,
            enable_nested_tensor=False,  # keeps the output length equal to the padded input
        )
        self.char_embedding = nn.Embedding(vocab_size + 2, d, padding_idx=self.pad_id)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d,
                config.nhead,
                config.dim_feedforward,
                config.dropout,
                config.activation,
                batch_first=True,
            ),
            config.num_decoder_layers,
        )
        self.lm_head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, vocab_size))

    def encode(self, poses: torch.Tensor, frame_idx: torch.Tensor):
        """Returns ``(memory (B, L, d), padding mask (B, L), True = padded frame)``."""
        pad = (poses == POSE_PAD).flatten(2).all(-1)
        x = self.pose_embedding(poses.flatten(2))
        x = x + positional_encoding_from_idx(frame_idx, self.config.d_model, device=x.device)
        return self.encoder(x, src_key_padding_mask=pad), pad

    def decode(self, memory: torch.Tensor, memory_pad: torch.Tensor, tokens: torch.Tensor):
        """Next-letter logits ``(B, T, vocab_size)`` for the teacher-forced ``tokens (B, T)``."""
        t = tokens.shape[1]
        x = self.char_embedding(tokens) + sinusoidal_positional_encoding(
            t, self.config.d_model, device=tokens.device
        )
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tokens.device), 1)
        out = self.decoder(
            x,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tokens == self.pad_id,
            memory_key_padding_mask=memory_pad,
        )
        return self.lm_head(out)

    def forward(self, poses: torch.Tensor, frame_idx: torch.Tensor, tokens: torch.Tensor):
        """Teacher forcing: ``tokens`` are ``[BOS, c1, ..., cn]`` (without the final EOS)."""
        memory, pad = self.encode(poses, frame_idx)
        return self.decode(memory, pad, tokens)

    @torch.no_grad()
    def generate(
        self, poses: torch.Tensor, frame_idx: torch.Tensor, max_len: int | None = None
    ) -> torch.Tensor:
        """Greedy decoding. Returns ``(B, <=max_len)`` ids; PAD follows each row's EOS."""
        memory, pad = self.encode(poses, frame_idx)
        tokens = torch.full((len(poses), 1), self.bos_id, dtype=torch.long, device=poses.device)
        done = torch.zeros(len(poses), dtype=torch.bool, device=poses.device)
        for _ in range(max_len or self.config.max_chars):
            nxt = self.decode(memory, pad, tokens)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, self.pad_id)
            tokens = torch.cat([tokens, nxt[:, None]], dim=1)
            done = done | (nxt == self.eos_id)
            if done.all():
                break
        return tokens[:, 1:]

    def read(self, poses: torch.Tensor, frame_idx: torch.Tensor, tokenizer: Tokenizer) -> list[str]:
        """Decode ``(B, L, J, D)`` poses (padded with ``POSE_PAD``) to strings."""
        ids = self.generate(renormalize(poses), frame_idx)
        return [tokenizer.decode(row.tolist()) for row in ids]


def encode_targets(tokenizer: Tokenizer, words: list[str]) -> torch.Tensor:
    """``[BOS, c1..cn, EOS]`` per word, right-padded with the tokenizer's PAD id."""
    ids = [tokenizer.encode(w) for w in words]
    out = torch.full((len(ids), max(map(len, ids))), tokenizer.pad_id, dtype=torch.long)
    for i, row in enumerate(ids):
        out[i, : len(row)] = torch.tensor(row)
    return out
