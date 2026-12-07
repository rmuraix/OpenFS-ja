"""Metrics: Levenshtein accuracy and recognizer-based scoring of generated motion."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

from .data.collate import POSE_PAD
from .data.transforms import normalize_torch
from .models import Diffusion, EncoderTransformer
from .tokenizer import Tokenizer


def _levenshtein_ops(s: Sequence, t: Sequence, costs=(1, 1, 1)) -> tuple[int, int, int, int]:
    """Return ``(H, D, S, I)`` after upstream's alignment (deletions/insertions swapped at the
    end, as in ``asl-iter-attn``'s ``lev.py``)."""
    rows, cols = len(s) + 1, len(t) + 1
    d_cost, i_cost, s_cost = costs
    dist = [[0] * cols for _ in range(rows)]
    for r in range(1, rows):
        dist[r][0] = r * d_cost
    for c in range(1, cols):
        dist[0][c] = c * i_cost
    for c in range(1, cols):
        for r in range(1, rows):
            cost = 0 if s[r - 1] == t[c - 1] else s_cost
            dist[r][c] = min(
                dist[r - 1][c] + d_cost, dist[r][c - 1] + i_cost, dist[r - 1][c - 1] + cost
            )
    r, c = rows - 1, cols - 1
    h = d = sub = ins = 0
    while r != 0 or c != 0:
        if r == 0:
            ins, c = ins + c, 0
        elif c == 0:
            d, r = d + r, 0
        elif dist[r][c] == dist[r - 1][c] + d_cost:
            d, r = d + 1, r - 1
        elif dist[r][c] == dist[r][c - 1] + i_cost:
            ins, c = ins + 1, c - 1
        elif dist[r][c] == dist[r - 1][c - 1] + s_cost:
            sub, r, c = sub + 1, r - 1, c - 1
        else:
            h, r, c = h + 1, r - 1, c - 1
    return h, ins, sub, d  # swap D and I (upstream convention)


def compute_acc(
    preds: Sequence[str], labels: Sequence[str], costs=(7, 7, 10)
) -> tuple[float, int, int, int, int]:
    """Letter accuracy in percent ``100 * (N - D - S - I) / N`` with HTK costs.

    Returns ``(acc, D, S, I, N)``; identical to upstream ``compute_acc``.
    """
    if len(preds) != len(labels):
        raise ValueError("# predictions not equal to # labels")
    n = d = s = i = 0
    for pred, label in zip(preds, labels, strict=True):
        _, di, si, ii = _levenshtein_ops(pred, label, costs)
        n, d, s, i = n + len(label), d + di, s + si, i + ii
    if n == 0:
        raise ZeroDivisionError("Empty labels")
    return 100 * (n - d - s - i) / n, d, s, i, n


@torch.no_grad()
def recognition_accuracy(
    model: EncoderTransformer,
    diffusion: Diffusion,
    recognizer,
    batches: Iterable[dict],
    tokenizer: Tokenizer,
    device: torch.device | str,
    max_len: int = 32,
    seed: int = 0,
) -> dict[str, float]:
    """Upstream's generation metric: a recognizer reads generated (and real) motion; returns the
    accuracy of both. Batches come from ``collate_motion``. Requires a trained recognizer."""
    model.eval()
    recognizer.eval()
    gen = torch.Generator().manual_seed(seed)
    preds, preds_real, truths = [], [], []
    for batch in batches:
        poses = batch["poses"].to(device)
        frame_idx = batch["frame_idx"].to(device)
        labels = tokenizer.to_model_labels(batch["frame_label"]).to(device)
        pad = (poses == POSE_PAD).all(dim=-1).all(dim=-1)
        rlh = torch.zeros_like(frame_idx)

        def read(p, pad=pad, rlh=rlh, frame_idx=frame_idx):
            p = normalize_torch(p[..., :2], 0.5).masked_fill(pad[..., None, None], POSE_PAD)
            ids = recognizer.generate(
                p, rlh, frame_idx, max_len=max_len, bos_token_id=tokenizer.bos_id, eos_token_id=0
            )["output_ids"]
            return [tokenizer.decode(row[1:].tolist()) for row in ids]

        sampled = diffusion.sampling(model, labels, frame_idx, generator=gen, progress=False)
        preds += read(sampled)
        preds_real += read(poses)
        truths += list(batch["word"])
    return {
        "accuracy": compute_acc(preds, truths)[0],
        "accuracy_real_motion": compute_acc(preds_real, truths)[0],
    }
