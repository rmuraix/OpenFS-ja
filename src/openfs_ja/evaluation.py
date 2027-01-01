"""Metrics: Levenshtein accuracy and recognizer-based scoring of generated motion."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from .data.collate import POSE_PAD
from .data.transforms import append_trajectory
from .models import Diffusion, EncoderTransformer
from .tokenizer import Tokenizer

if TYPE_CHECKING:
    from .recognition import Recognizer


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


def letter_accuracy_ci(
    preds: Sequence[str],
    truths: Sequence[str],
    groups: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Letter accuracy with a bootstrap confidence interval: ``(acc, low, high)`` in percent.

    Resamples clips, or whole ``groups`` (e.g. signers) when given. Clips of one signer are
    correlated, so the group-level interval is the honest one when generalising to new signers.
    """
    counts = np.array([compute_acc([p], [t])[1:] for p, t in zip(preds, truths, strict=True)])
    # columns: deletions, substitutions, insertions, reference length
    if groups is None:
        units = [[i] for i in range(len(counts))]
    else:
        by_group: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            by_group.setdefault(g, []).append(i)
        units = list(by_group.values())
    totals = np.array([counts[u].sum(axis=0) for u in units])

    def acc(sel: np.ndarray) -> float:
        d, s, i, n = sel.sum(axis=0)
        return float(100 * (n - d - s - i) / n)

    rng = np.random.default_rng(seed)
    boots = [acc(totals[rng.integers(0, len(totals), len(totals))]) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [50 * (1 - level), 50 * (1 + level)])
    return acc(totals), float(lo), float(hi)


@torch.no_grad()
def recognition_predictions(
    model: EncoderTransformer,
    diffusion: Diffusion,
    recognizer: Recognizer,
    batches: Iterable[dict],
    tokenizer: Tokenizer,
    device: torch.device | str,
    seed: int = 0,
) -> dict[str, list[str]]:
    """What a recognizer reads from generated and from real motion, per clip.

    Batches come from ``collate_motion``; the generator is conditioned on the real frame
    labels (letter timing). Returns ``{"truth", "generated", "real"}`` string lists.
    """
    model.eval()
    recognizer.eval()
    gen = torch.Generator().manual_seed(seed)
    out: dict[str, list[str]] = {"truth": [], "generated": [], "real": []}
    for batch in batches:
        poses = batch["poses"].to(device)
        frame_idx = batch["frame_idx"].to(device)
        labels = tokenizer.to_model_labels(batch["frame_label"]).to(device)
        sampled = diffusion.sampling(
            model,
            labels,
            frame_idx,
            njoints=poses.shape[2],
            pose_dim=poses.shape[3],
            generator=gen,
            progress=False,
        )
        pad = (poses == POSE_PAD).all(dim=-1).all(dim=-1)
        sampled = sampled.masked_fill(pad[..., None, None], POSE_PAD)
        out["generated"] += recognizer.read(sampled, frame_idx, tokenizer)
        out["real"] += recognizer.read(poses, frame_idx, tokenizer)
        out["truth"] += list(batch["word"])
    return out


def recognition_accuracy(*args, **kwargs) -> dict[str, float]:
    """Upstream's generation metric: letter accuracy of a recognizer reading generated and real
    motion. Same arguments as :func:`recognition_predictions`."""
    out = recognition_predictions(*args, **kwargs)
    return {
        "accuracy": compute_acc(out["generated"], out["truth"])[0],
        "accuracy_real_motion": compute_acc(out["real"], out["truth"])[0],
    }


@torch.no_grad()
def text_only_predictions(
    pipeline,
    recognizer: Recognizer,
    words: Sequence[str],
    seed: int = 0,
    batch_size: int = 32,
) -> list[str]:
    """Generate each word from text alone (default letter timing, no real motion involved) and
    let the recognizer read it. ``pipeline`` is a :class:`~openfs_ja.FingerspellingPipeline`."""
    from .data.collate import FRAME_IDX_PAD, pad_sequences

    device = next(recognizer.parameters()).device
    preds: list[str] = []
    for start in range(0, len(words), batch_size):
        chunk = words[start : start + batch_size]
        motions = []
        for k, w in enumerate(chunk):
            motion = pipeline(w, seed=seed + start + k)
            poses = motion.landmarks.astype("float32")
            if motion.trajectory is not None:  # already mirrored: the model is right-handed
                poses = append_trajectory(poses, motion.trajectory, is_left=False)
            motions.append(poses)
        poses = pad_sequences(motions, POSE_PAD).to(device)
        idx = pad_sequences([np.arange(len(m)) for m in motions], FRAME_IDX_PAD).to(device)
        preds += recognizer.read(poses, idx, pipeline.tokenizer)
    return preds


def make_recognizer_evaluator(
    recognizer: Recognizer, tokenizer: Tokenizer, device: torch.device | str
):
    """Adapt :func:`recognition_accuracy` to ``Trainer(evaluator=...)``, so the generator's best
    checkpoint is the one a recognizer reads best rather than the one with the lowest loss."""

    def evaluator(model, diffusion, loader):
        return recognition_accuracy(model, diffusion, recognizer, loader, tokenizer, device)

    return evaluator
