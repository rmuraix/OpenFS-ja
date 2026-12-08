"""Group-aware train/val/test splitting that prevents leakage."""

from __future__ import annotations

import random
from collections.abc import Sequence


def split_by_group(
    groups: Sequence[str],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> dict[str, list[int]]:
    """Assign sample indices to ``train`` / ``val`` / ``test`` so that every group
    (e.g. signer or clip source) lands in exactly one split.

    Deterministic for a given ``seed`` and set of groups.
    """
    if abs(sum(ratios) - 1.0) > 1e-6 or any(r < 0 for r in ratios):
        raise ValueError("ratios must be non-negative and sum to 1")
    unique = sorted(set(groups))
    random.Random(seed).shuffle(unique)
    n = len(unique)
    n_train = round(n * ratios[0])
    n_val = round(n * ratios[1])
    counts = [n_train, n_val, n - n_train - n_val]
    for i in (1, 2):  # a non-zero ratio must not end up with an empty split
        if ratios[i] > 0 and counts[i] == 0 and counts[0] > 1:
            counts[0] -= 1
            counts[i] += 1
    owner = {}
    for k, g in enumerate(unique):
        owner[g] = "train" if k < counts[0] else "val" if k < counts[0] + counts[1] else "test"
    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for idx, g in enumerate(groups):
        splits[owner[g]].append(idx)
    return splits


def assert_no_overlap(groups: Sequence[str], splits: dict[str, list[int]]) -> None:
    """Raise ``ValueError`` if any group appears in more than one split."""
    seen: dict[str, str] = {}
    for name, indices in splits.items():
        for i in indices:
            if seen.setdefault(groups[i], name) != name:
                raise ValueError(
                    f"group {groups[i]!r} appears in both {seen[groups[i]]} and {name}"
                )
