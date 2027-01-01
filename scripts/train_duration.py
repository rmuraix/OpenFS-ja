"""Fit the letter duration model on the training split and add it to a model directory.

python scripts/train_duration.py <cache dir with manifest.jsonl> <model dir>
"""

import argparse
import json
from pathlib import Path

import numpy as np

from openfs_ja.duration import DurationModel


def errors(model: DurationModel, clips: list) -> tuple[float, float]:
    """Mean absolute error of letter durations (ms): default tempo, and with one speed factor
    per signer (what ``speed`` can adjust)."""
    by_signer = {}
    for segments, signer in clips:
        _, predicted = model.predict("".join(c for c, _, _ in segments))
        truth = np.array([e - s for _, s, e in segments])
        by_signer.setdefault(signer, []).append((predicted, truth))
    raw, scaled = [], []
    for pairs in by_signer.values():
        p, t = (np.concatenate(x) for x in zip(*pairs, strict=True))
        raw.append(np.abs(p - t))
        scaled.append(np.abs(p * np.median(t / p) - t))
    raw_ms, scaled_ms = (1000 * float(np.concatenate(x).mean()) for x in (raw, scaled))
    return raw_ms, scaled_ms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--ridge", type=float, default=3.0)
    args = p.parse_args()
    if not args.model.is_dir():
        p.error(f"{args.model} is not a model directory")
    lines = (args.cache / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    splits = {}
    for r in map(json.loads, lines):
        if r.get("segments"):
            splits.setdefault(r["split"], []).append((r["segments"], r["group"]))
    model = DurationModel.fit(splits["train"], args.ridge)
    model.save(args.model)
    for split in ("val", "test"):
        if split in splits:
            raw, scaled = errors(model, splits[split])
            print(f"{split}: letter duration MAE {raw:.0f} ms, {scaled:.0f} ms at signer speed")


if __name__ == "__main__":
    main()
