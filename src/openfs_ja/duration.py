"""How long each letter (and the unlabelled gap before it) lasts, for text-only generation.

A ridge regression on log durations from the letter, its neighbours and its position in the
word. Each signer's own tempo is removed before fitting, so the model holds the rhythm and the
overall speed is left to the caller (``speed``).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

DURATION_FILE = "duration.json"
_GAP_FLOOR = 1 / 15  # seconds added before the logarithm, as gaps can be zero


def _features(chars: Sequence[str], index: dict[str, int]) -> np.ndarray:
    """``(len(chars), 3 * V + 4)``; V - 1 known characters, index 0 = none / unknown."""
    n, v = len(chars), len(index) + 1
    out = np.zeros((n, 3 * v + 4))
    ids = [index.get(c, 0) for c in chars]
    for i in range(n):
        out[i, ids[i]] = 1
        out[i, v + (ids[i - 1] if i else 0)] = 1
        out[i, 2 * v + (ids[i + 1] if i + 1 < n else 0)] = 1
        repeated = i > 0 and chars[i] == chars[i - 1]
        out[i, 3 * v :] = [i == 0, i == n - 1, repeated, np.log(n)]
    return out


class DurationModel:
    def __init__(self, chars: Sequence[str], weights: np.ndarray, mean: np.ndarray) -> None:
        self.chars = list(chars)
        self.weights = np.asarray(weights, np.float64)  # (features, 2): gap, letter
        self.mean = np.asarray(mean, np.float64)
        self._index = {c: i + 1 for i, c in enumerate(self.chars)}

    @classmethod
    def fit(cls, clips: Iterable[tuple[Sequence, str]], ridge: float = 3.0) -> DurationModel:
        """``clips``: ``(segments, signer)`` with segments ``[(char, start_s, end_s), ...]``."""
        clips = [(list(s), g) for s, g in clips if s]
        if not clips:
            raise ValueError("no clips with letter segments")
        chars = sorted({c for segments, _ in clips for c, _, _ in segments})
        index = {c: i + 1 for i, c in enumerate(chars)}
        xs, ys, first, by_signer = [], [], [], defaultdict(list)
        for segments, signer in clips:
            start = np.array([s for _, s, _ in segments])
            end = np.array([e for _, _, e in segments])
            gap = np.clip(start - np.r_[start[0], end[:-1]], 0, None)
            y = np.stack([np.log(gap + _GAP_FLOOR), np.log(np.clip(end - start, _GAP_FLOOR, None))])
            by_signer[signer].append(len(ys))
            xs.append(_features([c for c, _, _ in segments], index))
            ys.append(y.T)
            first.append(np.arange(len(segments)) == 0)
        tempos = []
        for members in by_signer.values():
            gaps = np.concatenate([ys[i][1:, 0] for i in members])  # none before a first letter
            letters = np.concatenate([ys[i][:, 1] for i in members])
            tempo = np.array([gaps.mean() if len(gaps) else np.log(_GAP_FLOOR), letters.mean()])
            tempos.append(tempo)
            for i in members:
                ys[i] = ys[i] - tempo
        x, y = np.concatenate(xs), np.concatenate(ys)
        y[np.concatenate(first), 0] = 0  # no gap is predicted before the first letter
        weights = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
        return cls(chars, weights, np.mean(tempos, axis=0))

    def predict(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """``(gap_before, duration)`` in seconds for every character of ``text``."""
        out = np.exp(_features(text, self._index) @ self.weights + self.mean)
        gap = np.clip(out[:, 0] - _GAP_FLOOR, 0, None)
        gap[:1] = 0
        return gap, out[:, 1]

    def frames(self, text: str, fps: float, speed: float = 1.0) -> list[int]:
        """Durations for ``Tokenizer.frame_labels(..., blank_between=True)``: gap, letter, ...

        Rounded on the running total, so that the clip keeps its predicted length.
        """
        gap, letter = self.predict(text)
        seconds = np.stack([gap, letter], axis=1).ravel() / speed
        edges = np.round(np.cumsum(seconds) * fps).astype(int)
        return np.diff(edges, prepend=0).tolist()

    def save(self, directory: str | Path) -> None:
        state = {
            "chars": self.chars,
            "mean": self.mean.tolist(),
            "weights": self.weights.round(6).tolist(),
        }
        (Path(directory) / DURATION_FILE).write_text(
            json.dumps(state, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> DurationModel | None:
        """The model saved in ``directory``, or ``None`` if there is none."""
        path = Path(directory) / DURATION_FILE
        if not path.is_file():
            return None
        state = json.loads(path.read_text(encoding="utf-8"))
        return cls(state["chars"], state["weights"], state["mean"])
