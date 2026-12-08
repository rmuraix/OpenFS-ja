"""Adapter for the upstream OpenFS ``.npz`` files (ChicagoFSWild and FSBoard)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from openfs_ja.tokenizer import Tokenizer

from .base import MotionSample


class ChicagoNpzAdapter:
    """Reads upstream ``*_proc_clean.npz`` files.

    These files hold pickled object arrays, so they are loaded with ``allow_pickle=True``:
    only open files you trust. Everything is loaded into memory (a limitation of the format).
    FSBoard files lack ``img_hw``/``signer_id``/``is_multi``; they are optional here.

    Args:
        tokenizer: if given, clips whose frame labels disagree with their word are dropped
            (upstream behaviour).
    """

    def __init__(self, path: str | Path, tokenizer: Tokenizer | None = None) -> None:
        data = np.load(path, allow_pickle=True)
        keep = [i for i, h in enumerate(data["signing_hand"]) if h is not None]
        self.names = data["vidnames"][keep]
        self.right = data["right_hand_poses"][keep]
        self.left = data["left_hand_poses"][keep]
        self.words = data["words"][keep]
        self.signing_hand = data["signing_hand"][keep]
        self.is_multi = data["is_multi"][keep] if "is_multi" in data else np.zeros(len(keep), bool)
        self.signer_id = data["signer_id"][keep] if "signer_id" in data else None

        if "frame_label_clean" in data:
            labels = data["frame_label_clean"][keep]
        elif "frame_label" in data:
            labels = data["frame_label"][keep]
        else:
            labels = None
        self.frame_label: np.ndarray | None = labels
        self._index = list(range(len(keep)))
        if tokenizer is not None and labels is not None:
            self._index = [i for i in self._index if self._labels_match_word(i, tokenizer)]

    def _labels_match_word(self, i: int, tok: Tokenizer) -> bool:
        assert self.frame_label is not None
        label = np.asarray(self.frame_label[i])
        seen = label[label != -1]
        ordered = seen[np.sort(np.unique(seen, return_index=True)[1])]
        word_ids = [tok.char_to_id[c] for c in self.words[i] if c in tok.char_to_id]
        _, first = np.unique(word_ids, return_index=True)
        expected = np.asarray(word_ids)[np.sort(first)]
        return np.array_equal(ordered, expected)

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> MotionSample:
        i = self._index[index]
        hand = int(self.signing_hand[i])
        right, left = self.right[i], self.left[i]
        ids = sorted(set(right.keys()) | set(left.keys()))
        person = ids[hand // 2] if self.is_multi[i] else ids[ids.index(hand // 2)]
        is_left = hand % 2 == 1
        poses = np.array((left if is_left else right)[person], dtype=np.float32)
        label = None if self.frame_label is None else np.asarray(self.frame_label[i])
        return MotionSample(
            poses=poses,
            text=str(self.words[i]).strip(),
            name=str(self.names[i]),
            is_left=is_left,
            frame_label=label,
        )

    @property
    def groups(self) -> list[str]:
        """Signer ids (for leakage checks); falls back to clip names."""
        src = self.signer_id if self.signer_id is not None else self.names
        return [str(src[i]) for i in self._index]
