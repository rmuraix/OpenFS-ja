"""Torch dataset: adapter -> normalised, optionally augmented training items."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from openfs_ja.tokenizer import Tokenizer

from .adapters.base import DatasetAdapter, uniform_frame_labels
from .transforms import affine_pose, prepare_poses, resample_pose_and_label


@dataclass
class AugmentConfig:
    """Augmentations; all off by default. Upstream used resample 0.8, affine 0.75, reverse 0.3."""

    resample_prob: float = 0.0
    resample_range: tuple[float, float] = (0.5, 1.5)
    affine_prob: float = 0.0
    reverse_prob: float = 0.0


class MotionDataset(Dataset):
    """Items: ``poses (T,J,D)``, ``frame_label (T,)``, ``frame_idx (T,)``, ``word``, ``video_name``.

    Samples are read lazily from the adapter on every access. Augmentation randomness comes
    from a per-process generator seeded from torch's (worker-aware) seed, so DataLoader workers
    do not repeat each other and runs follow ``torch.manual_seed``.
    """

    def __init__(
        self,
        adapter: DatasetAdapter,
        tokenizer: Tokenizer,
        representation: str = "3d",
        augment: AugmentConfig | None = None,
    ) -> None:
        if representation not in ("2d", "3d"):
            raise ValueError("representation must be '2d' or '3d'")
        self.adapter = adapter
        self.tokenizer = tokenizer
        self.representation = representation
        self.augment = augment
        self._rng: np.random.Generator | None = None
        self._rng_seed: int | None = None

    def __len__(self) -> int:
        return len(self.adapter)

    @property
    def words(self) -> list[str]:
        return [self.adapter[i].text for i in range(len(self))]

    def _get_rng(self) -> np.random.Generator:
        seed = torch.initial_seed()  # differs per worker and per epoch
        if self._rng is None or self._rng_seed != seed:
            self._rng, self._rng_seed = np.random.default_rng(seed % 2**32), seed
        return self._rng

    def __getitem__(self, index: int) -> dict:
        s = self.adapter[index]
        word = s.text
        poses = np.array(s.poses, dtype=np.float32)
        label = s.frame_label
        if label is None:
            label = uniform_frame_labels(
                len(poses), self.tokenizer.encode(word, add_special_tokens=False)
            )
        label = np.asarray(label)

        aug = self.augment
        rng = self._get_rng() if aug is not None else None
        if aug and aug.reverse_prob and rng.random() < aug.reverse_prob:
            poses, label, word = poses[::-1], label[::-1], word[::-1]
        poses = prepare_poses(poses, s.is_left)
        if aug and aug.resample_prob and rng.random() < aug.resample_prob:
            poses, label = resample_pose_and_label(poses, label, rng, aug.resample_range)
        if aug and aug.affine_prob and rng.random() < aug.affine_prob:
            poses = affine_pose(poses, rng)
        if self.representation == "2d":
            poses = poses[..., :2]

        return {
            "poses": np.ascontiguousarray(poses, dtype=np.float32),
            "frame_label": np.ascontiguousarray(label, dtype=np.int64),
            "frame_idx": np.arange(len(poses), dtype=np.int64),
            "word": word,
            "video_name": s.name,
        }
