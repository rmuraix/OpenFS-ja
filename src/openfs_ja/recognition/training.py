"""Recognizer training: teacher-forced cross entropy, validated by greedy-decoding accuracy."""

from __future__ import annotations

from dataclasses import asdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from openfs_ja.evaluation import compute_acc
from openfs_ja.tokenizer import Tokenizer
from openfs_ja.training import BaseTrainer, TrainConfig

from .checkpoint import save_recognizer
from .model import Recognizer, RecognizerConfig, encode_targets


class RecognizerTrainer(BaseTrainer):
    """Trains a :class:`Recognizer` on :class:`~openfs_ja.data.MotionDataset` batches.

    Validation reports ``val_loss`` and ``accuracy`` (letter accuracy of greedy decoding, the
    metric the best model maximises). ``out_dir/best`` loads with
    :func:`~openfs_ja.recognition.load_recognizer`.
    """

    def __init__(
        self,
        model: Recognizer,
        tokenizer: Tokenizer,
        config: RecognizerConfig,
        train_set: Dataset,
        val_set: Dataset | None = None,
        train_config: TrainConfig | None = None,
    ) -> None:
        super().__init__(model, train_set, val_set, train_config)
        self.recognizer = model  # typed alias of self.model
        self.tokenizer, self.model_config = tokenizer, config

    def _loss(self, batch: dict) -> torch.Tensor:
        poses = batch["poses"].to(self.device)
        frame_idx = batch["frame_idx"].to(self.device)
        targets = encode_targets(self.tokenizer, batch["word"]).to(self.device)
        logits = self.model(poses, frame_idx, targets[:, :-1])
        return F.cross_entropy(
            logits.transpose(1, 2), targets[:, 1:], ignore_index=self.tokenizer.pad_id
        )

    def _extra_metrics(self, loader: DataLoader) -> dict[str, float]:
        preds, truths = [], []
        for batch in loader:
            preds += self.recognizer.read(
                batch["poses"].to(self.device),
                batch["frame_idx"].to(self.device),
                self.tokenizer,
            )
            truths += batch["word"]
        return {"accuracy": compute_acc(preds, truths)[0]}

    def _save_best(self) -> None:
        save_recognizer(self.out / "best", self.recognizer, self.tokenizer, self.model_config)

    def _config_dict(self) -> dict:
        return {**super()._config_dict(), "recognizer": asdict(self.model_config)}
