"""Training loop: device handling, AMP, seeding, checkpointing and resume."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset

from .checkpoint import save_pretrained
from .configuration import ModelConfig
from .data.collate import collate_motion
from .models import Diffusion, EncoderTransformer
from .tokenizer import Tokenizer

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-4
    lr_step_size: int = 10_000  # epochs between LR decays (upstream default for the generator)
    lr_gamma: float = 0.1
    num_workers: int = 0
    seed: int = 0
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "cuda:1"
    amp: bool = False  # mixed precision (CUDA only)
    grad_clip: float | None = None
    eval_every: int = 10  # epochs between validations
    log_every: int = 100  # iterations between log lines
    out_dir: str = "runs/default"
    deterministic: bool = False  # strict deterministic kernels (slower)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch. ``deterministic`` additionally forces deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class BaseTrainer:
    """Epoch loop shared by the generator and the recognizer.

    Subclasses define :meth:`_loss` (one batch, differentiable), :meth:`_save_best` and
    :meth:`_config_dict`, and may add validation metrics in :meth:`_extra_metrics`. If those
    contain ``accuracy`` the best model maximises it, otherwise it minimises ``val_loss``.

    Files in ``out_dir``: ``last.pt`` (overwritten; resume state), ``best/`` (pretrained layout,
    updated when validation improves), ``metrics.jsonl``, ``train_config.json``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_set: Dataset,
        val_set: Dataset | None = None,
        config: TrainConfig | None = None,
    ) -> None:
        self.cfg = config or TrainConfig()
        self.device = resolve_device(self.cfg.device)
        self.use_amp = self.cfg.amp and self.device.type == "cuda"
        if self.cfg.amp and not self.use_amp:
            log.warning("amp requested but device is %s; running in fp32", self.device)
        self.model = model.to(self.device)
        self.train_set, self.val_set = train_set, val_set
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.learning_rate)
        self.scheduler = StepLR(
            self.optimizer, step_size=self.cfg.lr_step_size, gamma=self.cfg.lr_gamma
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.out = Path(self.cfg.out_dir)
        self.epoch = 0  # completed epochs
        self.best: float | None = None

    # ------------------------------------------------------------------ hooks
    def _loss(self, batch: dict) -> torch.Tensor:
        raise NotImplementedError

    def _save_best(self) -> None:
        raise NotImplementedError

    def _config_dict(self) -> dict:
        return {"train": asdict(self.cfg)}

    def _extra_metrics(self, loader: DataLoader) -> dict[str, float]:
        return {}

    # ------------------------------------------------------------------ data
    def _loader(self, dataset: Dataset, train: bool) -> DataLoader:
        g = torch.Generator().manual_seed(self.cfg.seed + self.epoch)
        return DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=train,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_motion,
            generator=g if train else None,
            drop_last=False,
        )

    # ------------------------------------------------------------------ steps
    def _train_epoch(self) -> float:
        self.model.train()
        loader = self._loader(self.train_set, train=True)
        total, count, start = 0.0, 0, time.time()
        for i, batch in enumerate(loader, 1):
            with torch.autocast(self.device.type, enabled=self.use_amp):
                loss = self._loss(batch)
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.cfg.grad_clip:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            n = len(batch["poses"])
            total, count = total + loss.item() * n, count + n
            if i % self.cfg.log_every == 0 or i == len(loader):
                log.info(
                    "epoch %d/%d iter %d/%d loss %.4f (%.0fs)",
                    self.epoch + 1, self.cfg.epochs, i, len(loader), total / count,
                    time.time() - start,
                )  # fmt: skip
        return total / max(count, 1)

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Validation loss with fixed noise/timesteps, plus the subclass's extra metrics."""
        assert self.val_set is not None
        self.model.eval()
        loader = self._loader(self.val_set, train=False)
        devices = [self.device] if self.device.type == "cuda" else []
        total, count = 0.0, 0
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.cfg.seed)
            for batch in loader:
                loss = self._loss(batch)
                n = len(batch["poses"])
                total, count = total + loss.item() * n, count + n
        metrics = {"val_loss": total / max(count, 1)}
        metrics.update(self._extra_metrics(loader))
        return metrics

    # ------------------------------------------------------------------ persistence
    def _state(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch,
            "best": self.best,
        }

    def save_last(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / "last.pt.tmp"
        torch.save(self._state(), tmp)
        os.replace(tmp, self.out / "last.pt")  # atomic: a crash never leaves a torn file

    def resume(self) -> bool:
        """Restore from ``out_dir/last.pt`` if present. Returns whether a state was loaded."""
        path = self.out / "last.pt"
        if not path.exists():
            return False
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.epoch, self.best = state["epoch"], state["best"]
        log.info("resumed from %s at epoch %d", path, self.epoch)
        return True

    def _log_metrics(self, record: dict) -> None:
        with open(self.out / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _is_better(self, metrics: dict[str, float]) -> bool:
        if self.best is None:
            return True
        if "accuracy" in metrics:
            return metrics["accuracy"] > self.best
        return metrics["val_loss"] < self.best

    # ------------------------------------------------------------------ main loop
    def fit(self, resume: bool = True) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "train_config.json").write_text(
            json.dumps(self._config_dict(), indent=2), encoding="utf-8"
        )
        if resume:
            self.resume()
        while self.epoch < self.cfg.epochs:
            seed_everything(self.cfg.seed + self.epoch, self.cfg.deterministic)
            train_loss = self._train_epoch()
            self.scheduler.step()
            self.epoch += 1
            record = {"epoch": self.epoch, "train_loss": train_loss}

            due = self.epoch % self.cfg.eval_every == 0 or self.epoch == self.cfg.epochs
            if self.val_set is not None and due:
                metrics = self.validate()
                record.update(metrics)
                log.info("epoch %d validation %s", self.epoch, metrics)
                if self._is_better(metrics):
                    self.best = metrics.get("accuracy", metrics["val_loss"])
                    self._save_best()
            self._log_metrics(record)
            self.save_last()
        if self.val_set is None:
            self._save_best()


class Trainer(BaseTrainer):
    """Trains the generator with the x0-prediction diffusion loss.

    Args:
        evaluator: optional ``fn(model, diffusion, val_loader) -> {"accuracy": float, ...}``
            (e.g. wrapping :func:`~openfs_ja.evaluation.recognition_accuracy`). If given, the best
            model maximises ``accuracy``; otherwise it minimises the validation loss.
    """

    def __init__(
        self,
        model: EncoderTransformer,
        diffusion: Diffusion,
        tokenizer: Tokenizer,
        model_config: ModelConfig,
        train_set: Dataset,
        val_set: Dataset | None = None,
        config: TrainConfig | None = None,
        evaluator: Callable | None = None,
    ) -> None:
        super().__init__(model, train_set, val_set, config)
        self.diffusion = diffusion.to(self.device)
        self.tokenizer, self.model_config, self.evaluator = tokenizer, model_config, evaluator

    def _loss(self, batch: dict) -> torch.Tensor:
        poses = batch["poses"].to(self.device)
        frame_idx = batch["frame_idx"].to(self.device)
        labels = self.tokenizer.to_model_labels(batch["frame_label"]).to(self.device)
        return self.diffusion(self.model, poses, labels, frame_idx, get_losses=True)[1]

    def _extra_metrics(self, loader: DataLoader) -> dict[str, float]:
        if self.evaluator is None:
            return {}
        return self.evaluator(self.model, self.diffusion, loader)

    def _save_best(self) -> None:
        save_pretrained(self.out / "best", self.model, self.tokenizer, self.model_config)

    def _config_dict(self) -> dict:
        return {**super()._config_dict(), "model": self.model_config.to_dict()}
