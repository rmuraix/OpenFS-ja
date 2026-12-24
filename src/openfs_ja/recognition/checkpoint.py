"""Save / load a recognizer directory: ``recognizer.json``, ``model.safetensors``, tokenizer."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from openfs_ja.checkpoint import WEIGHTS_FILE
from openfs_ja.tokenizer import Tokenizer

from .model import Recognizer, RecognizerConfig

CONFIG_FILE = "recognizer.json"


def save_recognizer(
    directory: str | Path, model: Recognizer, tokenizer: Tokenizer, config: RecognizerConfig
) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(d / WEIGHTS_FILE), metadata={"format": "pt"})
    (d / CONFIG_FILE).write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    tokenizer.save(d)


def load_recognizer(
    directory: str | Path, device: torch.device | str = "cpu"
) -> tuple[Recognizer, Tokenizer, RecognizerConfig]:
    d = Path(directory)
    config = RecognizerConfig(**json.loads((d / CONFIG_FILE).read_text(encoding="utf-8")))
    tokenizer = Tokenizer.load(d)
    model = Recognizer(config, tokenizer.vocab_size)
    model.load_state_dict(load_file(str(d / WEIGHTS_FILE)))
    return model.to(device).eval(), tokenizer, config
