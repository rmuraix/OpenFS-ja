"""Save / load models in the Hugging Face layout::

    config.json  model.safetensors  tokenizer_config.json  vocabulary.json  README.md

Loading needs no training dependencies (no hydra, scipy or datasets).
"""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .configuration import ModelConfig
from .duration import DURATION_FILE
from .models import Diffusion, EncoderTransformer
from .tokenizer import Tokenizer

_REPO_ID = re.compile(r"\w[\w.-]*(/\w[\w.-]*)?")  # name or owner/name; else a path
WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"

_MODEL_CARD = """---
license: other
library_name: openfs-ja
tags: [fingerspelling, motion-generation, diffusion]
---

# OpenFS-ja model

Japanese fingerspelling landmark generator based on
[OpenFS](https://github.com/AIRC-KETI/OpenFS) (AIRC-KETI), released for
**non-commercial research use only**. Weights may be derived from third-party datasets;
check their terms before use.

```python
from openfs_ja import FingerspellingPipeline

pipe = FingerspellingPipeline.from_pretrained("<this repo or local dir>")
motion = pipe("text", seed=0)  # motion.landmarks: (T, 21, 3)
```
"""


def build_generator(config: ModelConfig, tokenizer: Tokenizer) -> EncoderTransformer:
    return EncoderTransformer(char_size=tokenizer.pad_id, **asdict(config.generator))


def build_diffusion(config: ModelConfig, **overrides) -> Diffusion:
    return Diffusion(**{**asdict(config.diffusion), **overrides})


def save_pretrained(
    directory: str | Path,
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    config: ModelConfig,
) -> None:
    """Write all files needed by :func:`load_pretrained` to ``directory``."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(d / WEIGHTS_FILE), metadata={"format": "pt"})
    config.save(d / CONFIG_FILE)
    tokenizer.save(d)
    readme = d / "README.md"
    if not readme.exists():
        readme.write_text(_MODEL_CARD, encoding="utf-8")


def resolve_path(path_or_repo: str | Path, revision: str | None = None) -> Path:
    """Local directory as-is; otherwise treat as a Hub repo id and download the small files."""
    p = Path(path_or_repo)
    if p.is_dir():
        return p
    if p.exists() or not _REPO_ID.fullmatch(str(path_or_repo)):
        raise FileNotFoundError(f"{path_or_repo} is not a model directory or a Hub repo id")
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            str(path_or_repo),
            revision=revision,
            allow_patterns=[
                WEIGHTS_FILE,
                CONFIG_FILE,
                "tokenizer_config.json",
                "vocabulary.json",
                DURATION_FILE,
            ],
        )
    )


def load_pretrained(
    path_or_repo: str | Path,
    device: torch.device | str = "cpu",
    revision: str | None = None,
) -> tuple[EncoderTransformer, Tokenizer, ModelConfig]:
    """Load ``(generator in eval mode, tokenizer, config)`` from a directory or Hub repo."""
    d = resolve_path(path_or_repo, revision)
    config = ModelConfig.load(d / CONFIG_FILE)
    tokenizer = Tokenizer.load(d)
    model = build_generator(config, tokenizer)
    model.load_state_dict(load_file(str(d / WEIGHTS_FILE)))
    return model.to(device).eval(), tokenizer, config


def init_from_pretrained(
    model: EncoderTransformer, tokenizer: Tokenizer, path_or_repo: str | Path
) -> list[str]:
    """Initialise ``model`` for fine-tuning from a pretrained model, possibly of another language.

    Every tensor except the character embedding is copied. Embedding rows are copied for
    characters both vocabularies have (plus BOS and PAD); the rest keep their fresh values.
    ``model`` may have a larger ``pose_dim`` (extra joints after the hand): the pose input and
    output weights for the source's dimensions are copied, the others keep their fresh values.
    Returns the shared characters. Raises ``ValueError`` if the architectures differ.
    """
    source, source_tok, _ = load_pretrained(path_or_repo)
    embedding = "char_embedding.weight"
    state, target = source.state_dict(), model.state_dict()
    # pose layers: the source's dimensions come first in the larger model's flattened pose
    for key in ("pose_embedding.weight", "encoder_head.weight", "encoder_head.bias"):
        old, new = state.get(key), target.get(key)
        if old is None or new is None or old.shape == new.shape or old.ndim != new.ndim:
            continue
        grown = [n for o, n in zip(old.shape, new.shape, strict=True) if o != n]
        if len(grown) == 1 and all(o <= n for o, n in zip(old.shape, new.shape, strict=True)):
            merged = new.clone()
            merged[tuple(slice(0, o) for o in old.shape)] = old
            state[key] = merged
    differing = sorted(
        set(state) ^ set(target)
        | {
            k
            for k in set(state) & set(target)
            if k != embedding and state[k].shape != target[k].shape
        }
    )
    if differing or state[embedding].shape[1] != target[embedding].shape[1]:
        raise ValueError(f"architecture differs from {path_or_repo}: {differing or [embedding]}")
    shared = [c for c in tokenizer.chars if c in source_tok.char_to_id]
    rows = target[embedding].clone()
    for c in shared:
        rows[tokenizer.char_to_id[c]] = state[embedding][source_tok.char_to_id[c]]
    rows[tokenizer.bos_id] = state[embedding][source_tok.bos_id]
    rows[tokenizer.pad_id] = state[embedding][source_tok.pad_id]
    model.load_state_dict({**state, embedding: rows})
    return shared


def convert_legacy_checkpoint(
    pth_path: str | Path,
    out_dir: str | Path,
    tokenizer: Tokenizer,
    config: ModelConfig,
) -> None:
    """Convert an upstream ``best_model.pth`` generator state_dict into the pretrained layout.

    Parameter names are unchanged from upstream, so only the container format changes.
    Use ``Tokenizer.english()`` with the upstream ``generator_df`` hyperparameters
    (d_model 256, 8 layers, 4 heads, ff 1024) for the released English checkpoints.
    """
    state = torch.load(pth_path, map_location="cpu", weights_only=True)
    model = build_generator(config, tokenizer)
    model.load_state_dict(state)  # raises if shapes / names do not match
    save_pretrained(out_dir, model, tokenizer, config)
