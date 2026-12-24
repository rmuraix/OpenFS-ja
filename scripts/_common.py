"""Helpers shared by the Hydra scripts."""

from typing import Any

from omegaconf import DictConfig, OmegaConf

from openfs_ja.data.adapters import CachedLandmarkAdapter, ChicagoNpzAdapter
from openfs_ja.tokenizer import Tokenizer


def to_dict(node: Any, resolve: bool = False) -> dict[str, Any]:
    """``OmegaConf.to_container`` for a mapping node, typed as a ``dict``."""
    out = OmegaConf.to_container(node, resolve=resolve)
    assert isinstance(out, dict)
    return out  # ty: ignore[invalid-explicit-return]


def build_adapter(data: DictConfig, split: str, tok: Tokenizer):
    """Adapter for ``split`` ("train", "val" or "test") of the configured dataset."""
    if data.adapter == "cached":
        return CachedLandmarkAdapter(data.root, split=split, tokenizer=tok, **to_dict(data.cached))
    if data.adapter == "chicago_npz":
        paths = {"train": data.train_path, "val": data.val_path}
        if split not in paths:
            raise ValueError(f"chicago_npz has no {split!r} split configured")
        return ChicagoNpzAdapter(paths[split], tok)
    raise ValueError(f"unknown data.adapter: {data.adapter!r}")
