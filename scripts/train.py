"""Train the generator (Hydra). See configs/train.yaml."""

import logging
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from openfs_ja.checkpoint import build_diffusion, build_generator, init_from_pretrained
from openfs_ja.configuration import ModelConfig
from openfs_ja.data import AugmentConfig, MotionDataset
from openfs_ja.data.adapters import CachedLandmarkAdapter, ChicagoNpzAdapter
from openfs_ja.tokenizer import Tokenizer
from openfs_ja.training import TrainConfig, Trainer, seed_everything

log = logging.getLogger("train")


def to_dict(node: Any, resolve: bool = False) -> dict[str, Any]:
    """``OmegaConf.to_container`` for a mapping node, typed as a ``dict``."""
    out = OmegaConf.to_container(node, resolve=resolve)
    assert isinstance(out, dict)
    return out  # ty: ignore[invalid-explicit-return]


def build_adapters(data: DictConfig, tok: Tokenizer):
    if data.adapter == "cached":
        kw = to_dict(data.cached)
        make = lambda split: CachedLandmarkAdapter(data.root, split=split, tokenizer=tok, **kw)  # noqa: E731
        return make("train"), make("val")
    if data.adapter == "chicago_npz":
        return ChicagoNpzAdapter(data.train_path, tok), ChicagoNpzAdapter(data.val_path, tok)
    raise ValueError(f"unknown data.adapter: {data.adapter!r}")


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    log.info("\n%s", OmegaConf.to_yaml(cfg))
    tok = getattr(Tokenizer, cfg.tokenizer.preset)()
    model_dict = to_dict(cfg.model, resolve=True)
    # null entries mean "take from the data (if available) else the ModelConfig default"
    model_dict["preprocessing"] = {
        k: v for k, v in model_dict["preprocessing"].items() if v is not None
    }
    model_cfg = ModelConfig.from_dict(model_dict)
    train_cfg = TrainConfig(**to_dict(cfg.train, resolve=True))

    seed_everything(train_cfg.seed, train_cfg.deterministic)
    train_ad, val_ad = build_adapters(cfg.data, tok)
    if len(train_ad) == 0:
        raise SystemExit("training split is empty; check data.root / preprocessing")
    stats = train_ad.stats() if hasattr(train_ad, "stats") else {}
    for key, value in stats.items():
        if key not in model_dict["preprocessing"]:
            setattr(model_cfg.preprocessing, key, value)
    # pose_dim follows the representation (3d: x,y,z; 2d: x,y)
    dims = 2 if cfg.data.representation == "2d" else 3
    model_cfg.generator.pose_dim = model_cfg.preprocessing.num_joints * dims
    log.info("preprocessing config: %s", model_cfg.preprocessing)
    aug = AugmentConfig(**to_dict(cfg.data.augment))
    train_set = MotionDataset(train_ad, tok, cfg.data.representation, aug)
    val_set = MotionDataset(val_ad, tok, cfg.data.representation) if len(val_ad) else None
    log.info("train clips: %d, val clips: %d", len(train_set), len(val_set or []))

    model = build_generator(model_cfg, tok)
    if cfg.init_from:  # a resumed run (out_dir/last.pt) overrides these weights
        shared = init_from_pretrained(model, tok, cfg.init_from)
        log.info("initialised from %s (shared characters: %s)", cfg.init_from, shared)

    Trainer(
        model,
        build_diffusion(model_cfg),
        tok,
        model_cfg,
        train_set,
        val_set,
        train_cfg,
    ).fit()


if __name__ == "__main__":
    main()
