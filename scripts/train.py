"""Train the generator (Hydra). See configs/train.yaml."""

import logging

import hydra
from _common import build_adapter, to_dict
from omegaconf import DictConfig, OmegaConf

from openfs_ja.checkpoint import build_diffusion, build_generator, init_from_pretrained
from openfs_ja.configuration import ModelConfig
from openfs_ja.data import AugmentConfig, MotionDataset
from openfs_ja.evaluation import make_recognizer_evaluator
from openfs_ja.recognition import load_recognizer
from openfs_ja.tokenizer import Tokenizer
from openfs_ja.training import TrainConfig, Trainer, resolve_device, seed_everything

log = logging.getLogger("train")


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
    train_ad, val_ad = build_adapter(cfg.data, "train", tok), build_adapter(cfg.data, "val", tok)
    if len(train_ad) == 0:
        raise SystemExit("training split is empty; check data.root / preprocessing")
    stats = train_ad.stats() if hasattr(train_ad, "stats") else {}
    for key, value in stats.items():
        if key not in model_dict["preprocessing"]:
            setattr(model_cfg.preprocessing, key, value)
    # pose_dim follows the representation (3d: x,y,z; 2d: x,y)
    dims = 2 if cfg.data.representation == "2d" else 3
    trajectory = bool(cfg.data.get("trajectory", False))
    model_cfg.preprocessing.trajectory = trajectory
    model_cfg.generator.pose_dim = (model_cfg.preprocessing.num_joints + trajectory) * dims
    log.info("preprocessing config: %s", model_cfg.preprocessing)
    aug = AugmentConfig(**to_dict(cfg.data.augment))
    train_set = MotionDataset(train_ad, tok, cfg.data.representation, aug, trajectory)
    val_set = (
        MotionDataset(val_ad, tok, cfg.data.representation, trajectory=trajectory)
        if len(val_ad)
        else None
    )
    log.info("train clips: %d, val clips: %d", len(train_set), len(val_set or []))

    model = build_generator(model_cfg, tok)
    if cfg.init_from:  # a resumed run (out_dir/last.pt) overrides these weights
        shared = init_from_pretrained(model, tok, cfg.init_from)
        log.info("initialised from %s (shared characters: %s)", cfg.init_from, shared)

    evaluator = None
    if cfg.recognizer:  # pick the best epoch by how well a recognizer reads the generated motion
        device = resolve_device(train_cfg.device)
        recognizer, rec_tok, _ = load_recognizer(cfg.recognizer, device)
        if rec_tok.chars != tok.chars:
            raise SystemExit("the recognizer's vocabulary differs from the generator's")
        evaluator = make_recognizer_evaluator(recognizer, tok, device)

    Trainer(
        model,
        build_diffusion(model_cfg),
        tok,
        model_cfg,
        train_set,
        val_set,
        train_cfg,
        evaluator,
    ).fit()


if __name__ == "__main__":
    main()
