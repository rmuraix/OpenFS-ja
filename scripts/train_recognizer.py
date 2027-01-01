"""Train the recognizer (Hydra). See configs/recognizer.yaml."""

import logging

import hydra
from _common import build_adapter, to_dict
from omegaconf import DictConfig, OmegaConf

from openfs_ja.data import AugmentConfig, MotionDataset
from openfs_ja.recognition import Recognizer, RecognizerConfig, RecognizerTrainer
from openfs_ja.tokenizer import Tokenizer
from openfs_ja.training import TrainConfig, seed_everything

log = logging.getLogger("train_recognizer")


@hydra.main(version_base=None, config_path="../configs", config_name="recognizer")
def main(cfg: DictConfig) -> None:
    log.info("\n%s", OmegaConf.to_yaml(cfg))
    tok = getattr(Tokenizer, cfg.tokenizer.preset)()
    train_cfg = TrainConfig(**to_dict(cfg.train, resolve=True))
    seed_everything(train_cfg.seed, train_cfg.deterministic)

    train_ad, val_ad = build_adapter(cfg.data, "train", tok), build_adapter(cfg.data, "val", tok)
    if len(train_ad) == 0:
        raise SystemExit("training split is empty; check data.root / preprocessing")
    aug = AugmentConfig(**to_dict(cfg.data.augment))
    trajectory = bool(cfg.data.get("trajectory", False))
    train_set = MotionDataset(train_ad, tok, cfg.data.representation, aug, trajectory)
    val_set = (
        MotionDataset(val_ad, tok, cfg.data.representation, trajectory=trajectory)
        if len(val_ad)
        else None
    )
    log.info("train clips: %d, val clips: %d", len(train_set), len(val_set or []))

    rec_cfg = RecognizerConfig(**to_dict(cfg.recognizer))
    rec_cfg.pose_dim = (21 + trajectory) * (2 if cfg.data.representation == "2d" else 3)
    model = Recognizer(rec_cfg, tok.vocab_size)
    RecognizerTrainer(model, tok, rec_cfg, train_set, val_set, train_cfg).fit()


if __name__ == "__main__":
    main()
