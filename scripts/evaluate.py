"""Evaluate with a recognizer (Hydra). See configs/evaluate.yaml.

Reports letter accuracy (percent) with bootstrap 95% intervals, overall and per signer:
  real            the recognizer reading real clips (the ceiling for the others)
  generated       the generator given each clip's real letter timing
  generated_text  the generator given only the text (default timing)
"""

import json
import logging

import hydra
from _common import build_adapter
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from openfs_ja import FingerspellingPipeline
from openfs_ja.checkpoint import build_diffusion, load_pretrained, resolve_path
from openfs_ja.data import MotionDataset, collate_motion
from openfs_ja.duration import DurationModel
from openfs_ja.evaluation import (
    compute_acc,
    letter_accuracy_ci,
    recognition_predictions,
    text_only_predictions,
)
from openfs_ja.recognition import load_recognizer
from openfs_ja.training import resolve_device, seed_everything

log = logging.getLogger("evaluate")


def summarise(preds, truths, groups, n_boot, seed) -> dict:
    acc, lo, hi = letter_accuracy_ci(preds, truths, None, n_boot, seed)
    out = {"accuracy": acc, "ci_clips": [lo, hi], "n_clips": len(truths)}
    if len(set(groups)) > 1:
        _, glo, ghi = letter_accuracy_ci(preds, truths, groups, n_boot, seed)
        out["ci_signers"] = [glo, ghi]
    out["per_signer"] = {}
    for g in sorted(set(groups)):
        pairs = [(p, t) for p, t, k in zip(preds, truths, groups, strict=True) if k == g]
        out["per_signer"][g] = compute_acc([p for p, _ in pairs], [t for _, t in pairs])[0]
    return out


@hydra.main(version_base=None, config_path="../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    recognizer, tok, rec_cfg = load_recognizer(cfg.recognizer, device)
    trajectory = bool(cfg.data.get("trajectory", False))
    dims = 2 if cfg.data.representation == "2d" else 3
    if rec_cfg.pose_dim != (21 + trajectory) * dims:
        raise SystemExit("data.trajectory / representation differ from the recognizer's training")
    adapter = build_adapter(cfg.data, cfg.split, tok)
    if len(adapter) == 0:
        raise SystemExit(f"split {cfg.split!r} is empty")
    groups = list(getattr(adapter, "groups", [""] * len(adapter)))
    dataset = MotionDataset(adapter, tok, cfg.data.representation, trajectory=trajectory)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, collate_fn=collate_motion)

    results: dict = {}
    if cfg.generator:
        model, gen_tok, gen_cfg = load_pretrained(cfg.generator, device)
        if gen_tok.chars != tok.chars:
            raise SystemExit("the generator's vocabulary differs from the recognizer's")
        if gen_cfg.preprocessing.trajectory != trajectory:
            raise SystemExit("the generator and recognizer differ in trajectory")
        diffusion = build_diffusion(gen_cfg).to(device)
        pred = recognition_predictions(model, diffusion, recognizer, loader, tok, device, cfg.seed)
        truths = pred["truth"]
        results["generated"] = summarise(pred["generated"], truths, groups, cfg.n_boot, cfg.seed)
        duration = DurationModel.load(resolve_path(cfg.generator))
        pipe = FingerspellingPipeline(model, gen_tok, gen_cfg, device, duration)
        text = text_only_predictions(pipe, recognizer, truths, cfg.seed, cfg.batch_size)
        results["generated_text"] = summarise(text, truths, groups, cfg.n_boot, cfg.seed)
        real = pred["real"]
    else:
        real, truths = [], []
        for batch in loader:
            real += recognizer.read(batch["poses"].to(device), batch["frame_idx"].to(device), tok)
            truths += batch["word"]
    results = {"real": summarise(real, truths, groups, cfg.n_boot, cfg.seed), **results}

    for name, r in results.items():
        ci = r.get("ci_signers") or r["ci_clips"]
        log.info("%-15s %5.1f  [%.1f, %.1f]  (%s)", name, r["accuracy"], *ci,
                 "signer bootstrap" if "ci_signers" in r else "clip bootstrap")  # fmt: skip
        log.info("  per signer: %s", {g: round(a, 1) for g, a in r["per_signer"].items()})
    if cfg.out:
        with open(cfg.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
