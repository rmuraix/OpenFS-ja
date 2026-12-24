import json

import numpy as np
import pytest
import torch

from openfs_ja.checkpoint import build_diffusion, build_generator
from openfs_ja.configuration import ModelConfig
from openfs_ja.data import POSE_PAD, MotionDataset, collate_motion
from openfs_ja.data.adapters import MotionSample
from openfs_ja.evaluation import (
    letter_accuracy_ci,
    make_recognizer_evaluator,
    recognition_accuracy,
    text_only_predictions,
)
from openfs_ja.pipeline import FingerspellingPipeline
from openfs_ja.recognition import (
    Recognizer,
    RecognizerConfig,
    RecognizerTrainer,
    encode_targets,
    load_recognizer,
    renormalize,
    save_recognizer,
)
from openfs_ja.tokenizer import Tokenizer
from openfs_ja.training import TrainConfig, Trainer

TOK = Tokenizer(["$", "a", "b", "c"])
CFG = RecognizerConfig(
    d_model=32, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=64, max_chars=6
)
WORDS = ["ab", "ba", "abc", "cab", "bca", "cc"]


class LetterAdapter:
    """Each letter is a fixed random hand shape held for 5 frames, so words are recognisable."""

    def __init__(self, repeats=4, seed=0):
        shape_rng = np.random.default_rng(123)  # the alphabet is shared; only the noise differs
        shapes = {c: shape_rng.normal(size=(21, 3)).astype(np.float32) for c in "abc"}
        rng = np.random.default_rng(seed)
        self.items = []
        for r in range(repeats):
            for w in WORDS:
                poses = np.concatenate([[shapes[c]] * 5 for c in w])
                poses = poses + rng.normal(scale=0.02, size=poses.shape).astype(np.float32)
                self.items.append(MotionSample(poses, w, f"{w}{r}"))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_model():
    torch.manual_seed(0)
    return Recognizer(CFG, TOK.vocab_size)


def batch_of(adapter, n=4):
    ds = MotionDataset(adapter, TOK)
    return collate_motion([ds[i] for i in range(n)])


def test_forward_and_generate_shapes():
    model = make_model().eval()
    b = batch_of(LetterAdapter())
    tgt = encode_targets(TOK, b["word"])
    assert tgt[0].tolist()[:1] == [TOK.bos_id] and (tgt == TOK.pad_id).any()
    logits = model(b["poses"], b["frame_idx"], tgt[:, :-1])
    assert logits.shape == (4, tgt.shape[1] - 1, TOK.vocab_size)
    ids = model.generate(b["poses"], b["frame_idx"])
    assert ids.shape[0] == 4 and ids.shape[1] <= CFG.max_chars
    assert all(isinstance(s, str) for s in model.read(b["poses"], b["frame_idx"], TOK))


def test_padding_does_not_change_the_output():
    model = make_model().eval()
    b = batch_of(LetterAdapter(), 1)
    longer = torch.cat([b["poses"], torch.full((1, 7, 21, 3), POSE_PAD)], dim=1)
    idx = torch.cat([b["frame_idx"], torch.full((1, 7), 1024)], dim=1)
    tgt = encode_targets(TOK, b["word"])[:, :-1]
    with torch.no_grad():
        a = model(b["poses"], b["frame_idx"], tgt)
        c = model(longer, idx, tgt)
    assert torch.allclose(a, c, atol=1e-5)


def test_renormalize_is_idempotent_and_keeps_padding():
    b = batch_of(LetterAdapter(), 3)
    once = renormalize(b["poses"])
    assert torch.allclose(once, b["poses"], atol=1e-5)
    pad = (b["poses"] == POSE_PAD).all(-1).all(-1)
    assert (once[pad] == POSE_PAD).all()


def test_encode_targets_pads_with_pad_id():
    t = encode_targets(TOK, ["a", "abc"])
    assert t.tolist() == [
        [TOK.bos_id, 1, 0, TOK.pad_id, TOK.pad_id],
        [TOK.bos_id, 1, 2, 3, 0],
    ]


def test_save_load_roundtrip(tmp_path):
    model = make_model().eval()
    save_recognizer(tmp_path / "r", model, TOK, CFG)
    loaded, tok, cfg = load_recognizer(tmp_path / "r")
    assert tok == TOK and cfg == CFG
    b = batch_of(LetterAdapter())
    tgt = encode_targets(TOK, b["word"])[:, :-1]
    with torch.no_grad():
        assert torch.allclose(
            model(b["poses"], b["frame_idx"], tgt), loaded(b["poses"], b["frame_idx"], tgt)
        )


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("rec")
    tc = TrainConfig(
        epochs=30, batch_size=8, learning_rate=3e-3, eval_every=5, out_dir=str(out), device="cpu"
    )
    train = MotionDataset(LetterAdapter(6, 0), TOK)
    val = MotionDataset(LetterAdapter(2, 1), TOK)
    RecognizerTrainer(make_model(), TOK, CFG, train, val, tc).fit()
    return out


def test_recognizer_learns_a_toy_alphabet(trained):
    rows = [json.loads(x) for x in (trained / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["train_loss"] < rows[0]["train_loss"]
    assert max(r["accuracy"] for r in rows if "accuracy" in r) > 90
    assert (trained / "best" / "recognizer.json").exists()


def test_letter_accuracy_ci():
    acc, lo, hi = letter_accuracy_ci(["ab", "cd"], ["ab", "cd"], n_boot=50)
    assert (acc, lo, hi) == (100.0, 100.0, 100.0)
    preds, truths = ["ab", "xx", "cd", "cd"], ["ab", "cd", "cd", "cd"]
    acc, lo, hi = letter_accuracy_ci(preds, truths, n_boot=200)
    assert lo <= acc <= hi < 100.0001 and acc < 100
    g = letter_accuracy_ci(preds, truths, groups=["s1", "s1", "s2", "s2"], n_boot=200)
    assert g[0] == acc  # same point estimate; only the resampling unit differs
    with pytest.raises(ValueError):
        letter_accuracy_ci(["a"], [])


def generator_setup():
    cfg = ModelConfig()
    cfg.generator.d_model, cfg.generator.nhead = 32, 4
    cfg.generator.num_layers, cfg.generator.dim_feedforward = 1, 64
    cfg.diffusion.T, cfg.diffusion.ddim_steps = 20, 3
    torch.manual_seed(0)
    return build_generator(cfg, TOK), build_diffusion(cfg), cfg


def test_generation_scored_by_recognizer_and_text_only(trained):
    recognizer, tok, _ = load_recognizer(trained / "best")
    model, diffusion, cfg = generator_setup()
    ds = MotionDataset(LetterAdapter(1), tok)
    from torch.utils.data import DataLoader

    loader = DataLoader(ds, batch_size=3, collate_fn=collate_motion)
    out = recognition_accuracy(model, diffusion, recognizer, loader, tok, "cpu")
    assert set(out) == {"accuracy", "accuracy_real_motion"}
    assert out["accuracy_real_motion"] > 90  # the trained recognizer reads the toy data
    pipe = FingerspellingPipeline(model, tok, cfg)
    preds = text_only_predictions(pipe, recognizer, WORDS, seed=0, batch_size=4)
    assert len(preds) == len(WORDS) and all(isinstance(p, str) for p in preds)


def test_generator_best_epoch_follows_the_recognizer(trained, tmp_path):
    recognizer, tok, _ = load_recognizer(trained / "best")
    model, diffusion, cfg = generator_setup()
    tc = TrainConfig(epochs=2, batch_size=4, eval_every=1, out_dir=str(tmp_path), device="cpu")
    ds = MotionDataset(LetterAdapter(1), tok)
    t = Trainer(
        model, diffusion, tok, cfg, ds, ds, tc, make_recognizer_evaluator(recognizer, tok, "cpu")
    )
    t.fit()
    rows = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert all("accuracy" in r and "val_loss" in r for r in rows)
    assert t.best == max(r["accuracy"] for r in rows)
