from pathlib import Path

import pytest
import torch

from openfs_ja.configuration import ModelConfig
from openfs_ja.tokenizer import Tokenizer

BASE = torch.load(Path(__file__).parent / "baseline" / "baseline.pt")


def test_matches_upstream_word_indices_and_frame_labels():
    tok = Tokenizer.english()
    assert tok.encode("Denver") == BASE["word_indices"]
    assert tok.frame_labels("Denver", 3) == BASE["frame_labels"]
    assert (tok.bos_id, tok.eos_id, tok.pad_id) == (32, 0, 33)


def test_roundtrip_and_decode_stops_at_eos():
    tok = Tokenizer.english()
    assert tok.decode(tok.encode("new york")) == "new york"
    assert tok.decode([5, 14, 0, 7]) == "en"


def test_blank_between_layout():
    tok = Tokenizer.english()
    assert tok.frame_labels("ab", 2, blank_between=True) == [0, 0, 1, 1, 0, 0, 2, 2]


def test_invalid_input():
    tok = Tokenizer.english()
    with pytest.raises(ValueError, match="empty"):
        tok.encode("   ")
    with pytest.raises(ValueError, match="not in vocabulary"):
        tok.encode("a1")
    with pytest.raises(ValueError):
        tok.frame_labels("ab", [1])
    with pytest.raises(ValueError):
        Tokenizer(["$", "a", "a"])


def test_japanese_normalizer():
    tok = Tokenizer(["$", *"あいう"], normalizer="japanese")
    assert tok.encode("アイウ", add_special_tokens=False) == [1, 2, 3]
    assert tok.decode(tok.encode("あい")) == "あい"


def test_to_model_labels():
    out = Tokenizer.english().to_model_labels(torch.tensor([[1, -100]]))
    assert out.tolist() == [[1, 33]]


def test_save_load(tmp_path):
    tok = Tokenizer(["$", *"あいう"], normalizer="japanese")
    tok.save(tmp_path)
    assert Tokenizer.load(tmp_path) == tok


def test_config_roundtrip(tmp_path):
    cfg = ModelConfig()
    cfg.generator.d_model = 32
    cfg.save(tmp_path / "config.json")
    assert ModelConfig.load(tmp_path / "config.json") == cfg
