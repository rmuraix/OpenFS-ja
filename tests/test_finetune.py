"""Initialising a Japanese generator from a model with another vocabulary."""

import pytest
import torch

from openfs_ja.checkpoint import build_generator, init_from_pretrained, save_pretrained
from openfs_ja.configuration import GeneratorConfig, ModelConfig
from openfs_ja.tokenizer import Tokenizer


def config(**kw):
    return ModelConfig(
        generator=GeneratorConfig(d_model=32, num_layers=1, dim_feedforward=64, **kw)
    )


def test_copies_all_but_new_characters(tmp_path):
    en, ja = Tokenizer.english(), Tokenizer.japanese()
    torch.manual_seed(0)
    source = build_generator(config(), en)
    save_pretrained(tmp_path, source, en, config())
    torch.manual_seed(1)
    model = build_generator(config(), ja)
    fresh = model.char_embedding.weight.detach().clone()

    assert init_from_pretrained(model, ja, tmp_path) == ["$"]

    for name, value in source.state_dict().items():
        if name != "char_embedding.weight":
            torch.testing.assert_close(model.state_dict()[name], value)
    emb, src = model.char_embedding.weight, source.char_embedding.weight
    for new, old in ((0, 0), (ja.bos_id, en.bos_id), (ja.pad_id, en.pad_id)):
        torch.testing.assert_close(emb[new], src[old])
    torch.testing.assert_close(emb[1 : ja.bos_id], fresh[1 : ja.bos_id])


def test_architecture_mismatch_is_an_error(tmp_path):
    en, ja = Tokenizer.english(), Tokenizer.japanese()
    save_pretrained(tmp_path, build_generator(config(), en), en, config())
    other = config()
    other.generator.num_layers = 2
    with pytest.raises(ValueError, match="architecture differs"):
        init_from_pretrained(build_generator(other, ja), ja, tmp_path)
