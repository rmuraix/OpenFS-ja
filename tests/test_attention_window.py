"""Local attention: bounded context, padding safety and config round trip."""

import pytest
import torch

from openfs_ja.checkpoint import build_generator, load_pretrained, save_pretrained
from openfs_ja.configuration import GeneratorConfig, ModelConfig
from openfs_ja.tokenizer import Tokenizer

TOK = Tokenizer.japanese()


def config(window):
    return ModelConfig(
        generator=GeneratorConfig(
            d_model=32, num_layers=3, dim_feedforward=64, attention_window=window
        )
    )


def inputs(length=30):
    torch.manual_seed(0)
    return (
        torch.tensor([5]),
        torch.randn(1, length, 21, 3),
        torch.randint(1, 70, (1, length)),
        torch.arange(length)[None],
    )


@pytest.mark.parametrize("training", [False, True])
def test_output_depends_only_on_the_receptive_field(training):
    cfg = config(2)  # 3 layers x 2 = 6 frames each way
    cfg.generator.dropout = 0.0
    model = build_generator(cfg, TOK).train(training)
    t, poses, labels, idx = inputs()
    far, near = labels.clone(), labels.clone()
    far[0, 17:] = 71  # all further than 6 frames from frame 10
    near[0, 16] = 71  # exactly 6 frames away
    poses_far = poses.clone()
    poses_far[0, 17:] += 1.0
    with torch.no_grad():
        base = model(t, poses, labels, idx)["output"]
        torch.testing.assert_close(model(t, poses_far, far, idx)["output"][0, 10], base[0, 10])
        assert not torch.allclose(model(t, poses, near, idx)["output"][0, 10], base[0, 10])


@pytest.mark.parametrize("training", [False, True])
def test_padding_does_not_change_or_break_valid_frames(training):
    cfg = config(1)
    cfg.generator.dropout = 0.0
    model = build_generator(cfg, TOK).train(training)
    t, poses, labels, idx = inputs(8)
    pad = 20  # far more than the window: some padded frames see no valid frame at all
    poses_p = torch.cat([poses, torch.full((1, pad, 21, 3), -2.0)], dim=1)
    labels_p = torch.cat([labels, torch.full((1, pad), TOK.pad_id)], dim=1)
    idx_p = torch.cat([idx, torch.full((1, pad), 1024)], dim=1)
    out = model(t, poses_p, labels_p, idx_p)["output"]
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[:, :8], model(t, poses, labels, idx)["output"])


def test_window_is_saved_and_adds_no_parameters(tmp_path):
    local, full = build_generator(config(2), TOK), build_generator(config(None), TOK)
    assert local.state_dict().keys() == full.state_dict().keys()
    save_pretrained(tmp_path, local, TOK, config(2))
    assert load_pretrained(tmp_path)[0].attention_window == 2
    with pytest.raises(ValueError):
        build_generator(config(0), TOK)
