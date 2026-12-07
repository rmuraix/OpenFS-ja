"""New models must reproduce outputs recorded from the original OpenFS code."""

from pathlib import Path

import pytest
import torch

from openfs_ja.models import Diffusion, EncoderTransformer
from openfs_ja.models.masks import get_batch_attention_mask
from openfs_ja.models.positional import positional_encoding_from_idx
from openfs_ja.recognition import EncoderDecoderTransformer

GEN_KW = dict(
    pose_dim=63,
    d_model=32,
    nhead=4,
    num_layers=2,
    dim_feedforward=64,
    dropout=0.1,
    activation="gelu",
)
REC_KW = dict(
    input_dim=42,
    max_len=64,
    d_model=32,
    nhead=4,
    num_layers=2,
    dim_feedforward=64,
    dropout=0.1,
    activation="gelu",
)
CHAR_SIZE = 33  # len("$abc...@") + 1


@pytest.fixture(scope="module")
def base():
    return torch.load(Path(__file__).parent / "baseline" / "baseline.pt")


@pytest.fixture(scope="module")
def gen(base):
    m = EncoderTransformer(char_size=CHAR_SIZE, **GEN_KW)
    m.load_state_dict(base["gen_state"])  # upstream checkpoint keys load unchanged
    return m.eval()


def test_positional_and_mask(base):
    pe = positional_encoding_from_idx(torch.arange(6).reshape(2, 3), 32)
    torch.testing.assert_close(pe, base["posenc"])
    mask = get_batch_attention_mask(torch.tensor([[1, 2, 33], [1, 33, 33]]), 33)
    assert torch.equal(mask, base["mask"])


def test_generator_forward(base, gen):
    i = base["inputs"]
    with torch.no_grad():
        out = gen(torch.tensor([10, 500]), i["poses"], i["labels"], i["frame_idx"])["output"]
    assert out.shape == (2, 8, 21, 3) and out.dtype == torch.float32
    torch.testing.assert_close(out, base["gen_forward"], atol=1e-6, rtol=1e-5)


def test_diffusion_schedule_loss_and_ddim(base, gen):
    i = base["inputs"]
    diff = Diffusion(ddim_steps=5)
    torch.testing.assert_close(diff.alpha_bars, base["alpha_bars"])
    torch.manual_seed(1)
    with torch.no_grad():
        loss = diff(gen, i["poses"], i["labels"], i["frame_idx"], get_losses=True)[1]
    torch.testing.assert_close(loss, base["diff_loss"], atol=1e-6, rtol=1e-5)
    torch.manual_seed(2)
    sample = diff.sampling(gen, i["labels"], i["frame_idx"], progress=False)
    torch.testing.assert_close(sample, base["ddim_sample"], atol=1e-5, rtol=1e-4)


def test_sampling_generator_is_reproducible(base, gen):
    i = base["inputs"]
    diff = Diffusion(ddim_steps=3)
    a = diff.sampling(
        gen, i["labels"], i["frame_idx"], generator=torch.Generator().manual_seed(7), progress=False
    )
    b = diff.sampling(
        gen, i["labels"], i["frame_idx"], generator=torch.Generator().manual_seed(7), progress=False
    )
    assert torch.equal(a, b)


def test_ddpm_and_eta_paths_run(base, gen):
    i = base["inputs"]
    g = torch.Generator().manual_seed(0)
    out = Diffusion(T=10, sampling_name="ddpm").sampling(
        gen, i["labels"], i["frame_idx"], generator=g, progress=False
    )
    assert torch.isfinite(out).all()
    out = Diffusion(eta=1.0, ddim_steps=3).sampling(
        gen, i["labels"], i["frame_idx"], generator=g, progress=False
    )
    assert torch.isfinite(out).all()


def test_recognizer_generate(base):
    rec = EncoderDecoderTransformer(char_size=CHAR_SIZE, **REC_KW)
    rec.load_state_dict(base["rec_state"])
    rec.eval()
    i = base["inputs"]
    with torch.no_grad():
        ids = rec.generate(
            i["rpose"],
            torch.zeros_like(i["frame_idx"]),
            i["frame_idx"],
            max_len=6,
            bos_token_id=32,
            eos_token_id=0,
        )["output_ids"]
    assert torch.equal(ids, base["rec_ids"])
