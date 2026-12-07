"""Record reference outputs of the ORIGINAL OpenFS code.

    git clone https://github.com/AIRC-KETI/OpenFS /tmp/openfs
    git -C /tmp/openfs checkout 0d6fa3f9b5aeaf99171e8c77e89531a22a6fd27
    python tests/baseline/make_baseline.py /tmp/openfs

Writes tests/baseline/baseline.pt. Refactored code must reproduce these values; regenerate
only to add new checks (torch version changes may shift values slightly).
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(sys.argv[1]))  # upstream checkout (provides `lib/`)

from lib.models.diffusion import Diffusion  # noqa: E402
from lib.models.generator_df import EncoderTransformer  # noqa: E402
from lib.models.recognizer import EncoderDecoderTransformer  # noqa: E402
from lib.utils.dataloader import pad_collate_fn  # noqa: E402
from lib.utils.dataset import (  # noqa: E402
    make_frame_labels_wo_zero, normalize, normalize_torch, preprocess_word,
)
from lib.utils.eval import compute_acc  # noqa: E402
from lib.utils.mask import get_batch_attention_mask  # noqa: E402
from lib.utils.pos import positional_encoding_from_idx  # noqa: E402

CHARS = "$abcdefghijklmnopqrstuvwxyz .&'@"
GEN_KW = dict(pose_dim=63, d_model=32, nhead=4, num_layers=2, dim_feedforward=64,
              dropout=0.1, activation="gelu")
REC_KW = dict(input_dim=42, max_len=64, d_model=32, nhead=4, num_layers=2,
              dim_feedforward=64, dropout=0.1, activation="gelu")


def main():
    out = {}
    vocab = {c: i for i, c in enumerate(CHARS)}
    char_size = len(CHARS) + 1

    # --- tokenizer-ish helpers
    out["word_indices"] = preprocess_word("Denver", vocab)[1]
    out["frame_labels"] = make_frame_labels_wo_zero(out["word_indices"], [3] * 6, vocab)

    # --- tensors / transforms
    g = torch.Generator().manual_seed(0)
    pose = torch.randn(2, 5, 21, 3, generator=g)
    out["normalize_torch"] = normalize_torch(pose[..., :2], 0.5)
    out["normalize_np"] = torch.from_numpy(normalize(pose[0, ..., :2].numpy(), 0.5))
    out["posenc"] = positional_encoding_from_idx(torch.arange(6).reshape(2, 3), 32, device="cpu")
    out["mask"] = get_batch_attention_mask(torch.tensor([[1, 2, 33], [1, 33, 33]]), 33)
    padded, pos = pad_collate_fn([np.ones((2, 3)), np.ones((4, 3))], -2)
    out["pad"], out["pad_pos"] = padded, pos
    out["acc"] = torch.tensor(compute_acc(["denvr", "abc"], ["denver", "abd"]), dtype=torch.float64)

    # --- generator + diffusion
    torch.manual_seed(0)
    gen = EncoderTransformer(char_size=char_size, **GEN_KW).eval()
    out["gen_state"] = {k: v.clone() for k, v in gen.state_dict().items()}
    labels = torch.tensor([[1, 1, 2, 2, 3, 3, 33, 33], [4, 4, 5, 5, 6, 6, 7, 7]])
    frame_idx = torch.arange(8).repeat(2, 1)
    frame_idx[0, 6:] = 1024
    poses = torch.randn(2, 8, 21, 3, generator=g)
    with torch.no_grad():
        out["gen_forward"] = gen(torch.tensor([10, 500]), poses, labels, frame_idx)["output"]

    diff = Diffusion(T=1000, schedule_name="cosine", sampling_name="ddim", eta=0, ddim_steps=5)
    out["alpha_bars"] = diff.alpha_bars.clone()
    torch.manual_seed(1)
    with torch.no_grad():
        out["diff_loss"] = diff(gen, poses, labels, frame_idx, get_losses=True)[1]
    torch.manual_seed(2)
    out["ddim_sample"] = diff.sampling(gen, labels, frame_idx)

    # --- recognizer (generation-eval dependency)
    torch.manual_seed(0)
    rec = EncoderDecoderTransformer(char_size=char_size, **REC_KW).eval()
    out["rec_state"] = {k: v.clone() for k, v in rec.state_dict().items()}
    rpose = torch.randn(2, 8, 21, 2, generator=g)
    with torch.no_grad():
        r = rec.generate(rpose, torch.zeros_like(frame_idx), frame_idx, max_len=6,
                         bos_token_id=len(CHARS), eos_token_id=0)
    out["rec_ids"] = r["output_ids"]

    out["inputs"] = dict(labels=labels, frame_idx=frame_idx, poses=poses, rpose=rpose)
    path = os.path.join(os.path.dirname(__file__), "baseline.pt")
    torch.save(out, path)
    print("wrote", path, os.path.getsize(path), "bytes; torch", torch.__version__)


if __name__ == "__main__":
    main()
