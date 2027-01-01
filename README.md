# OpenFS-ja

[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue)](https://huggingface.co/rmuraix/OpenFS-ja)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-yellow)](https://huggingface.co/spaces/rmuraix/OpenFS-ja)

Japanese fingerspelling (指文字) motion generation: kana in, hand-landmark time series out.

OpenFS-ja is an independent Japanese adaptation of [OpenFS](https://github.com/AIRC-KETI/OpenFS)
(CVPR 2026), trained on [ub-MOJI](https://huggingface.co/datasets/kanglabs/ub-MOJI).
The OpenFS authors are not involved in it.

For non-commercial research and education only (see [License](#license)).

## Install

```bash
uv sync --extra cu128 --extra viz   # NVIDIA GPU (CUDA 12.8)
uv sync --extra cpu --extra viz     # without a GPU
```

Run commands with `uv run --no-sync`, which keeps the PyTorch build chosen above. Without uv,
use `pip install -e ".[viz]"`.

## Generate

The model is gated: accept its terms on the model page and log in with `hf auth login`.

```python
from openfs_ja import FingerspellingPipeline

pipe = FingerspellingPipeline.from_pretrained("rmuraix/OpenFS-ja")  # uses the GPU if there is one
motion = pipe("こんにちは", seed=0, speed=1.0)
motion.landmarks   # (T, 21, 3): hand shape (MediaPipe joints), scaled to its box in every frame
motion.trajectory  # (T, 2): movement of the wrist, in hand sizes
motion.fps         # 15.0
```

Hiragana and katakana are accepted; small kana (っ, ゃ, ゅ, ょ, ...) are not.

To draw the motion:

```bash
uv run --no-sync python examples/generate.py rmuraix/OpenFS-ja こんにちは out.gif
# web UI (add --extra demo to uv sync)
uv run --no-sync python examples/app.py rmuraix/OpenFS-ja
```

## Train

Get ub-MOJI yourself (gated, academic research only) and `best_model.pth` of the `generator_df`
checkpoint from OpenFS. The released weights use the dataset revision of
[discussion #33](https://huggingface.co/datasets/kanglabs/ub-MOJI/discussions/33)
(`refs/pr/33`, not merged yet).

```bash
uv sync --extra cu128 --extra train --extra preprocess

uv run --no-sync python scripts/preprocess_ubmoji.py --root /path/to/ub-MOJI --out cache/ubmoji
uv run --no-sync python scripts/convert_legacy_checkpoint.py best_model.pth pretrained/english
uv run --no-sync python scripts/train.py data.root=cache/ubmoji init_from=pretrained/english \
  data.cached.target_fps=15 data.cached.max_gap=15 model.generator.attention_window=1 \
  train.out_dir=runs/ja train.device=cuda train.amp=true train.eval_every=10
# predict the length of each letter from the text (writes duration.json)
uv run --no-sync python scripts/train_duration.py cache/ubmoji runs/ja/best
```

`runs/ja/best/` is a model directory that `from_pretrained` loads. `attention_window=1` keeps the
model from memorising whole words.

## Evaluate

```bash
uv run --no-sync python scripts/train_recognizer.py data.root=cache/ubmoji \
  data.cached.target_fps=15 data.cached.max_gap=15 train.out_dir=runs/recognizer
uv run --no-sync python scripts/evaluate.py data.root=cache/ubmoji \
  data.cached.target_fps=15 data.cached.max_gap=15 \
  recognizer=runs/recognizer/best generator=runs/ja/best out=eval.json
```

The recognizer mostly identifies words it has seen, so a high accuracy does not show that the
generated letters are correct.

## Development

```bash
mise run sync && mise run ci
```

## License

[OpenFS Non-Commercial Research License](LICENSE): non-commercial research and education only.
Copyright notices are in [LICENSE](LICENSE). ub-MOJI has its own [terms](https://huggingface.co/datasets/kanglabs/ub-MOJI/blob/main/LICENSE.md)
(academic research only, no redistribution of the data).

## Citation

If you use OpenFS-ja, please cite it together with OpenFS and ub-MOJI (see also
[CITATION.cff](CITATION.cff)).

```bibtex
@software{murai_openfs_ja,
  author = {Murai, Ryota},
  title  = {{OpenFS-ja}: Japanese Fingerspelling Motion Generation},
  year   = {2027},
  url    = {https://github.com/rmuraix/OpenFS-ja},
}

@inproceedings{cha2026openfs,
  author    = {Cha, Junuk and Kim, Jihyeon and Park, Han-Mu},
  title     = {{OpenFS}: Multi-Hand-Capable Fingerspelling Recognition with Implicit Signing-Hand
               Detection and Frame-Wise Letter-Conditioned Synthesis},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026},
}

@misc{ubmoji2025,
  author    = {Kondo, Tamon and Murai, Ryota and Tsuta, Naoto and Kang, Yousun},
  title     = {ub-MOJI},
  year      = {2025},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/kanglabs/ub-MOJI},
}
```
