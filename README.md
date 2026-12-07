# OpenFS-ja

Japanese fingerspelling (指文字) motion generation, built on
[OpenFS](https://github.com/AIRC-KETI/OpenFS) (CVPR 2026). Text in, hand-landmark time series out.
Trained with [ub-MOJI](https://huggingface.co/datasets/kanglabs/ub-MOJI).

> **Status:** refactoring done, no Japanese model trained yet. No weights or derived data are
> published; see [License](#license).

## Install

```bash
uv venv --python 3.10 && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
uv pip install -e ".[train,viz,dev]"      # extras: train, preprocess, viz, demo, dev
```

Inference needs only the core install (`torch`, `numpy`, `safetensors`, `huggingface_hub`).

## Generate

```python
from openfs_ja import FingerspellingPipeline

pipe = FingerspellingPipeline.from_pretrained("path/or/username/OpenFS-ja")  # local dir or Hub
motion = pipe("こんにちは", seed=0, frames_per_char=8, ddim_steps=50)
motion.landmarks   # (T, 21, 3) float32, xy in [-0.5, 0.5]
```

Invalid input (empty, characters outside the vocabulary, too long) raises `ValueError`.
Rendering is separate: `openfs_ja.visualization` (`examples/generate.py`, `examples/app.py`).

## Train on ub-MOJI

```bash
# 1. Obtain ub-MOJI yourself (gated, non-commercial) and extract landmarks (resumable)
uv pip install -e ".[preprocess]"
python scripts/preprocess_ubmoji.py --root /path/to/ub-MOJI --out cache/ubmoji
# 2. Train (Hydra; CPU/CUDA, optional AMP, resumes from runs/<name>/last.pt)
python scripts/train.py data.root=cache/ubmoji train.out_dir=runs/ja train.device=cuda train.amp=true
```

Output `runs/ja/best/` is a ready-to-load model directory. Splits are by participant.
Details: [docs/architecture.md](docs/architecture.md), [docs/ubmoji.md](docs/ubmoji.md).

## Model directory format

`config.json`, `model.safetensors`, `tokenizer_config.json`, `vocabulary.json`, `README.md`.
Upstream English checkpoints convert with `scripts/convert_legacy_checkpoint.py`.

## Development

```bash
ruff check . && ruff format --check . && pytest
```

Tests run on CPU without datasets. `tests/baseline/baseline.pt` holds outputs of the original
OpenFS code; the refactored models must reproduce them. The original code is kept in
[`legacy/`](legacy/) (with its README) for reproducing the paper.

## License

Derived from OpenFS, released under the **OpenFS Non-Commercial Research License**
([LICENSE](LICENSE)): non-commercial research and education only; the copyright notice and
attribution must be retained. ub-MOJI has its own terms (academic research only, no
redistribution). Do not publish weights, landmark caches or generated data trained on it until
you have confirmed that its terms allow it.

## Citation

See [CITATION.cff](CITATION.cff). Please cite OpenFS and ub-MOJI.
