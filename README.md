# OpenFS-ja

Japanese fingerspelling (指文字) motion generation, built on
[OpenFS](https://github.com/AIRC-KETI/OpenFS) (CVPR 2026). Text in, hand-landmark time series out.
Trained with [ub-MOJI](https://huggingface.co/datasets/kanglabs/ub-MOJI).

> **Status:** refactoring done, no Japanese model trained yet. No weights or derived data are
> published; see [License](#license).

## Install

```bash
uv sync --extra cpu          # or --extra cu124 for CUDA 12.4; dev tools are included by default
uv sync --extra cpu --extra train --extra viz   # more extras: preprocess, demo
```

Run commands with `uv run ...` (e.g. `uv run python scripts/train.py`). Without uv,
`pip install -e ".[train]"` works after installing the PyTorch build you want.

Inference needs only the core install (`torch`, `numpy`, `safetensors`, `huggingface_hub`).

## Generate

```python
from openfs_ja import FingerspellingPipeline

pipe = FingerspellingPipeline.from_pretrained("path/or/username/OpenFS-ja")  # local dir or Hub
motion = pipe("こんにちは", seed=0, ddim_steps=50)  # durations default to the model's config
motion.landmarks  # (T, 21, 3) float32, xy in [-0.5, 0.5]
```

Invalid input (empty, characters outside the vocabulary, too long) raises `ValueError`.
Rendering is separate: `openfs_ja.visualization` (`examples/generate.py`, `examples/app.py`).

### Letter timing

If the model directory holds `duration.json`, the length of every letter and of the gap before
it is predicted from the text (letter, neighbours, position in the word); `speed` sets the tempo
and `frames_per_char` overrides it with fixed lengths. Without the file, lengths are fixed.

```bash
python scripts/train_duration.py <cache dir with manifest.jsonl> <model dir>
```

## Train on ub-MOJI

```bash
# 1. Obtain ub-MOJI yourself (gated, non-commercial) and extract landmarks (resumable)
uv sync --extra cpu --extra train --extra preprocess
uv run python scripts/preprocess_ubmoji.py --root /path/to/ub-MOJI --out cache/ubmoji
# 2. Train (Hydra; CPU/CUDA, optional AMP, resumes from runs/<name>/last.pt)
uv run python scripts/train.py data.root=cache/ubmoji train.out_dir=runs/ja train.device=cuda train.amp=true
```

Output `runs/ja/best/` is a ready-to-load model directory.

To fine-tune from the upstream English generator, convert its checkpoint and pass it as
`init_from`. All weights but the character embedding are reused. Upstream demos use 8 frames per
letter, so resample ub-MOJI (mostly 60 fps) to a similar scale and limit attention (see below):

```bash
uv run python scripts/convert_legacy_checkpoint.py best_model.pth pretrained/english
uv run python scripts/train.py data.root=cache/ubmoji init_from=pretrained/english \
  data.cached.target_fps=15 model.generator.attention_window=1 \
  train.out_dir=runs/ja-ft train.device=cuda train.amp=true
```

`model.generator.attention_window=N` limits each layer to `N` frames on each side (the model then
sees `num_layers * N` frames each way), to keep it from relying on whole memorised words. ub-MOJI
contains few distinct texts, so full attention generalises poorly to new ones.

Training measures the typical letter duration and the gap between letters and stores both in
`config.json`; the pipeline inserts that blank before each letter (`blank_frames=0` disables it).

ub-MOJI notes:

- Vocabulary is the 72 kana classes (`Tokenizer.japanese()`); small kana are rejected.
- Training uses `continuous/` with per-letter segments as frame labels. `isolated/` is cut
  from `continuous/`: never mix them across splits. Splits are by participant.
- MediaPipe handedness assumes mirrored input; set `data.cached.mirrored_input` accordingly.
- Preprocessing extracts two hands per frame and keeps the one whose wrist is highest in the image,
  ignoring hands below `--rest-y 0.8` (`--rest-y -1` turns that off). Some signers rest the other
  hand in view, and the best-scoring hand is sometimes that one rather than the signing hand.
  `--shard I/N` runs N processes in parallel on one `--out`. Per-clip handedness
  comes from the kept hand's majority label; `participants.csv` dominant hand is not used (it
  disagrees with the footage for some signers).
- Per-frame normalisation removes where the hand is, but dakuten (moved sideways), handakuten
  (moved up) and others are told apart by movement. `data.trajectory=true` (the default for
  ub-MOJI) adds it as joint 21: the wrist offset from its clip median, in hand sizes. The pipeline
  returns it as `motion.trajectory` `(T, 2)`, and `save_animation(..., trajectory=...)` draws it.
  It assumes 16:9 footage (`data.cached.aspect`). No cache re-extraction is needed.
- Landmarks are cached raw; per-frame normalisation (which drops hand position/size) is applied
  at load time, so alternatives can be tried. `preprocessing.fps` defaults to 15 (upstream demo).

## Evaluate with a recognizer

Loss alone says little about whether generated motion reads as the intended letters. A
recognizer (pose sequence -> letters) scores it, as in the paper. It is single-hand only: left
hands are mirrored to right at load time, so handedness needs no handling beyond the cache's
per-clip majority label. Upstream's two-hand input and signing-hand detection, and the
frame classifier that cleans attention-derived frame labels, are not ported: ub-MOJI ships
per-letter segments.

```bash
uv run python scripts/train_recognizer.py data.root=cache/ubmoji train.out_dir=runs/recognizer
uv run python scripts/evaluate.py data.root=cache/ubmoji recognizer=runs/recognizer/best \
  generator=runs/ja/best out=eval.json
```

`evaluate.py` reports letter accuracy with bootstrap intervals (by clip, and by signer, the
honest one when generalising to new signers), overall and per signer, for real clips (the
ceiling), the generator given each clip's letter timing, and the generator given only the text.
Pass the same `data.cached.*` overrides used for training. `train.py recognizer=runs/recognizer/best`
selects the best epoch by recognition accuracy instead of validation loss. Check the real-clip
accuracy per signer first: a signer far below the rest points at a preprocessing problem
(wrong hand, mirrored pose), not a model one.

## Model directory format

`config.json`, `model.safetensors`, `tokenizer_config.json`, `vocabulary.json`, `README.md`,
and optionally `duration.json`.
Upstream English checkpoints convert with `scripts/convert_legacy_checkpoint.py`.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

Tests run on CPU without datasets. `tests/baseline/baseline.pt` holds outputs of the original
OpenFS code (upstream commit `0d6fa3f`); the refactored models must reproduce them.
`tests/test_recognition.py` covers the recognizer against a synthetic alphabet. To reproduce the
paper (two-hand recognizer, frame classifier, Chicago/FSBoard pipelines), use the original
repository.

## License

Derived from OpenFS, released under the **OpenFS Non-Commercial Research License**
([LICENSE](LICENSE)): non-commercial research and education only; the copyright notice and
attribution must be retained. ub-MOJI has its own terms (academic research only, no
redistribution). Do not publish weights, landmark caches or generated data trained on it until
you have confirmed that its terms allow it.

## Citation

See [CITATION.cff](CITATION.cff). Please cite OpenFS and ub-MOJI.
