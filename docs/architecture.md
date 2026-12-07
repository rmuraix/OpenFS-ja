# Architecture

```
src/openfs_ja/
  models/          generator (x0-prediction Transformer), diffusion (DDIM/DDPM), masks, positions
  recognition/     recognizer (+ vendored PyTorch transformer); only for scoring generated motion
  data/            transforms, collate, splits, MotionDataset, adapters/ (dataset-specific I/O)
  preprocessing/   landmark extraction (MediaPipe), missing-data handling, resumable cache
  tokenizer.py     vocabulary, normalisation, frame-wise labels   configuration.py  config.json
  checkpoint.py    save/load model directories                    pipeline.py       inference
  training.py      Trainer                                         evaluation.py     metrics
  visualization.py rendering (optional deps)
```

Dependencies point downwards: `pipeline` → `checkpoint` → `models`/`tokenizer`; `models` know
nothing about datasets, tokenizers or training.

## Equivalence with OpenFS

`EncoderTransformer` and `Diffusion` keep upstream maths and parameter names, so upstream
`state_dict`s load unchanged. Deliberate differences: optional `torch.Generator` for sampling
(noise drawn on CPU), `progress` flag, no `return_middle`, no `Global`/`Word` ablation models
(see upstream).

## Token ids

`0..N-1` vocabulary (0 = EOS), `N` = BOS, `N+1` = PAD (= generator `char_size`). Batches pad
labels with `-100`, poses with `-2`, frame indices with `1024`; `Tokenizer.to_model_labels`
maps label padding to PAD. Attention masks derive from these pad values.

## Data flow

`Adapter` (raw clip) → `MotionDataset` (normalise, mirror left hand, z relative to joint 9,
augment) → `collate_motion` → `Trainer`. Per-frame xy normalisation removes hand position and
size (as upstream); raw landmarks stay available in the cache.

## Landmark cache

`clips/<id>.npz` (`image_landmarks`, `world_landmarks`, `handedness`, `score`, `detected`,
`timestamps_ms`; NaN where undetected) + `manifest.jsonl` (text, group, split, segments).
A clip is done once its manifest line exists, so interrupted runs resume. Swap MediaPipe by
implementing `LandmarkExtractor`.

## Known limits

- Upstream `.npz` files are pickled object arrays and load fully into memory; the cache format
  is lazy.
- Generation evaluation by recognizer accuracy needs a trained recognizer (train it with upstream OpenFS).
- Recognizer/frame-classifier training and the Chicago/FSBoard preprocessing are not ported (not needed for ub-MOJI, whose labels come from annotations); use upstream OpenFS at `0d6fa3f`.
