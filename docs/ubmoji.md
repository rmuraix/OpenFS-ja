# ub-MOJI notes

Dataset: <https://huggingface.co/datasets/kanglabs/ub-MOJI> (v26.09 layout). Gated, academic
non-commercial use, no redistribution. Cite it (see `CITATION.cff`).

- **Classes:** 72 single kana from `classes.csv` (incl. voiced/semi-voiced and `ー`) =
  `Tokenizer.japanese()`. Small kana (ゃゅょっ) are not in the data and are rejected.
- **Training data:** `continuous/` videos (sequences, words) with per-letter `segment` times →
  frame-wise labels; frames outside segments are label 0 (blank).
- **Leakage:** `isolated/` clips are cut from `continuous/`. Do not mix them across splits;
  split by `participant_id` (done by `scripts/preprocess_ubmoji.py`).
- **Hand:** handedness comes from the detector; MediaPipe assumes mirrored input, so labels are
  swapped for normal footage (`mirrored_input`). `participants.csv` has `dominant_hand`; check
  that signers use their dominant hand before relying on `hand: auto`.
- **Open questions:** target fps (`preprocessing.fps`, default 15 is from upstream demos),
  whether per-frame normalisation suits kana whose meaning depends on hand orientation
  (landmarks are cached raw, so alternatives can be tried), per-letter duration modelling
  (currently a fixed `frames_per_char`).
- **Faces:** some participants declined face visibility (`face_visibility=0`); landmark-only
  outputs avoid showing faces, but do not publish source frames.
