"""Character tokenizer: vocabulary, normalisation and frame-wise label encoding.

Id layout (identical to upstream OpenFS so upstream checkpoints stay valid)::

    0 .. N-1   vocabulary characters; id 0 is the end-of-sequence symbol
    N          BOS
    N + 1      PAD (also the generator's ``char_size``)
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

ENGLISH_CHARS = "$abcdefghijklmnopqrstuvwxyz .&'@"  # upstream ChicagoFSWild vocabulary
# ub-MOJI classes (classes.csv, v26.09): 71 kana incl. voiced/semi-voiced, plus the long-vowel mark.
# No small kana (ゃゅょっ) exist in the dataset, so they are rejected as out-of-vocabulary.
JAPANESE_CHARS = (
    "あいうえお"
    "かきくけこ"
    "さしすせそ"
    "たちつてと"
    "なにぬねの"
    "はひふへほ"
    "まみむめも"
    "やゆよ"
    "らりるれろ"
    "わをん"
    "がぎぐげご"
    "ざじずぜぞ"
    "だぢづでど"
    "ばびぶべぼ"
    "ぱぴぷぺぽ"
    "ー"
)
IGNORE_LABEL = -100  # padding value of label tensors in collated batches


def _lower(text: str) -> str:
    return text.lower()


def _japanese(text: str) -> str:
    """NFKC, then katakana -> hiragana, so both scripts map to one fingerspelling class."""
    text = text.replace("\u309b", "\u3099").replace("\u309c", "\u309a")  # spacing -> combining
    text = unicodedata.normalize("NFKC", text)
    text = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)
    return text.lower()


NORMALIZERS: dict[str, Callable[[str], str]] = {
    "none": lambda t: t,
    "lower": _lower,
    "japanese": _japanese,
}


@dataclass
class Tokenizer:
    """Maps text to ids and back. ``chars[0]`` is the EOS symbol."""

    chars: list[str]
    normalizer: str = "lower"
    char_to_id: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.normalizer not in NORMALIZERS:
            raise ValueError(
                f"unknown normalizer {self.normalizer!r}; choose from {sorted(NORMALIZERS)}"
            )
        if len(set(self.chars)) != len(self.chars):
            raise ValueError("vocabulary contains duplicate characters")
        if any(len(c) != 1 for c in self.chars):
            raise ValueError("every vocabulary entry must be a single character")
        self.char_to_id = {c: i for i, c in enumerate(self.chars)}

    # ------------------------------------------------------------------ ids
    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @property
    def eos_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return len(self.chars)

    @property
    def pad_id(self) -> int:
        return len(self.chars) + 1

    @classmethod
    def english(cls) -> Tokenizer:
        return cls(list(ENGLISH_CHARS), normalizer="lower")

    @classmethod
    def japanese(cls) -> Tokenizer:
        """ub-MOJI kana classes; id 0 is the EOS placeholder ``$``. Katakana and half-width
        input are normalised to hiragana."""
        return cls(["$", *JAPANESE_CHARS], normalizer="japanese")

    # ------------------------------------------------------------------ text <-> ids
    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return NORMALIZERS[self.normalizer](str(text)).strip()

    def validate(self, text: str) -> str:
        """Return the normalised text, or raise ``ValueError`` if empty or out of vocabulary."""
        norm = self.normalize(text)
        if not norm:
            raise ValueError("input text is empty")
        unknown = sorted({c for c in norm if c not in self.char_to_id or c == self.chars[0]})
        if unknown:
            raise ValueError(f"characters not in vocabulary: {unknown}")
        return norm

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self.char_to_id[c] for c in self.validate(text)]
        return [self.bos_id, *ids, self.eos_id] if add_special_tokens else ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode up to the first EOS; BOS/PAD and out-of-range ids are skipped."""
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if 0 <= i < len(self.chars):
                out.append(self.chars[i])
        return "".join(out)

    # ------------------------------------------------------------------ frame-wise labels
    def frame_labels(
        self, text: str, frames_per_char: int | Sequence[int] = 8, blank_between: bool = False
    ) -> list[int]:
        """One label per frame. ``blank_between`` inserts id 0 segments between letters
        (the upstream ``make_frame_labels`` layout); the default matches the upstream demo.

        With ``blank_between`` durations alternate blank, letter, blank, ... so a list must
        have ``2 * n_chars`` entries.
        """
        ids = self.encode(text, add_special_tokens=False)
        n = len(ids) * (2 if blank_between else 1)
        if isinstance(frames_per_char, int):
            durations = [frames_per_char] * n
        else:
            durations = list(frames_per_char)
            if len(durations) != n:
                raise ValueError(f"expected {n} durations, got {len(durations)}")
        if any(d < 1 for d in durations):
            raise ValueError("durations must be >= 1")
        labels: list[int] = []
        if blank_between:
            for k, d in enumerate(durations):
                labels += [0 if k % 2 == 0 else ids[k // 2]] * d
        else:
            for tok, d in zip(ids, durations, strict=True):
                labels += [tok] * d
        return labels

    def to_model_labels(self, labels):
        """Map collate padding (``IGNORE_LABEL``) to ``pad_id``; works on tensors or arrays."""
        out = labels.clone() if hasattr(labels, "clone") else labels.copy()
        out[out == IGNORE_LABEL] = self.pad_id
        return out

    # ------------------------------------------------------------------ serialisation
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "vocabulary.json").write_text(
            json.dumps({"chars": self.chars}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        cfg = {
            "normalizer": self.normalizer,
            "eos_id": self.eos_id,
            "bos_id": self.bos_id,
            "pad_id": self.pad_id,
        }
        (d / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> Tokenizer:
        d = Path(directory)
        chars = json.loads((d / "vocabulary.json").read_text(encoding="utf-8"))["chars"]
        cfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
        tok = cls(chars, normalizer=cfg["normalizer"])
        if (cfg["bos_id"], cfg["pad_id"]) != (tok.bos_id, tok.pad_id):
            raise ValueError("tokenizer_config.json does not match vocabulary.json")
        return tok
