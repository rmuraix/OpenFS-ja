"""ub-MOJI support, tested on a tiny synthetic tree (no real dataset content)."""

import numpy as np
import pytest

from openfs_ja.data import MotionDataset, assert_no_overlap, split_by_group
from openfs_ja.data.adapters import CachedLandmarkAdapter
from openfs_ja.data.adapters.ubmoji import (
    build_sources,
    load_class_map,
    load_participants,
    parse_video_id,
)
from openfs_ja.preprocessing import ClipSource, HandDetection, LandmarkCache, extract_to_cache
from openfs_ja.tokenizer import JAPANESE_CHARS, Tokenizer

CLASSES = "index,class,hiragana\n0,a,あ\n1,ka,か\n2,ma,ま\n3,ga,が\n4,long,ー\n"
TOML = """
["aka_018_202310_t001"]
duration = 1.0
fps = 10.0
[["aka_018_202310_t001".annotations]]
annotation_id = "ann_2"
label = "ka"
label_id = 1
segment = [0.5, 0.9]
[["aka_018_202310_t001".annotations]]
annotation_id = "ann_1"
label = "a"
label_id = 0
segment = [0.1, 0.4]

["missing_007_202310_t001"]
duration = 1.0
fps = 10.0
"""


@pytest.fixture
def root(tmp_path):
    (tmp_path / "classes.csv").write_text(CLASSES, encoding="utf-8")
    (tmp_path / "annotations.toml").write_text(TOML, encoding="utf-8")
    (tmp_path / "participants.csv").write_text(
        "participant_id,dominant_hand\n18,0\n7,1\n", encoding="utf-8"
    )
    v = tmp_path / "continuous" / "videos" / "words"
    v.mkdir(parents=True)
    (v / "aka_018_202310_t001.mp4").write_bytes(b"")
    return tmp_path


def test_japanese_tokenizer_covers_all_72_classes():
    tok = Tokenizer.japanese()
    assert len(JAPANESE_CHARS) == 72 and tok.vocab_size == 73
    assert tok.encode("ガ", add_special_tokens=False) == [tok.char_to_id["が"]]  # katakana
    assert tok.decode(tok.encode("こんにちは")) == "こんにちは"
    for text in ("か\u3099", "か\u309b", "ｶﾞ"):  # combining / spacing / half-width dakuten
        assert tok.encode(text, add_special_tokens=False) == [tok.char_to_id["が"]]
    with pytest.raises(ValueError):
        tok.encode("きゃ")  # small kana are not ub-MOJI classes


def test_build_sources(root):
    assert load_class_map(root)["long"] == "ー"
    assert parse_video_id("aka_018_202310_t001")["participant"] == "018"
    assert load_participants(root)["18"]["dominant_hand"] == "0"
    (src,) = build_sources(root)  # video listed in toml but absent on disk is skipped
    assert src.text == "あか" and src.group == "018"  # sorted by segment start
    assert src.extra["segments"] == [["あ", 0.1, 0.4], ["か", 0.5, 0.9]]


def test_unknown_label_is_an_error(root):
    (root / "classes.csv").write_text("index,class,hiragana\n0,a,あ\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not in classes.csv"):
        build_sources(root)


class Fake:
    name = "fake"

    def __call__(self, frame):
        lm = np.random.default_rng(0).uniform(size=(21, 3)).astype(np.float32)
        return [HandDetection(lm, lm, 0, 0.9)]

    def close(self):
        pass


def test_segments_become_frame_labels(root, tmp_path_factory):
    cache = LandmarkCache(tmp_path_factory.mktemp("cache"))

    def reader(_):  # 10 fps, 10 frames
        for i in range(10):
            yield np.ones((4, 4, 3), np.uint8), i * 100.0

    extract_to_cache(build_sources(root), Fake(), cache, reader)
    tok = Tokenizer.japanese()
    ad = CachedLandmarkAdapter(cache.root, tokenizer=tok)
    a, ka = tok.char_to_id["あ"], tok.char_to_id["か"]
    assert ad[0].frame_label.tolist() == [0, a, a, a, 0, ka, ka, ka, ka, 0]
    item = MotionDataset(ad, tok)[0]
    assert item["frame_label"].tolist() == ad[0].frame_label.tolist()
    assert item["word"] == "あか"


def test_participant_split_has_no_leakage():
    groups = [f"{p:03d}" for p in range(18) for _ in range(5)]
    splits = split_by_group(groups, (0.7, 0.15, 0.15), seed=0)
    assert_no_overlap(groups, splits)
    assert all(len(v) > 0 for v in splits.values())


def test_target_fps_resamples_poses_labels_and_stats(tmp_path):
    cache = LandmarkCache(tmp_path / "cache")
    ramp = np.arange(13, dtype=np.float32)  # x == source frame index, 60 fps

    class Ramp(Fake):
        i = 0

        def __call__(self, frame):
            lm = np.full((21, 3), ramp[self.i], np.float32)
            self.i += 1
            return [HandDetection(lm, lm, 0, 0.9)]

    src = ClipSource("c", "x", "あか", extra={"segments": [["あ", 0.0, 0.1], ["か", 0.1, 0.2]]})
    frames = lambda _p: ((np.zeros((4, 4, 3), np.uint8), i * 1000 / 60) for i in range(13))  # noqa: E731
    extract_to_cache([src], Ramp(), cache, frames)
    tok = Tokenizer.japanese()

    ad = CachedLandmarkAdapter(cache.root, tokenizer=tok, target_fps=15)
    sample = ad[0]
    a, ka = tok.char_to_id["あ"], tok.char_to_id["か"]
    assert sample.poses.dtype == np.float32
    np.testing.assert_allclose(sample.poses[:, 0, 0], [0, 4, 8, 12], atol=1e-4)
    assert sample.frame_label.tolist() == [a, a, ka, 0]
    assert ad.stats() == {"fps": 15.0, "frames_per_char": 2, "blank_frames": 0}
    assert len(CachedLandmarkAdapter(cache.root, tokenizer=tok)[0].poses) == 13  # default
    with pytest.raises(ValueError, match="target_fps"):
        CachedLandmarkAdapter(cache.root, target_fps=0)


def test_stats_measures_the_gap_between_letters(tmp_path):
    cache = LandmarkCache(tmp_path / "cache")
    segments = [["あ", 0.0, 0.2], ["か", 0.4, 0.6], ["ま", 0.9, 1.0]]  # gaps 0.2 s and 0.3 s
    src = ClipSource("c", "x", "あかま", extra={"segments": segments})
    frames = lambda _p: ((np.zeros((4, 4, 3), np.uint8), i * 100.0) for i in range(11))  # noqa: E731
    extract_to_cache([src], Fake(), cache, frames)
    assert CachedLandmarkAdapter(cache.root).stats()["blank_frames"] == 2  # median at 10 fps
    assert CachedLandmarkAdapter(cache.root, target_fps=20).stats()["blank_frames"] == 5
