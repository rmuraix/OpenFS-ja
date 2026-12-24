import json

import numpy as np
import pytest

from openfs_ja.data import MotionDataset
from openfs_ja.data.adapters import CachedLandmarkAdapter
from openfs_ja.preprocessing import (
    ClipSource,
    HandDetection,
    LandmarkCache,
    extract_clip,
    extract_to_cache,
    fill_missing,
    mirror_x,
    to_pixel_coords,
)
from openfs_ja.tokenizer import Tokenizer


class FakeExtractor:
    """Detects a hand in every frame whose mean intensity is > 0; handedness from frame[0,0,0]."""

    name = "fake"

    def __init__(self):
        self.calls = 0

    def __call__(self, frame):
        self.calls += 1
        if frame.mean() == 0:
            return []
        rng = np.random.default_rng(int(frame.mean()))
        lm = rng.uniform(size=(21, 3)).astype(np.float32)
        return [
            HandDetection(lm, lm * 0.1, int(frame[0, 0, 0] > 100), 0.9),
            HandDetection(lm + 5, lm, 0, 0.1),  # lower score: must be ignored
        ]

    def close(self):
        pass


def frames_of(values, hand_marker=0):
    def reader(_path):
        for i, v in enumerate(values):
            f = np.full((4, 4, 3), v, np.uint8)
            f[0, 0, 0] = hand_marker if v else 0
            yield f, i * 33.3

    return reader


def test_extract_clip_keeps_best_hand_and_marks_missing():
    clip = extract_clip(frames_of([10, 0, 12])("x"), FakeExtractor())
    assert clip.image_landmarks.shape == (3, 21, 3)
    assert clip.detected.tolist() == [True, False, True]
    assert np.isnan(clip.image_landmarks[1]).all() and clip.handedness[1] == -1
    assert clip.image_landmarks[0].max() <= 1  # not the +5 decoy


class TwoHands:
    """Signing hand (raised, label 1, low score) and a resting hand (wrist at the bottom)."""

    name = "two"

    def __init__(self, signing_visible=True):
        self.signing_visible = signing_visible

    def __call__(self, frame):
        def hand(wrist_y, label, score):
            lm = np.full((21, 3), 0.5, np.float32)
            lm[0, 1] = wrist_y
            return HandDetection(lm, lm, label, score)

        out = [hand(0.9, 0, 0.99)]  # resting hand scores higher
        if self.signing_visible:
            out.append(hand(0.4, 1, 0.8))
        return out


def test_extract_clip_raised_picks_the_signing_hand():
    frames = frames_of([10, 10, 10])("x")
    assert extract_clip(frames, TwoHands()).handedness.tolist() == [0, 0, 0]  # default: score
    clip = extract_clip(frames_of([10, 10, 10])("x"), TwoHands(), select="raised")
    assert clip.handedness.tolist() == [1, 1, 1]
    assert clip.image_landmarks[:, 0, 1].tolist() == pytest.approx([0.4] * 3)


def test_extract_clip_rest_y_drops_frames_with_only_a_resting_hand():
    kwargs = dict(select="raised", rest_y=0.8)
    clip = extract_clip(frames_of([10, 10])("x"), TwoHands(signing_visible=False), **kwargs)
    assert not clip.detected.any()
    clip = extract_clip(frames_of([10, 10])("x"), TwoHands(), **kwargs)
    assert clip.detected.all() and clip.handedness.tolist() == [1, 1]
    with pytest.raises(ValueError):
        extract_clip(frames_of([10])("x"), TwoHands(), select="bogus")


def test_fill_missing():
    lm = np.zeros((5, 2, 3), np.float32)
    lm[1], lm[3] = 1.0, 3.0
    lm[[0, 2, 4]] = np.nan
    out, ok = fill_missing(lm, np.array([0, 1, 0, 1, 0], bool))
    assert ok and np.isfinite(out).all()
    assert out[2, 0, 0] == pytest.approx(2.0) and out[0, 0, 0] == 1.0 and out[4, 0, 0] == 3.0
    assert not fill_missing(lm, np.zeros(5, bool))[1]
    assert not fill_missing(lm, np.array([1, 0, 0, 0, 1], bool), max_gap=2)[1]


def test_coordinate_helpers():
    lm = np.array([[[0.25, 0.5, 0.1]]], np.float32)
    np.testing.assert_allclose(to_pixel_coords(lm, 100, 50), [[[25, 25, 10]]])
    np.testing.assert_allclose(mirror_x(lm)[..., 0], 0.75)
    assert lm[0, 0, 0] == 0.25  # input untouched


def sources(n=3):
    return [ClipSource(f"c{i}", f"p{i}", "ab", group=f"s{i % 2}", split="train") for i in range(n)]


def test_cache_is_resumable_and_skips_done(tmp_path):
    cache = LandmarkCache(tmp_path)
    ext = FakeExtractor()
    first = extract_to_cache(sources(2), ext, cache, frames_of([5, 6, 7]))
    assert first == {"done": 2, "skipped": 0, "failed": 0}
    calls = ext.calls
    again = extract_to_cache(sources(3), ext, cache, frames_of([5, 6, 7]))
    assert again == {"done": 1, "skipped": 2, "failed": 0}
    assert ext.calls == calls + 3  # only the new clip was processed
    assert len(cache.records()) == 3


def test_cache_survives_interrupted_write_and_bad_clips(tmp_path):
    cache = LandmarkCache(tmp_path)
    (tmp_path / "clips" / "c0.npz").write_bytes(b"garbage")  # torn file, no manifest line

    def reader(path):
        if path == "p1":
            raise OSError("cannot open")
        yield from frames_of([5, 6])(path)

    counts = extract_to_cache(sources(2), FakeExtractor(), cache, reader)
    assert counts == {"done": 1, "skipped": 0, "failed": 1}
    assert cache.load("c0").detected.all()
    fail = json.loads((tmp_path / "failures.jsonl").read_text().splitlines()[0])
    assert fail["id"] == "c1" and "cannot open" in fail["error"]


def test_cache_rejects_unsafe_ids(tmp_path):
    with pytest.raises(ValueError):
        LandmarkCache(tmp_path).clip_path("../evil")


def test_raw_arrays_are_kept_without_pickle(tmp_path):
    cache = LandmarkCache(tmp_path)
    extract_to_cache(sources(1), FakeExtractor(), cache, frames_of([5, 0, 7]))
    with np.load(tmp_path / "clips" / "c0.npz", allow_pickle=False) as z:
        assert {"image_landmarks", "world_landmarks", "handedness", "score", "detected",
                "timestamps_ms"} <= set(z.files)  # fmt: skip
        assert np.isnan(z["image_landmarks"][1]).all()  # un-normalised, gaps preserved


def test_cached_adapter_feeds_dataset(tmp_path):
    cache = LandmarkCache(tmp_path)
    srcs = sources(3)
    srcs[2].split = "val"
    extract_to_cache(srcs, FakeExtractor(), cache, frames_of([5, 0, 7, 9], hand_marker=200))
    ad = CachedLandmarkAdapter(tmp_path, split="train")
    assert len(ad) == 2 and ad.groups == ["s0", "s1"]
    s = ad[0]
    assert np.isfinite(s.poses).all() and s.poses.shape == (4, 21, 3)
    # detector label is RIGHT; for un-mirrored footage MediaPipe's labels are swapped -> left hand
    assert s.is_left is True
    assert CachedLandmarkAdapter(tmp_path, mirrored_input=True)[0].is_left is False
    assert CachedLandmarkAdapter(tmp_path, hand="right")[0].is_left is False
    ds = MotionDataset(ad, Tokenizer(["$", "a", "b"]))
    assert ds[0]["frame_label"].tolist() == [1, 1, 2, 2]
    assert CachedLandmarkAdapter(tmp_path, min_detected_ratio=0.9).records == []
    with pytest.raises(ValueError):
        CachedLandmarkAdapter(tmp_path, hand="both")


def test_long_gaps_are_filtered_up_front_and_stats(tmp_path):
    cache = LandmarkCache(tmp_path)
    src = [
        ClipSource("gappy", "p", "ab", extra={"segments": [["a", 0.0, 0.2], ["b", 0.2, 0.4]]}),
        ClipSource("ok", "p", "ab", extra={"segments": [["a", 0.0, 0.2], ["b", 0.2, 0.4]]}),
    ]

    def reader(path):
        # 30 frames at 100 fps (10 ms steps); the gappy clip loses frames 5..14
        for i in range(30):
            gap = path == "p" and 5 <= i < 15 and reader.name == "gappy"
            yield np.full((4, 4, 3), 0 if gap else 1, np.uint8), i * 10.0

    reader.name = "gappy"
    extract_to_cache(src[:1], FakeExtractor(), cache, reader)
    reader.name = "ok"
    extract_to_cache(src[1:], FakeExtractor(), cache, reader)
    rec = {r["id"]: r for r in cache.records()}
    assert rec["gappy"]["max_gap_len"] == 10 and rec["ok"]["max_gap_len"] == 0
    assert rec["ok"]["fps"] == pytest.approx(100.0)

    ad = CachedLandmarkAdapter(tmp_path, max_gap=5)
    assert [r["id"] for r in ad.records] == ["ok"]  # dropped at init, never crashes training
    MotionDataset(ad, Tokenizer(["$", "a", "b"]))[0]
    assert ad.stats() == {"fps": 100.0, "frames_per_char": 20, "blank_frames": 0}
