"""Hand landmark extraction. Raw outputs only: no normalisation happens here."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

NUM_JOINTS = 21
LEFT, RIGHT, MISSING = 0, 1, -1  # handedness codes as stored (MediaPipe label order)


@dataclass
class HandDetection:
    """One detected hand in one frame."""

    image_landmarks: np.ndarray  # (21, 3) x,y in [0,1] of the image, z relative depth
    world_landmarks: np.ndarray  # (21, 3) metres, origin near the hand centre
    handedness: int  # LEFT / RIGHT, the detector's label (see MediaPipe note on mirroring)
    score: float


class LandmarkExtractor(Protocol):
    """Pose-estimator interface; replace MediaPipe (e.g. by WiLoR) by implementing this."""

    name: str

    def __call__(self, frame_rgb: np.ndarray) -> list[HandDetection]: ...

    def close(self) -> None: ...


@dataclass
class ClipLandmarks:
    """Raw per-frame landmarks of one clip. Missing frames hold NaN and ``detected == False``."""

    image_landmarks: np.ndarray  # (T, 21, 3) float32
    world_landmarks: np.ndarray  # (T, 21, 3) float32
    handedness: np.ndarray  # (T,) int8, MISSING where not detected
    score: np.ndarray  # (T,) float32
    detected: np.ndarray  # (T,) bool
    timestamps_ms: np.ndarray  # (T,) float64

    def __len__(self) -> int:
        return len(self.detected)


class MediaPipeHands:
    """MediaPipe Hands (legacy ``solutions`` API; install ``openfs-ja[preprocess]``).

    MediaPipe assumes a mirrored (selfie) image when labelling handedness; the label is stored
    as-is and interpreted when the data is loaded (``mirrored_input`` in the cache adapter).
    """

    name = "mediapipe_hands"

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        static_image_mode: bool = False,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as e:
            raise ImportError("install with: pip install 'openfs-ja[preprocess]'") from e
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
        )

    def __call__(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        res = self._hands.process(frame_rgb)
        if not res.multi_hand_landmarks:
            return []
        out = []
        for lm, world, hd in zip(
            res.multi_hand_landmarks,
            res.multi_hand_world_landmarks,
            res.multi_handedness,
            strict=True,
        ):
            cls = hd.classification[0]
            out.append(
                HandDetection(
                    image_landmarks=np.array([[p.x, p.y, p.z] for p in lm.landmark], np.float32),
                    world_landmarks=np.array([[p.x, p.y, p.z] for p in world.landmark], np.float32),
                    handedness=LEFT if cls.label == "Left" else RIGHT,
                    score=float(cls.score),
                )
            )
        return out

    def close(self) -> None:
        self._hands.close()


def _wrist_y(det: HandDetection) -> float:
    return float(det.image_landmarks[0, 1])


def extract_clip(
    frames: Iterable[tuple[np.ndarray, float]],
    extractor: LandmarkExtractor,
    select: str = "score",
    rest_y: float | None = None,
) -> ClipLandmarks:
    """Run ``extractor`` over ``(rgb_frame, timestamp_ms)`` pairs (streamed, one frame in memory
    at a time); keep one hand per frame.

    Args:
        select: ``"score"`` keeps the highest-scoring hand; ``"raised"`` keeps the hand whose
            wrist is highest in the image (smallest y). The signing hand is held up while the
            other one rests, and a resting hand can score higher than the signing hand, so use
            ``"raised"`` with an extractor that returns two hands (``max_num_hands=2``).
        rest_y: hands whose wrist is lower than this (image y, 0 = top, 1 = bottom) are
            treated as resting and ignored; a frame without any other hand is then missing.
    """
    if select not in ("score", "raised"):
        raise ValueError("select must be 'score' or 'raised'")
    img, wld, hand, score, ts = [], [], [], [], []
    nan = np.full((NUM_JOINTS, 3), np.nan, np.float32)
    for frame, t in frames:
        dets = extractor(frame)
        if rest_y is not None:
            dets = [d for d in dets if _wrist_y(d) <= rest_y]
        if select == "score":
            best = max(dets, key=lambda d: d.score, default=None)
        else:
            best = min(dets, key=_wrist_y, default=None)
        img.append(nan if best is None else best.image_landmarks)
        wld.append(nan if best is None else best.world_landmarks)
        hand.append(MISSING if best is None else best.handedness)
        score.append(0.0 if best is None else best.score)
        ts.append(t)
    if not img:
        raise ValueError("no frames to process")
    return ClipLandmarks(
        image_landmarks=np.stack(img).astype(np.float32),
        world_landmarks=np.stack(wld).astype(np.float32),
        handedness=np.array(hand, np.int8),
        score=np.array(score, np.float32),
        detected=np.array([h != MISSING for h in hand]),
        timestamps_ms=np.array(ts, np.float64),
    )


def read_frames(path: str | Path) -> Iterator[tuple[np.ndarray, float]]:
    """Yield ``(rgb_frame, timestamp_ms)`` from a video file or a directory of images."""
    import cv2

    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files:
            raise FileNotFoundError(f"no images in {p}")
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is None:
                raise OSError(f"cannot read {f}")
            yield cv2.cvtColor(img, cv2.COLOR_BGR2RGB), float(i)  # index as pseudo-timestamp
        return
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise OSError(f"cannot open video {p}")
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(img, cv2.COLOR_BGR2RGB), float(cap.get(cv2.CAP_PROP_POS_MSEC))
    finally:
        cap.release()
