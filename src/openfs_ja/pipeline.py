"""High-level inference API."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .checkpoint import build_diffusion, load_pretrained, resolve_path
from .configuration import ModelConfig
from .data.transforms import TRAJECTORY_SCALE, normalize_hand_torch
from .duration import DurationModel
from .models import EncoderTransformer
from .tokenizer import Tokenizer

MAX_FRAMES = 1023  # frame index 1024 is reserved as the padding position


@dataclass
class Motion:
    """Generated landmark sequence.

    ``landmarks`` is ``(T, 21, 3)``: xy normalised per frame to [-0.5, 0.5], z relative to the
    generator's output (right-hand convention). ``seed`` reproduces this result.

    ``trajectory`` is ``(T, 2)``, how far the hand has moved, in hand sizes (the units of
    ``landmarks``), or ``None`` for a model without it.
    """

    landmarks: np.ndarray
    text: str
    frame_labels: list[int]
    fps: float
    seed: int
    trajectory: np.ndarray | None = None


class FingerspellingPipeline:
    """Text -> fingerspelling landmark time series.

    >>> pipe = FingerspellingPipeline.from_pretrained("path/or/repo-id")
    >>> motion = pipe("text", seed=0)
    """

    def __init__(
        self,
        model: EncoderTransformer,
        tokenizer: Tokenizer,
        config: ModelConfig,
        device: torch.device | str = "cpu",
        duration: DurationModel | None = None,
    ) -> None:
        self.duration = duration
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.config = config

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str | Path,
        device: torch.device | str | None = None,
        revision: str | None = None,
    ) -> FingerspellingPipeline:
        """Load from a local directory or a Hugging Face Hub repo id. ``device=None`` -> CUDA if
        available, else CPU."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        directory = resolve_path(path_or_repo, revision)
        model, tokenizer, config = load_pretrained(directory, device)
        return cls(model, tokenizer, config, device, DurationModel.load(directory))

    @torch.no_grad()
    def __call__(
        self,
        text: str,
        seed: int | None = None,
        frames_per_char: int | Sequence[int] | None = None,
        ddim_steps: int | None = None,
        max_chars: int = 64,
        progress: bool = False,
        blank_frames: int | None = None,
        speed: float = 1.0,
    ) -> Motion:
        """Generate motion for ``text``.

        Args:
            seed: fixes the initial noise (drawn on CPU, so identical on CPU and GPU).
                Random if ``None``; the seed used is returned in the result.
            frames_per_char: frames per character, or one duration per character
                If neither this nor ``blank_frames`` is given, the model's duration model
                predicts both; without one, ``config.preprocessing.frames_per_char``.
            ddim_steps: sampling steps (fewer = faster); defaults to the model config.
            max_chars: upper bound on input length.
            blank_frames: unlabelled frames before each character, where the hand moves between
                letters (default: ``config.preprocessing.blank_frames``; 0 disables).
            speed: signing speed; 2 makes every letter and gap half as long.
        """
        tok = self.tokenizer
        norm = tok.validate(text)
        if len(norm) > max_chars:
            raise ValueError(f"text has {len(norm)} characters; max_chars is {max_chars}")
        if not speed > 0:
            raise ValueError("speed must be positive")
        fps = self.config.preprocessing.fps
        if frames_per_char is None and blank_frames is None and self.duration is not None:
            durations = self.duration.frames(norm, fps, speed)
            durations[1::2] = [max(d, 1) for d in durations[1::2]]  # every letter is shown
            # a zero-length gap has no frames, which frame_labels does not accept
            ids = tok.encode(norm, add_special_tokens=False)
            pairs = [x for i in ids for x in (0, i)]
            labels = [i for i, d in zip(pairs, durations, strict=True) for _ in range(d)]
        else:
            if frames_per_char is None:
                frames_per_char = self.config.preprocessing.frames_per_char
            if blank_frames is None:
                blank_frames = self.config.preprocessing.blank_frames
            if (
                isinstance(blank_frames, bool)
                or not isinstance(blank_frames, int)
                or blank_frames < 0
            ):
                raise ValueError("blank_frames must be a non-negative integer")
            if isinstance(frames_per_char, int):
                frames_per_char = [frames_per_char] * len(norm)
            if len(frames_per_char) != len(norm):
                raise ValueError(f"expected {len(norm)} durations, got {len(frames_per_char)}")
            if any(d < 1 for d in frames_per_char):
                raise ValueError("durations must be >= 1")
            frames_per_char = [max(round(d / speed), 1) for d in frames_per_char]
            if blank_frames:
                blank = max(round(blank_frames / speed), 1)
                durations = [d for letter in frames_per_char for d in (blank, letter)]
                labels = tok.frame_labels(norm, durations, blank_between=True)
            else:
                labels = tok.frame_labels(norm, frames_per_char)
        if len(labels) > MAX_FRAMES:
            raise ValueError(f"sequence would have {len(labels)} frames; maximum is {MAX_FRAMES}")
        if ddim_steps is not None and not 1 <= ddim_steps <= self.config.diffusion.T:
            raise ValueError(f"ddim_steps must be in [1, {self.config.diffusion.T}]")

        if seed is None:
            seed = int(torch.randint(0, 2**31 - 1, (1,)))
        elif isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        generator = torch.Generator().manual_seed(seed)
        overrides = {} if ddim_steps is None else {"ddim_steps": ddim_steps}
        diffusion = build_diffusion(self.config, **overrides).to(self.device)

        frame_label = torch.tensor(labels, dtype=torch.long, device=self.device)[None]
        frame_idx = torch.arange(len(labels), device=self.device)[None]
        pose_dim = self.config.generator.pose_dim
        hand_joints = self.config.preprocessing.num_joints
        njoints = hand_joints + self.config.preprocessing.trajectory
        poses = diffusion.sampling(
            self.model,
            frame_label,
            frame_idx,
            njoints=njoints,
            pose_dim=pose_dim // njoints,
            generator=generator,
            progress=progress,
        )
        out = normalize_hand_torch(poses)[0].cpu().numpy()
        trajectory = None
        if self.config.preprocessing.trajectory:
            trajectory = out[:, hand_joints, :2] / TRAJECTORY_SCALE
        return Motion(
            landmarks=out[:, :hand_joints],
            trajectory=trajectory,
            text=norm,
            frame_labels=labels,
            fps=self.config.preprocessing.fps,
            seed=seed,
        )
