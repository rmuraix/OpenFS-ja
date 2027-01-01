"""Model configuration stored next to the weights as ``config.json``."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

FORMAT_VERSION = 1


@dataclass
class GeneratorConfig:
    pose_dim: int = 63  # 21 joints x 3
    d_model: int = 256
    nhead: int = 4
    num_layers: int = 8
    dim_feedforward: int = 1024
    dropout: float = 0.1
    activation: str = "gelu"
    attention_window: int | None = None  # per-layer frames each side; None = full attention


@dataclass
class DiffusionConfig:
    beta_1: float = 1e-4
    beta_T: float = 0.02
    T: int = 1000
    schedule_name: str = "cosine"
    sampling_name: str = "ddim"
    eta: float = 0.0
    ddim_steps: int = 50


@dataclass
class PreprocessingConfig:
    """How the training landmarks were prepared (needed to interpret generated output)."""

    num_joints: int = 21
    landmark_format: str = "mediapipe_hand_21"
    # xy: per-frame min/max centred, scaled to [-0.5, 0.5]; z: relative to joint 9 (as upstream).
    normalization: str = "per_frame_minmax_xy"
    mirror_left_hand: bool = True
    trajectory: bool = False  # an extra joint after the hand holds its movement over the clip
    fps: float = 15.0
    frames_per_char: int = 8  # typical letter duration, used as the generation default
    blank_frames: int = 0  # typical unlabelled gap, inserted before each letter when generating


@dataclass
class ModelConfig:
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    model_version: str = "0.1.0"
    format_version: int = FORMAT_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        if d.get("format_version", FORMAT_VERSION) > FORMAT_VERSION:
            raise ValueError("config.json was written by a newer openfs_ja")
        return cls(
            generator=GeneratorConfig(**d.get("generator", {})),
            diffusion=DiffusionConfig(**d.get("diffusion", {})),
            preprocessing=PreprocessingConfig(**d.get("preprocessing", {})),
            model_version=d.get("model_version", "0.1.0"),
            format_version=d.get("format_version", FORMAT_VERSION),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ModelConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
