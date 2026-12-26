"""Pose transforms shared by all datasets (numpy; ``(T, J, D)`` arrays)."""

from __future__ import annotations

import numpy as np
import torch

MIDDLE_MCP = 9  # joint whose depth z is subtracted (MediaPipe hand index)
HAND_JOINTS = 21  # joints beyond these (the trajectory) are not part of the hand shape
# The model stores the trajectory at this fraction of hand sizes, to match the range of the shape.
TRAJECTORY_SCALE = 0.5


def hand_trajectory(xy: np.ndarray, aspect: float, limit: float = 3.0) -> np.ndarray:
    """Where the hand is over a clip, which per-frame :func:`normalize` throws away.

    Args:
        xy: raw image coordinates ``(T, 21, 2)``, x and y each normalised by the frame size.
        aspect: frame width / height, so both axes are measured in the same unit.
        limit: offsets are clipped to this many hand sizes (hand entering or leaving).

    Returns ``(T, 2)``: wrist offset from its median position over the clip, in units of the
    clip's median hand size (longer side of the joint bounding box). Not mirrored.
    """
    pts = np.array(xy, dtype=np.float32) * np.array([aspect, 1.0], dtype=np.float32)
    size = float(np.median((pts.max(axis=1) - pts.min(axis=1)).max(axis=1)))
    wrist = pts[:, 0]
    return np.clip((wrist - np.median(wrist, axis=0)) / (size + 1e-6), -limit, limit)


def append_trajectory(poses: np.ndarray, trajectory: np.ndarray, is_left: bool) -> np.ndarray:
    """Add the trajectory to prepared ``(T, 21, D)`` poses as joint 21, ``(x, y[, 0])``."""
    joint = np.zeros((len(poses), 1, poses.shape[-1]), dtype=np.float32)
    joint[:, 0, :2] = np.asarray(trajectory, dtype=np.float32) * TRAJECTORY_SCALE
    if is_left:
        joint[..., 0] *= -1
    return np.concatenate([poses, joint], axis=1)


def normalize_hand_torch(poses: torch.Tensor) -> torch.Tensor:
    """Per-frame xy normalisation of the hand joints of ``(B, T, J, D)``; others are kept."""
    out = poses.clone()
    out[:, :, :HAND_JOINTS, :2] = normalize_torch(poses[:, :, :HAND_JOINTS, :2], 0.5)
    return out


def normalize(hand_pose: np.ndarray, normalize_value: float = 0.5) -> np.ndarray:
    """Per-frame centre on the joint bounding box; scale so max |coord| equals ``normalize_value``.

    Note: removes the hand's absolute position and size within each frame, as upstream does.
    """
    mins = hand_pose.min(axis=1, keepdims=True)
    maxs = hand_pose.max(axis=1, keepdims=True)
    hand_pose = hand_pose - (mins + maxs) / 2
    hand_pose = hand_pose / (np.abs(hand_pose).max(axis=1, keepdims=True) + 1e-6)
    return hand_pose * normalize_value


def normalize_torch(hand_pose: torch.Tensor, normalize_value: float = 0.5) -> torch.Tensor:
    """Torch version of :func:`normalize` for ``(B, T, J, D)`` tensors (joint axis = 2)."""
    mins = hand_pose.min(dim=2, keepdim=True).values
    maxs = hand_pose.max(dim=2, keepdim=True).values
    hand_pose = hand_pose - (mins + maxs) / 2
    hand_pose = hand_pose / (hand_pose.abs().max(dim=2, keepdim=True).values + 1e-6)
    return hand_pose * normalize_value


def prepare_poses(poses: np.ndarray, is_left: bool, normalize_value: float = 0.5) -> np.ndarray:
    """Training/inference convention: normalised xy, left hand mirrored to right, z relative to
    joint 9. Expects ``(T, 21, 3)``; returns a new float32 array."""
    poses = np.array(poses, dtype=np.float32)
    poses[..., :2] = normalize(poses[..., :2], normalize_value)
    if is_left:
        poses[..., 0] *= -1  # mirror into the right-hand convention (not temporal order)
    poses[:, :, 2] -= poses[:, MIDDLE_MCP : MIDDLE_MCP + 1, 2]
    return poses


def _resample_axis0(x: np.ndarray, out_len: int, order: int) -> np.ndarray:
    """Align-corners resampling along axis 0 (matches ``scipy.ndimage.zoom``, order 0 or 1)."""
    n = len(x)
    if n == 0:
        raise ValueError("cannot resample an empty sequence")
    pos = np.arange(out_len) * ((n - 1) / (out_len - 1)) if out_len > 1 else np.zeros(1)
    if order == 0:
        return x[np.clip(np.floor(pos + 0.5).astype(int), 0, n - 1)]
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo).reshape(-1, *([1] * (x.ndim - 1)))
    return (x[lo] * (1 - w) + x[hi] * w).astype(x.dtype)


def resample_pose_and_label(
    pose: np.ndarray,
    frame_label: np.ndarray | None,
    rng: np.random.Generator,
    rate_range: tuple[float, float] = (0.5, 1.5),
) -> tuple[np.ndarray, np.ndarray | None]:
    """Random temporal speed change; labels use nearest-neighbour so they stay valid ids."""
    rate = rng.uniform(*rate_range)
    out_len = max(1, int(round(len(pose) * rate)))
    pose = _resample_axis0(pose, out_len, order=1)
    if frame_label is not None:
        frame_label = _resample_axis0(np.asarray(frame_label), out_len, order=0)
    return pose, frame_label


def affine_pose(
    pose: np.ndarray,
    rng: np.random.Generator,
    scale_range=(0.8, 1.2),
    shear_range=(-0.2, 0.2),
    degree_range=(-30, 30),
    shift_range=(-0.1, 0.1),
) -> np.ndarray:
    """Random scale / shear / rotation / shift of ``(T, J, 3)`` poses."""
    scale = np.diag(rng.uniform(*scale_range, size=3)).astype(np.float32)
    shear = np.eye(3, dtype=np.float32)
    shear[0, 1] = rng.uniform(*shear_range)
    shear[0, 2] = rng.uniform(*shear_range)
    shear[1, 2] = rng.uniform(*shear_range)

    a = np.radians(rng.uniform(*degree_range, size=3))
    rx = np.array([[1, 0, 0], [0, np.cos(a[0]), -np.sin(a[0])], [0, np.sin(a[0]), np.cos(a[0])]])
    ry = np.array([[np.cos(a[1]), 0, np.sin(a[1])], [0, 1, 0], [-np.sin(a[1]), 0, np.cos(a[1])]])
    rz = np.array([[np.cos(a[2]), -np.sin(a[2]), 0], [np.sin(a[2]), np.cos(a[2]), 0], [0, 0, 1]])
    rot = (rz @ ry @ rx).astype(np.float32)

    mat = rot @ shear @ scale
    shift = rng.uniform(*shift_range, size=(1, 1, 3)).astype(np.float32)
    return np.einsum("tjc,cd->tjd", pose, mat) + shift
