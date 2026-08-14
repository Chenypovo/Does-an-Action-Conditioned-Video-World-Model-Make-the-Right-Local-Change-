"""Frame, event, and branch-alignment contracts."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .conversion import euler_sxyz_to_matrix


def align_4n_plus_1(num_frames: int, *, mode: str = "floor") -> int:
    """Align a positive length to `T % 4 == 1`, matching pinned BWM code."""

    frames = int(num_frames)
    if frames <= 0:
        raise ValueError("num_frames must be positive")
    if mode not in {"floor", "ceil"}:
        raise ValueError("mode must be 'floor' or 'ceil'")
    if frames % 4 == 1:
        return frames
    if mode == "ceil":
        return frames + ((1 - frames) % 4)
    return max(1, frames - ((frames - 1) % 4))


def real_history_indices(tb: int, *, history_frames: int = 9, stride: int = 1) -> List[int]:
    """Return distinct source indices ending at inclusive boundary `tb`."""

    boundary = int(tb)
    count = int(history_frames)
    step = int(stride)
    if count <= 0 or step <= 0:
        raise ValueError("history_frames and stride must be positive")
    first = boundary - (count - 1) * step
    if first < 0:
        raise ValueError(
            f"Boundary {boundary} cannot provide {count} real history frames at stride {step}"
        )
    indices = list(range(first, boundary + 1, step))
    if len(indices) != count or len(set(indices)) != count:
        raise AssertionError("History indices must be real and distinct")
    return indices


def validate_timeline(
    *,
    tb: int,
    t_delta: int,
    tc: int,
    te: int,
    effective_frames: int,
) -> None:
    """Validate the preregistered inclusive event-index ordering.

    The common history includes `tb`, so the first differing condition must be
    after it.  Contact is defined on nominal A and may occur before or after
    `t_delta` depending on intervention type.
    """

    values = {"tb": tb, "t_delta": t_delta, "tc": tc, "te": te}
    if any(int(value) != value for value in values.values()):
        raise ValueError("Timeline indices must be integers")
    if effective_frames <= 0:
        raise ValueError("effective_frames must be positive")
    if not (0 <= tb < effective_frames):
        raise ValueError("tb is outside the effective sequence")
    if not (tb < t_delta <= te):
        raise ValueError("Expected shared history through tb and tb < t_delta <= te")
    if not (tb < tc <= te):
        raise ValueError("Expected nominal contact ordering tb < tc <= te")
    if te >= effective_frames:
        raise ValueError("te is outside the effective sequence")


def _rotation_geodesic(left_euler: np.ndarray, right_euler: np.ndarray) -> np.ndarray:
    left = euler_sxyz_to_matrix(left_euler)
    right = euler_sxyz_to_matrix(right_euler)
    relative = np.swapaxes(left, -1, -2) @ right
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(cosine)


def first_divergence_index(
    condition_a: np.ndarray,
    condition_a_prime: np.ndarray,
    *,
    position_tolerance_m: float,
    rotation_tolerance_rad: float,
    gripper_tolerance: float,
    start_index: int = 0,
) -> Optional[int]:
    """Find `t_delta` with separate physical-unit tolerances.

    A difference triggers only when it is strictly greater than a tolerance.
    A single Euclidean threshold over all 14 mixed-unit values is forbidden.
    """

    first = np.asarray(condition_a, dtype=np.float64)
    second = np.asarray(condition_a_prime, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 14:
        raise ValueError(f"Expected matched (T,14) conditions, got {first.shape} and {second.shape}")
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise ValueError("Conditions contain NaN or infinity")
    if min(position_tolerance_m, rotation_tolerance_rad, gripper_tolerance) < 0.0:
        raise ValueError("Divergence tolerances must be non-negative")
    if not (0 <= start_index < first.shape[0]):
        raise ValueError("start_index is outside the conditions")

    left_position = np.linalg.norm(first[:, 0:3] - second[:, 0:3], axis=1)
    right_position = np.linalg.norm(first[:, 7:10] - second[:, 7:10], axis=1)
    left_rotation = _rotation_geodesic(first[:, 3:6], second[:, 3:6])
    right_rotation = _rotation_geodesic(first[:, 10:13], second[:, 10:13])
    left_gripper = np.abs(first[:, 6] - second[:, 6])
    right_gripper = np.abs(first[:, 13] - second[:, 13])

    diverged = (
        (left_position > position_tolerance_m)
        | (right_position > position_tolerance_m)
        | (left_rotation > rotation_tolerance_rad)
        | (right_rotation > rotation_tolerance_rad)
        | (left_gripper > gripper_tolerance)
        | (right_gripper > gripper_tolerance)
    )
    matches = np.flatnonzero(diverged[start_index:])
    return None if matches.size == 0 else int(start_index + matches[0])


def official_autoregressive_plan(
    total_frames: int,
    *,
    chunk_frames: int = 57,
    history_frames: int = 9,
) -> List[Dict[str, object]]:
    """Reproduce the pinned official first-frame autoregressive window plan."""

    total = int(total_frames)
    chunk = int(chunk_frames)
    history = int(history_frames)
    future_capacity = chunk - history
    if total <= 0 or history <= 0 or future_capacity <= 0:
        raise ValueError("Invalid total/chunk/history frame counts")

    generated = 1
    windows: List[Dict[str, object]] = []
    window_index = 0
    while generated < total:
        future_count = min(future_capacity, total - generated)
        if generated < history:
            history_indices = [0] * (history - generated) + list(range(generated))
        elif history == 1:
            history_indices = [generated - 1]
        else:
            history_indices = [0] + list(range(generated - (history - 1), generated))
        windows.append(
            {
                "window": window_index,
                "future_start": generated,
                "future_count": future_count,
                "infer_frames": history + future_count,
                "history_indices": history_indices,
            }
        )
        generated += future_count
        window_index += 1
    return windows


def validate_matched_branch_lengths(lengths: Sequence[int]) -> int:
    """Require A/A_prime/A0 raw and effective lengths to match."""

    values = [int(value) for value in lengths]
    if len(values) != 3 or any(value <= 0 for value in values):
        raise ValueError("Expected three positive branch lengths")
    if len(set(values)) != 1:
        raise ValueError(f"Branch lengths do not match: {values}")
    return align_4n_plus_1(values[0])

