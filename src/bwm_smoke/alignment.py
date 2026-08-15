"""Frame, event, and branch-alignment contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .conversion import euler_sxyz_to_matrix


@dataclass(frozen=True)
class IndexAlignment:
    """One index-preserving RGB/state slice after joint 4n+1 truncation."""

    video_indices: Tuple[int, ...]
    state_indices: Tuple[int, ...]
    dropped_video_indices: Tuple[int, ...]
    dropped_state_indices: Tuple[int, ...]
    metadata_start_frame: int
    metadata_end_frame_inclusive: int
    raw_length: int
    effective_length: int
    rgb_state_offset: int
    source_fps: Optional[float]
    output_fps: int
    resampling_policy: str = "none_index_preserving"


def _strict_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool")
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be an integer") from error
    if integer != value:
        raise ValueError(f"{name} must be an integer")
    return integer


def align_4n_plus_1(num_frames: int, *, mode: str = "floor") -> int:
    """Align a positive length to `T % 4 == 1`, matching pinned BWM code."""

    frames = _strict_int(num_frames, "num_frames")
    if frames <= 0:
        raise ValueError("num_frames must be positive")
    if mode not in {"floor", "ceil"}:
        raise ValueError("mode must be 'floor' or 'ceil'")
    if frames % 4 == 1:
        return frames
    if mode == "ceil":
        return frames + ((1 - frames) % 4)
    return max(1, frames - ((frames - 1) % 4))


def build_index_preserving_alignment(
    *,
    video_frames: int,
    state_rows: int,
    start_frame: int = 0,
    end_frame_inclusive: Optional[int] = None,
    rgb_state_offset: int = 0,
    source_fps: Optional[float] = None,
    output_fps: int = 24,
) -> IndexAlignment:
    """Build the audited no-resampling RGB/state index contract.

    Metadata boundaries are inclusive. RGB index ``i`` is paired with state
    row ``i + rgb_state_offset`` and both modalities are truncated together at
    the tail to the largest positive length satisfying ``T % 4 == 1``.
    ``source_fps`` is evidence only: the pinned loader preserves source indices
    and uses ``output_fps`` only when encoding generated video.
    """

    video_count = _strict_int(video_frames, "video_frames")
    state_count = _strict_int(state_rows, "state_rows")
    start = _strict_int(start_frame, "start_frame")
    offset = _strict_int(rgb_state_offset, "rgb_state_offset")
    writer_fps = _strict_int(output_fps, "output_fps")
    if video_count <= 0 or state_count <= 0:
        raise ValueError("video_frames and state_rows must be positive")
    if writer_fps <= 0:
        raise ValueError("output_fps must be positive")
    if source_fps is not None:
        source_rate = float(source_fps)
        if not np.isfinite(source_rate) or source_rate <= 0.0:
            raise ValueError("source_fps must be finite and positive")
    else:
        source_rate = None

    end = (
        video_count - 1
        if end_frame_inclusive is None
        else _strict_int(end_frame_inclusive, "end_frame_inclusive")
    )
    if start < 0 or end < start or end >= video_count:
        raise ValueError(
            "Inclusive video range must satisfy "
            f"0 <= start_frame <= end_frame_inclusive < {video_count}"
        )

    raw_video = tuple(range(start, end + 1))
    raw_state = tuple(index + offset for index in raw_video)
    if raw_state[0] < 0 or raw_state[-1] >= state_count:
        raise ValueError(
            "RGB/state pairing is outside state rows: "
            f"video [{start},{end}] + offset {offset}, state_rows={state_count}"
        )

    effective = align_4n_plus_1(len(raw_video), mode="floor")
    return IndexAlignment(
        video_indices=raw_video[:effective],
        state_indices=raw_state[:effective],
        dropped_video_indices=raw_video[effective:],
        dropped_state_indices=raw_state[effective:],
        metadata_start_frame=start,
        metadata_end_frame_inclusive=end,
        raw_length=len(raw_video),
        effective_length=effective,
        rgb_state_offset=offset,
        source_fps=source_rate,
        output_fps=writer_fps,
    )


def remap_event_indices(
    alignment: IndexAlignment,
    events: Mapping[str, int],
) -> Dict[str, int]:
    """Map source-frame events to local effective indices without truncation.

    An event in the jointly dropped tail is rejected rather than silently
    moved. This prevents a preregistered ``t_e`` from disappearing under the
    pinned BWM ``4n+1`` floor operation.
    """

    local_by_source = {
        source: local for local, source in enumerate(alignment.video_indices)
    }
    mapped: Dict[str, int] = {}
    for name, value in events.items():
        source_index = _strict_int(value, f"events[{name!r}]")
        if source_index not in local_by_source:
            if source_index in alignment.dropped_video_indices:
                raise ValueError(
                    f"Event {name!r} at source frame {source_index} "
                    "is removed by 4n+1 truncation"
                )
            raise ValueError(
                f"Event {name!r} at source frame {source_index} "
                "is outside the effective slice"
            )
        mapped[str(name)] = local_by_source[source_index]
    return mapped


def real_history_indices(
    tb: int, *, history_frames: int = 9, stride: int = 1
) -> List[int]:
    """Return distinct source indices ending at inclusive boundary `tb`."""

    boundary = _strict_int(tb, "tb")
    count = _strict_int(history_frames, "history_frames")
    step = _strict_int(stride, "stride")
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


def real_history_autoregressive_plan(
    total_frames: int,
    *,
    chunk_frames: int = 57,
    history_frames: int = 9,
) -> List[Dict[str, object]]:
    """Plan pinned BWM windows after loading real distinct history frames.

    ``total_frames`` includes history. The first predicted frame is therefore
    local index ``history_frames`` (source ``tb + 1`` for stride one). Pinned
    BWM keeps global frame zero plus the eight most recent frames in later
    windows; this function records that behavior exactly.
    """

    total = _strict_int(total_frames, "total_frames")
    chunk = _strict_int(chunk_frames, "chunk_frames")
    history = _strict_int(history_frames, "history_frames")
    if total <= 0 or history <= 0 or chunk <= history:
        raise ValueError("Invalid total/chunk/history frame counts")
    if total <= history:
        raise ValueError(
            "total_frames must include history and at least one future frame"
        )
    if total % 4 != 1 or chunk % 4 != 1:
        raise ValueError("total_frames and chunk_frames must satisfy 4n+1")

    future_capacity = chunk - history
    if future_capacity % 4 != 0:
        raise ValueError("chunk_frames - history_frames must be divisible by 4")
    generated = history
    windows: List[Dict[str, object]] = []
    window_index = 0
    while generated < total:
        future_count = min(future_capacity, total - generated)
        if generated == history:
            history_indices = list(range(history))
        elif history == 1:
            history_indices = [generated - 1]
        else:
            history_indices = [0] + list(range(generated - (history - 1), generated))
        future_indices = list(range(generated, generated + future_count))
        condition_indices = history_indices + future_indices
        windows.append(
            {
                "window": window_index,
                "future_start": generated,
                "future_count": future_count,
                "infer_frames": history + future_count,
                "history_indices": history_indices,
                "future_indices": future_indices,
                "condition_indices": condition_indices,
            }
        )
        generated += future_count
        window_index += 1
    return windows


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
        raise ValueError(
            f"Expected matched (T,14) conditions, got {first.shape} and {second.shape}"
        )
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
