"""CPU-verifiable real-history rollout preparation for pinned BWM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .alignment import (
    IndexAlignment,
    build_index_preserving_alignment,
    real_history_autoregressive_plan,
)
from .history import RealHistoryBatch


@dataclass(frozen=True)
class ConditionedRolloutInput:
    """Real nine-frame RGB prefix and index-aligned EEF14 conditions."""

    history: RealHistoryBatch
    alignment: IndexAlignment
    conditions: np.ndarray
    windows: Tuple[Dict[str, object], ...]
    initial_generated_frames: int = 9

    @property
    def source_video_indices(self) -> Tuple[int, ...]:
        return self.alignment.video_indices

    @property
    def source_state_indices(self) -> Tuple[int, ...]:
        return self.alignment.state_indices

    @property
    def first_prediction_source_video_index(self) -> int:
        return self.source_video_indices[self.initial_generated_frames]

    @property
    def first_prediction_source_state_index(self) -> int:
        return self.source_state_indices[self.initial_generated_frames]


def history_rgb_to_bcthw(history: RealHistoryBatch) -> np.ndarray:
    """Reorder decoded uint8 RGB from THWC to pinned BWM BCTHW."""

    if history.frames.shape[0] != 9:
        raise ValueError("Expected exactly nine decoded history frames")
    return np.ascontiguousarray(history.frames.transpose(3, 0, 1, 2)[None, ...])


def initialise_rollout_frames(
    input_video: Any,
    *,
    history_frames: int = 9,
) -> List[Any]:
    """Initialise every real history slot instead of cloning frame zero.

    input_video follows the pinned (B,C,T,H,W) interface. The function is
    backend-neutral: PyTorch tensors are cloned, while NumPy arrays are copied.
    It can therefore be CPU-tested without importing model code.
    """

    shape = tuple(input_video.shape)
    if len(shape) != 5:
        raise ValueError(f"Expected input_video shape (B,C,T,H,W), got {shape}")
    if history_frames != 9:
        raise ValueError("The pinned BWM history contract requires exactly 9 frames")
    if shape[2] != history_frames:
        raise ValueError(
            f"Expected {history_frames} real input frames, got temporal size {shape[2]}"
        )
    rollout_frames: List[Any] = []
    for index in range(history_frames):
        frame = input_video[:, :, index]
        clone = getattr(frame, "clone", None)
        rollout_frames.append(
            clone() if callable(clone) else np.array(frame, copy=True)
        )
    return rollout_frames


def materialise_condition_windows(
    conditions_btd: np.ndarray,
    windows: Sequence[Dict[str, object]],
) -> Tuple[np.ndarray, ...]:
    """Gather the exact history+future EEF14 rows used by each BWM window."""

    conditions = np.asarray(conditions_btd, dtype=np.float32)
    if conditions.ndim != 3 or conditions.shape[2] != 14:
        raise ValueError(
            f"Expected batched conditions shape (B,T,14), got {conditions.shape}"
        )
    if not np.all(np.isfinite(conditions)):
        raise ValueError("conditions_btd contains NaN or infinity")
    gathered = []
    for window in windows:
        indices = [int(index) for index in window["condition_indices"]]
        if not indices or min(indices) < 0 or max(indices) >= conditions.shape[1]:
            raise ValueError("A condition window index is outside the effective clip")
        if len(indices) != len(set(indices)):
            raise ValueError("A condition window repeats a source row")
        gathered.append(np.ascontiguousarray(conditions[:, indices, :]))
    return tuple(gathered)


def build_conditioned_rollout_input(
    history: RealHistoryBatch,
    state_rows: np.ndarray,
    *,
    end_frame_inclusive: int,
    chunk_frames: int = 57,
    output_fps: int = 24,
) -> ConditionedRolloutInput:
    """Join real history, future conditions, 4n+1, and window index evidence."""

    if len(history.video_indices) != 9 or history.stride != 1:
        raise ValueError("Rollout requires nine consecutive real history frames")
    states = np.asarray(state_rows, dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != 14:
        raise ValueError(f"Expected state_rows shape (T,14), got {states.shape}")
    if not np.all(np.isfinite(states)):
        raise ValueError("state_rows contains NaN or infinity")
    alignment = build_index_preserving_alignment(
        video_frames=history.video_frame_count,
        state_rows=states.shape[0],
        start_frame=history.video_indices[0],
        end_frame_inclusive=end_frame_inclusive,
        rgb_state_offset=history.rgb_state_offset,
        source_fps=history.source_fps,
        output_fps=output_fps,
    )
    if alignment.video_indices[:9] != history.video_indices:
        raise ValueError("Effective clip does not begin with the loaded RGB history")
    if alignment.state_indices[:9] != history.state_indices:
        raise ValueError("Effective clip does not begin with the paired state history")

    conditions = np.ascontiguousarray(states[list(alignment.state_indices)])
    if not np.array_equal(conditions[:9], history.states):
        raise ValueError("Loaded history states differ from effective clip conditions")
    windows = real_history_autoregressive_plan(
        alignment.effective_length,
        chunk_frames=chunk_frames,
        history_frames=9,
    )
    source_video = alignment.video_indices
    source_state = alignment.state_indices
    mapped_windows = []
    for window in windows:
        mapped = dict(window)
        condition_indices = [int(index) for index in window["condition_indices"]]
        future_indices = [int(index) for index in window["future_indices"]]
        mapped["condition_source_video_indices"] = [
            source_video[index] for index in condition_indices
        ]
        mapped["condition_source_state_indices"] = [
            source_state[index] for index in condition_indices
        ]
        mapped["future_source_video_indices"] = [
            source_video[index] for index in future_indices
        ]
        mapped["future_source_state_indices"] = [
            source_state[index] for index in future_indices
        ]
        mapped_windows.append(mapped)

    prepared = ConditionedRolloutInput(
        history=history,
        alignment=alignment,
        conditions=conditions,
        windows=tuple(mapped_windows),
    )
    if prepared.first_prediction_source_video_index != history.boundary_video_index + 1:
        raise ValueError("First prediction is not tb+1")
    if prepared.first_prediction_source_state_index != history.state_indices[-1] + 1:
        raise ValueError("First condition after history is not the next state row")
    return prepared
