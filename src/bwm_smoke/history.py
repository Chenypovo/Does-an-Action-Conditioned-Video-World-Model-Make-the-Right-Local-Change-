"""Real RGB/state history loading for the Stage 2 alignment gate."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from .alignment import real_history_indices


@dataclass(frozen=True)
class RealHistoryBatch:
    """Nine decoded RGB frames paired with the exact audited state rows."""

    video_indices: Tuple[int, ...]
    state_indices: Tuple[int, ...]
    frames: np.ndarray
    states: np.ndarray
    frame_sha256: Tuple[str, ...]
    video_frame_count: int
    state_row_count: int
    stride: int
    rgb_state_offset: int
    source_fps: Optional[float]
    frame_times_seconds: Optional[Tuple[float, ...]]

    @property
    def boundary_video_index(self) -> int:
        """Inclusive source boundary ``tb`` represented by the last history frame."""

        return self.video_indices[-1]

    @property
    def first_prediction_video_index(self) -> int:
        """First future source index; for stride one this is ``tb + 1``."""

        return self.boundary_video_index + self.stride

    @property
    def first_prediction_state_index(self) -> int:
        return self.first_prediction_video_index + self.rgb_state_offset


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


def _validate_state_rows(state_rows: np.ndarray) -> np.ndarray:
    states = np.asarray(state_rows, dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != 14:
        raise ValueError(f"Expected state_rows shape (T,14), got {states.shape}")
    if states.shape[0] == 0:
        raise ValueError("At least one state row is required")
    if not np.all(np.isfinite(states)):
        raise ValueError("state_rows contains NaN or infinity")
    return states


def _validate_frame(
    frame: np.ndarray, expected_shape: Optional[Tuple[int, ...]]
) -> np.ndarray:
    array = np.asarray(frame)
    if array.dtype != np.uint8:
        raise ValueError(f"Decoded RGB frames must be uint8, got {array.dtype}")
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected decoded RGB frame shape (H,W,3), got {array.shape}")
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError("Decoded RGB frame dimensions must be positive")
    if expected_shape is not None and array.shape != expected_shape:
        raise ValueError(
            f"Decoded RGB frame shape changed from {expected_shape} to {array.shape}"
        )
    return np.ascontiguousarray(array)


def _assemble_history(
    *,
    selected_frames: Sequence[np.ndarray],
    selected_states: np.ndarray,
    video_indices: Sequence[int],
    state_indices: Sequence[int],
    video_frame_count: int,
    state_row_count: int,
    stride: int,
    rgb_state_offset: int,
    source_fps: Optional[float],
) -> RealHistoryBatch:
    if len(selected_frames) != len(video_indices) or len(state_indices) != len(
        video_indices
    ):
        raise ValueError("History frame/state/index lengths do not match")
    if len(video_indices) == 0 or len(set(video_indices)) != len(video_indices):
        raise ValueError("History must use distinct source video indices")
    expected_shape: Optional[Tuple[int, ...]] = None
    checked_frames = []
    for frame in selected_frames:
        checked = _validate_frame(frame, expected_shape)
        expected_shape = checked.shape
        checked_frames.append(checked)
    frame_array = np.ascontiguousarray(np.stack(checked_frames, axis=0))
    state_array = np.ascontiguousarray(selected_states, dtype=np.float32)
    hashes = tuple(
        sha256(np.ascontiguousarray(frame).tobytes(order="C")).hexdigest()
        for frame in frame_array
    )
    return RealHistoryBatch(
        video_indices=tuple(int(index) for index in video_indices),
        state_indices=tuple(int(index) for index in state_indices),
        frames=frame_array,
        states=state_array,
        frame_sha256=hashes,
        video_frame_count=video_frame_count,
        state_row_count=state_row_count,
        stride=stride,
        rgb_state_offset=rgb_state_offset,
        source_fps=source_fps,
        frame_times_seconds=(
            None
            if source_fps is None
            else tuple(float(index) / source_fps for index in video_indices)
        ),
    )


def build_real_history_from_arrays(
    frames: np.ndarray,
    state_rows: np.ndarray,
    *,
    tb: int,
    history_frames: int = 9,
    stride: int = 1,
    rgb_state_offset: int = 0,
    source_fps: Optional[float] = None,
) -> RealHistoryBatch:
    """Select real history from decoded RGB and EEF14 arrays.

    Only source indices must be distinct. Consecutive real frames are allowed
    to have identical pixels, which is common in static simulator segments.
    """

    frame_array = np.asarray(frames)
    if frame_array.ndim != 4 or frame_array.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (T,H,W,3), got {frame_array.shape}")
    if frame_array.shape[0] == 0:
        raise ValueError("At least one decoded RGB frame is required")
    states = _validate_state_rows(state_rows)
    offset = _strict_int(rgb_state_offset, "rgb_state_offset")
    step = _strict_int(stride, "stride")
    if _strict_int(history_frames, "history_frames") != 9:
        raise ValueError("The pinned BWM history contract requires exactly 9 frames")
    if step != 1:
        raise ValueError("The Stage 2 real-history contract requires stride=1")
    indices = real_history_indices(
        tb,
        history_frames=history_frames,
        stride=step,
    )
    state_indices = [index + offset for index in indices]
    if indices[-1] >= frame_array.shape[0]:
        raise ValueError("History boundary is outside decoded video frames")
    if state_indices[0] < 0 or state_indices[-1] >= states.shape[0]:
        raise ValueError("History RGB/state pairing is outside state rows")
    if source_fps is not None:
        rate = float(source_fps)
        if not np.isfinite(rate) or rate <= 0.0:
            raise ValueError("source_fps must be finite and positive")
    else:
        rate = None
    return _assemble_history(
        selected_frames=[frame_array[index] for index in indices],
        selected_states=states[state_indices],
        video_indices=indices,
        state_indices=state_indices,
        video_frame_count=frame_array.shape[0],
        state_row_count=states.shape[0],
        stride=step,
        rgb_state_offset=offset,
        source_fps=rate,
    )


def load_real_history_from_video(
    video_path: Union[str, Path],
    state_rows: np.ndarray,
    *,
    tb: int,
    history_frames: int = 9,
    stride: int = 1,
    rgb_state_offset: int = 0,
) -> RealHistoryBatch:
    """Decode exactly the requested real RGB history from an MP4.

    The optional image dependency is imported only for this audit path. No
    frame-rate conversion is performed; decoder source indices are used
    directly and paired with state rows under the explicit offset.
    """

    import imageio.v2 as imageio

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    states = _validate_state_rows(state_rows)
    offset = _strict_int(rgb_state_offset, "rgb_state_offset")
    step = _strict_int(stride, "stride")
    if _strict_int(history_frames, "history_frames") != 9:
        raise ValueError("The pinned BWM history contract requires exactly 9 frames")
    if step != 1:
        raise ValueError("The Stage 2 real-history contract requires stride=1")
    indices = real_history_indices(
        tb,
        history_frames=history_frames,
        stride=step,
    )
    state_indices = [index + offset for index in indices]
    if state_indices[0] < 0 or state_indices[-1] >= states.shape[0]:
        raise ValueError("History RGB/state pairing is outside state rows")

    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        video_frame_count = int(reader.count_frames())
        metadata = reader.get_meta_data()
        source_fps_value = metadata.get("fps")
        source_fps = None if source_fps_value is None else float(source_fps_value)
        if indices[-1] >= video_frame_count:
            raise ValueError("History boundary is outside decoded video frames")
        requested = set(indices)
        selected_by_index = {}
        for decoded_index, frame in enumerate(reader.iter_data()):
            if decoded_index in requested:
                selected_by_index[decoded_index] = frame
            if decoded_index >= indices[-1]:
                break
        if set(selected_by_index) != requested:
            raise ValueError("Could not decode every requested source video frame")
        selected_frames = [selected_by_index[index] for index in indices]
    finally:
        reader.close()
    if source_fps is not None and (not np.isfinite(source_fps) or source_fps <= 0.0):
        raise ValueError("Decoded source fps must be finite and positive")
    return _assemble_history(
        selected_frames=selected_frames,
        selected_states=states[state_indices],
        video_indices=indices,
        state_indices=state_indices,
        video_frame_count=video_frame_count,
        state_row_count=states.shape[0],
        stride=step,
        rgb_state_offset=offset,
        source_fps=source_fps,
    )
