"""Validation and manifest evidence for Stage 3 simulator references."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np

from .alignment import (
    build_index_preserving_alignment,
    first_divergence_index,
    real_history_autoregressive_plan,
    real_history_indices,
    remap_event_indices,
)
from .conversion import (
    ConversionContract,
    convert_robotwin_eef14,
    normalise_eef14_from_state_stats,
)
from .simulator_sidecar import sha256_file, validate_sidecar


def _array_hash(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return sha256(contiguous.view(np.uint8)).hexdigest()


@dataclass(frozen=True)
class ReferenceWindow:
    root: Path
    window_start_global: int
    tb_global: int
    te_global: int
    global_frame_indices: np.ndarray
    physics_steps: np.ndarray
    rgb: np.ndarray
    actor_id_mask: np.ndarray
    actor_names: Tuple[str, ...]
    actor_pose_wxyz: np.ndarray
    left_eef_pose_wxyz: np.ndarray
    right_eef_pose_wxyz: np.ndarray
    left_gripper: np.ndarray
    right_gripper: np.ndarray
    eef14: np.ndarray
    history_rgb_sha256: Tuple[str, ...]

    @property
    def tb_local(self) -> int:
        return self.tb_global - self.window_start_global

    @property
    def te_local(self) -> int:
        return self.te_global - self.window_start_global


def load_reference_window(
    root: Path,
    *,
    tb_global: int,
    te_global: int,
    history_frames: int = 9,
    expected_frames: int = 141,
    contract: ConversionContract = ConversionContract(),
) -> ReferenceWindow:
    """Load one exact index-preserving Stage 3 BWM reference window."""

    root = Path(root)
    validation = validate_sidecar(root)
    if not validation.passed:
        raise ValueError(f"Invalid sidecar {root}: {validation.errors}")
    history = real_history_indices(tb_global, history_frames=history_frames)
    start = history[0]
    if te_global < tb_global:
        raise ValueError("te_global must be at or after tb_global")
    with h5py.File(root / "sidecar.hdf5", "r") as sidecar:
        frame_index = sidecar["frames/frame_index"][:]
        if te_global >= len(frame_index):
            raise ValueError("t_e is outside the recorded sidecar")
        if not np.array_equal(frame_index, np.arange(len(frame_index))):
            raise ValueError("Sidecar frame index is not contiguous")
        stop = te_global + 1
        global_indices = frame_index[start:stop]
        physics = sidecar["frames/physics_step"][start:stop]
        rgb = sidecar["frames/rgb/head_camera"][start:stop]
        mask = sidecar["frames/actor_id_mask/head_camera"][start:stop]
        actor_names = tuple(json.loads(sidecar.attrs["actor_names_json"]))
        actor_pose = sidecar["frames/actors/pose_wxyz"][start:stop]
        left = sidecar["frames/eef/left_pose_wxyz"][start:stop]
        right = sidecar["frames/eef/right_pose_wxyz"][start:stop]
        left_grip = sidecar["frames/eef/left_gripper"][start:stop]
        right_grip = sidecar["frames/eef/right_gripper"][start:stop]
        synchronized_lengths = {
            len(global_indices), len(physics), len(rgb), len(mask), len(actor_pose),
            len(left), len(right), len(left_grip), len(right_grip)
        }
        if len(synchronized_lengths) != 1:
            raise ValueError("RGB/state/mask/pose arrays are not synchronized")

    alignment = build_index_preserving_alignment(
        video_frames=validation.frame_count,
        state_rows=validation.frame_count,
        start_frame=start,
        end_frame_inclusive=te_global,
        rgb_state_offset=0,
        source_fps=30,
        output_fps=24,
    )
    if alignment.raw_length != expected_frames or alignment.effective_length != expected_frames:
        raise ValueError(
            f"Expected {expected_frames} inclusive 4n+1 frames, got "
            f"raw={alignment.raw_length}, effective={alignment.effective_length}"
        )
    if alignment.dropped_video_indices or alignment.dropped_state_indices:
        raise ValueError("Joint 4n+1 tail crop unexpectedly removed reference frames")
    mapped = remap_event_indices(alignment, {"tb": tb_global, "te": te_global})
    if mapped != {"tb": history_frames - 1, "te": expected_frames - 1}:
        raise ValueError(f"Unexpected local event mapping: {mapped}")
    plan = real_history_autoregressive_plan(expected_frames, history_frames=history_frames)
    if plan[0]["history_indices"] != list(range(history_frames)):
        raise ValueError("Nine-frame adapter does not start from real consecutive history")

    eef14 = convert_robotwin_eef14(
        left, left_grip, right, right_grip, contract=contract
    )
    if eef14.dtype != np.float32 or eef14.shape != (expected_frames, 14):
        raise ValueError("Stage 2 converter did not produce float32 (141,14)")
    history_hashes = tuple(_array_hash(frame) for frame in rgb[:history_frames])
    return ReferenceWindow(
        root=root,
        window_start_global=start,
        tb_global=int(tb_global),
        te_global=int(te_global),
        global_frame_indices=global_indices,
        physics_steps=physics,
        rgb=rgb,
        actor_id_mask=mask,
        actor_names=actor_names,
        actor_pose_wxyz=actor_pose,
        left_eef_pose_wxyz=left,
        right_eef_pose_wxyz=right,
        left_gripper=left_grip,
        right_gripper=right_grip,
        eef14=eef14,
        history_rgb_sha256=history_hashes,
    )


def validate_shared_history(windows: Sequence[ReferenceWindow]) -> Tuple[str, ...]:
    if len(windows) != 3:
        raise ValueError("Expected A, A_prime, and A0 windows")
    reference = windows[0]
    for candidate in windows[1:]:
        if candidate.history_rgb_sha256 != reference.history_rgb_sha256:
            raise ValueError("The three branches do not share identical nine-frame RGB history")
        if not np.array_equal(candidate.actor_id_mask[:9], reference.actor_id_mask[:9]):
            raise ValueError("The three branches do not share identical raw actor-ID history")
        if not np.array_equal(candidate.global_frame_indices[:9], reference.global_frame_indices[:9]):
            raise ValueError("The three branches do not share history frame indices")
    return reference.history_rgb_sha256


def realised_t_delta(
    nominal: ReferenceWindow,
    alternative: ReferenceWindow,
    *,
    position_tolerance_m: float,
    rotation_tolerance_rad: float,
    gripper_tolerance: float,
) -> Tuple[int, int]:
    if not np.array_equal(nominal.global_frame_indices, alternative.global_frame_indices):
        raise ValueError("A and A_prime windows do not use the same frame indices")
    local = first_divergence_index(
        nominal.eef14,
        alternative.eef14,
        position_tolerance_m=position_tolerance_m,
        rotation_tolerance_rad=rotation_tolerance_rad,
        gripper_tolerance=gripper_tolerance,
        start_index=nominal.tb_local + 1,
    )
    if local is None:
        raise ValueError("A and A_prime never exceed frozen realised EEF tolerances")
    return local, int(nominal.global_frame_indices[local])


def validate_a0_hold(
    a0: ReferenceWindow,
    *,
    position_tolerance_m: float,
    rotation_tolerance_rad: float,
    gripper_tolerance: float,
) -> Mapping[str, float]:
    tb = a0.tb_local
    held = np.repeat(a0.eef14[tb : tb + 1], len(a0.eef14) - tb, axis=0)
    future = a0.eef14[tb:]
    divergence = first_divergence_index(
        held,
        future,
        position_tolerance_m=position_tolerance_m,
        rotation_tolerance_rad=rotation_tolerance_rad,
        gripper_tolerance=gripper_tolerance,
        start_index=0,
    )
    if divergence is not None:
        raise ValueError(f"A0 realised EEF/gripper hold diverges at local hold frame {divergence}")
    return {
        "left_gripper_at_tb": float(a0.left_gripper[tb]),
        "right_gripper_at_tb": float(a0.right_gripper[tb]),
    }


def validate_normalisation_contract(
    window: ReferenceWindow, p01: np.ndarray, p99: np.ndarray
) -> Mapping[str, object]:
    normalized, clipped, rates = normalise_eef14_from_state_stats(window.eef14, p01, p99)
    if normalized.dtype != np.float32 or not np.all(np.isfinite(normalized)):
        raise ValueError("Normalized EEF14 must be finite float32")
    return {
        "raw_eef14_sha256": _array_hash(window.eef14),
        "normalized_eef14_sha256": _array_hash(normalized),
        "clipped_values": int(np.count_nonzero(clipped)),
        "clipping_rate_per_dimension": rates.tolist(),
    }


def first_contact_frame(
    root: Path, body_pair_predicate: Callable[[str, str], bool]
) -> Optional[int]:
    frames = []
    for line in (Path(root) / "contacts.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if body_pair_predicate(str(record["body0"]), str(record["body1"])):
            frames.append(int(record["frame_index"]))
    return min(frames) if frames else None


def reference_file_hashes(root: Path) -> Mapping[str, str]:
    root = Path(root)
    return {
        path.name: sha256_file(path)
        for path in sorted(root.iterdir())
        if path.is_file()
    }
