"""Synchronous Stage 3 simulator logging and reproducibility primitives.

This module has no SAPIEN dependency.  The RoboTwin adapter supplies already
captured arrays so the storage, timing, hashing, and reproducibility gates can
be tested on CPU before a simulator is started.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class PhysicsSampleClock:
    """Map integer physics steps to deterministic nearest-step sample times."""

    def __init__(self, physics_hz: int = 250, sample_hz: int = 30) -> None:
        if isinstance(physics_hz, bool) or isinstance(sample_hz, bool):
            raise ValueError("Clock rates must be positive integers")
        if int(physics_hz) != physics_hz or int(sample_hz) != sample_hz:
            raise ValueError("Clock rates must be positive integers")
        if physics_hz <= 0 or sample_hz <= 0 or sample_hz > physics_hz:
            raise ValueError("Require 0 < sample_hz <= physics_hz")
        self.physics_hz = int(physics_hz)
        self.sample_hz = int(sample_hz)
        self.next_frame_index = 0

    def physics_step_for_frame(self, frame_index: int) -> int:
        if isinstance(frame_index, bool) or int(frame_index) != frame_index or frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer")
        # Nearest integer with half-up rounding; all values are non-negative.
        return (int(frame_index) * self.physics_hz * 2 + self.sample_hz) // (
            2 * self.sample_hz
        )

    def pop_due_frame(self, physics_step: int) -> Optional[int]:
        if isinstance(physics_step, bool) or int(physics_step) != physics_step or physics_step < 0:
            raise ValueError("physics_step must be a non-negative integer")
        expected = self.physics_step_for_frame(self.next_frame_index)
        if physics_step > expected:
            raise RuntimeError(
                f"Missed sample frame {self.next_frame_index} at physics step {expected}"
            )
        if physics_step != expected:
            return None
        frame = self.next_frame_index
        self.next_frame_index += 1
        return frame


def quaternion_geodesic_rad(left_wxyz: np.ndarray, right_wxyz: np.ndarray) -> np.ndarray:
    left = np.asarray(left_wxyz, dtype=np.float64)
    right = np.asarray(right_wxyz, dtype=np.float64)
    if left.shape != right.shape or left.shape[-1] != 4:
        raise ValueError("Quaternion arrays must have matched (...,4) shapes")
    left_norm = np.linalg.norm(left, axis=-1, keepdims=True)
    right_norm = np.linalg.norm(right, axis=-1, keepdims=True)
    if np.any(left_norm == 0.0) or np.any(right_norm == 0.0):
        raise ValueError("Zero-norm quaternion")
    cosine = np.abs(np.sum((left / left_norm) * (right / right_norm), axis=-1))
    return 2.0 * np.arccos(np.clip(cosine, 0.0, 1.0))


@dataclass(frozen=True)
class SimulatorSnapshot:
    actor_pose_wxyz: Mapping[str, np.ndarray]
    left_eef_pose_wxyz: np.ndarray
    right_eef_pose_wxyz: np.ndarray
    left_gripper: float
    right_gripper: float
    camera_intrinsic_cv: np.ndarray
    camera_extrinsic_cv: np.ndarray
    camera_cam2world_gl: np.ndarray
    rgb: np.ndarray


@dataclass(frozen=True)
class SnapshotComparison:
    passed: bool
    metrics: Mapping[str, float]
    failed_metrics: Tuple[str, ...]


def compare_snapshots(
    reference: SimulatorSnapshot,
    candidate: SimulatorSnapshot,
    thresholds: Mapping[str, float],
) -> SnapshotComparison:
    reference_names = tuple(sorted(reference.actor_pose_wxyz))
    candidate_names = tuple(sorted(candidate.actor_pose_wxyz))
    if reference_names != candidate_names:
        raise ValueError("Snapshot actor sets do not match")

    actor_translation = []
    actor_rotation = []
    for name in reference_names:
        first = np.asarray(reference.actor_pose_wxyz[name], dtype=np.float64)
        second = np.asarray(candidate.actor_pose_wxyz[name], dtype=np.float64)
        if first.shape != (7,) or second.shape != (7,):
            raise ValueError(f"Actor {name!r} pose must have shape (7,)")
        actor_translation.append(float(np.linalg.norm(first[:3] - second[:3])))
        actor_rotation.append(float(quaternion_geodesic_rad(first[3:], second[3:])))

    def eef_metrics(first: np.ndarray, second: np.ndarray) -> Tuple[float, float]:
        first_array = np.asarray(first, dtype=np.float64)
        second_array = np.asarray(second, dtype=np.float64)
        if first_array.shape != (7,) or second_array.shape != (7,):
            raise ValueError("EEF poses must have shape (7,)")
        return (
            float(np.linalg.norm(first_array[:3] - second_array[:3])),
            float(quaternion_geodesic_rad(first_array[3:], second_array[3:])),
        )

    left_translation, left_rotation = eef_metrics(
        reference.left_eef_pose_wxyz, candidate.left_eef_pose_wxyz
    )
    right_translation, right_rotation = eef_metrics(
        reference.right_eef_pose_wxyz, candidate.right_eef_pose_wxyz
    )
    camera_arrays = (
        (reference.camera_intrinsic_cv, candidate.camera_intrinsic_cv),
        (reference.camera_extrinsic_cv, candidate.camera_extrinsic_cv),
        (reference.camera_cam2world_gl, candidate.camera_cam2world_gl),
    )
    camera_max = max(
        float(np.max(np.abs(np.asarray(first) - np.asarray(second))))
        for first, second in camera_arrays
    )
    first_rgb = np.asarray(reference.rgb)
    second_rgb = np.asarray(candidate.rgb)
    if first_rgb.shape != second_rgb.shape or first_rgb.dtype != np.uint8 or second_rgb.dtype != np.uint8:
        raise ValueError("RGB snapshots must be matched uint8 arrays")
    rgb_abs = np.abs(first_rgb.astype(np.int16) - second_rgb.astype(np.int16))
    changed_threshold = int(thresholds["rgb_changed_threshold_uint8"])
    metrics = {
        "actor_translation_m_max": max(actor_translation, default=0.0),
        "actor_rotation_rad_max": max(actor_rotation, default=0.0),
        "eef_translation_m_max": max(left_translation, right_translation),
        "eef_rotation_rad_max": max(left_rotation, right_rotation),
        "gripper_abs_max": max(
            abs(float(reference.left_gripper) - float(candidate.left_gripper)),
            abs(float(reference.right_gripper) - float(candidate.right_gripper)),
        ),
        "camera_matrix_abs_max": camera_max,
        "rgb_mae_max": float(np.mean(rgb_abs)),
        "rgb_p99_abs_max": float(np.percentile(rgb_abs, 99)),
        "rgb_changed_fraction_max": float(np.mean(rgb_abs > changed_threshold)),
    }
    ignored = {"rgb_changed_threshold_uint8"}
    failed = tuple(
        sorted(
            name
            for name, limit in thresholds.items()
            if name not in ignored and metrics[name] > float(limit)
        )
    )
    return SnapshotComparison(not failed, metrics, failed)


class Stage3SidecarWriter:
    """Append synchronized frame arrays plus per-physics-step audit streams."""

    def __init__(
        self,
        output_dir: Path,
        *,
        actor_names: Sequence[str],
        actor_id_map: Mapping[str, Any],
        frame_shape: Tuple[int, int],
        metadata: Mapping[str, Any],
        compression_level: int = 4,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.actor_names = tuple(str(name) for name in actor_names)
        if len(set(self.actor_names)) != len(self.actor_names):
            raise ValueError("actor_names must be unique")
        height, width = (int(frame_shape[0]), int(frame_shape[1]))
        if height <= 0 or width <= 0:
            raise ValueError("frame_shape must be positive")
        self.frame_shape = (height, width)
        self.metadata = dict(metadata)
        self.frame_count = 0
        self._closed = False

        with (self.output_dir / "actor_id_map.json").open("w", encoding="utf-8") as stream:
            json.dump(_jsonable(actor_id_map), stream, indent=2, sort_keys=True)
            stream.write("\n")
        self._commands = (self.output_dir / "commands.jsonl").open("w", encoding="utf-8")
        self._contacts = (self.output_dir / "contacts.jsonl").open("w", encoding="utf-8")
        self._h5 = h5py.File(self.output_dir / "sidecar.hdf5", "w")
        self._h5.attrs["schema_version"] = "1.0.0"
        self._h5.attrs["actor_names_json"] = json.dumps(self.actor_names)

        def dataset(name: str, tail: Tuple[int, ...], dtype: Any, compressed: bool = False):
            kwargs: Dict[str, Any] = {
                "shape": (0,) + tail,
                "maxshape": (None,) + tail,
                "dtype": dtype,
                "chunks": (1,) + tail,
            }
            if compressed:
                kwargs.update(compression="gzip", compression_opts=int(compression_level), shuffle=True)
            return self._h5.create_dataset(name, **kwargs)

        self._datasets = {
            "frame_index": dataset("frames/frame_index", (), np.int64),
            "physics_step": dataset("frames/physics_step", (), np.int64),
            "simulator_time_seconds": dataset("frames/simulator_time_seconds", (), np.float64),
            "rgb": dataset("frames/rgb/head_camera", (height, width, 3), np.uint8, True),
            "actor_id_mask": dataset("frames/actor_id_mask/head_camera", (height, width), np.uint32, True),
            "actor_pose": dataset("frames/actors/pose_wxyz", (len(self.actor_names), 7), np.float64),
            "left_eef": dataset("frames/eef/left_pose_wxyz", (7,), np.float64),
            "right_eef": dataset("frames/eef/right_pose_wxyz", (7,), np.float64),
            "left_gripper": dataset("frames/eef/left_gripper", (), np.float64),
            "right_gripper": dataset("frames/eef/right_gripper", (), np.float64),
            "intrinsic": dataset("frames/camera/intrinsic_cv", (3, 3), np.float64),
            "extrinsic": dataset("frames/camera/extrinsic_cv", (3, 4), np.float64),
            "cam2world": dataset("frames/camera/cam2world_gl", (4, 4), np.float64),
        }

    def append_command(self, record: Mapping[str, Any]) -> None:
        self._ensure_open()
        self._commands.write(json.dumps(_jsonable(record), sort_keys=True) + "\n")

    def append_contacts(self, records: Iterable[Mapping[str, Any]]) -> None:
        self._ensure_open()
        for record in records:
            self._contacts.write(json.dumps(_jsonable(record), sort_keys=True) + "\n")

    def append_frame(
        self,
        *,
        frame_index: int,
        physics_step: int,
        simulator_time_seconds: float,
        rgb: np.ndarray,
        actor_id_mask: np.ndarray,
        actor_pose_wxyz: Mapping[str, np.ndarray],
        left_eef_pose_wxyz: np.ndarray,
        right_eef_pose_wxyz: np.ndarray,
        left_gripper: float,
        right_gripper: float,
        camera_intrinsic_cv: np.ndarray,
        camera_extrinsic_cv: np.ndarray,
        camera_cam2world_gl: np.ndarray,
    ) -> None:
        self._ensure_open()
        if int(frame_index) != self.frame_count:
            raise ValueError(f"Expected frame_index {self.frame_count}, got {frame_index}")
        rgb_array = np.asarray(rgb)
        mask_array = np.asarray(actor_id_mask)
        if rgb_array.shape != self.frame_shape + (3,) or rgb_array.dtype != np.uint8:
            raise ValueError("rgb must be uint8 with shape (H,W,3)")
        if mask_array.shape != self.frame_shape or mask_array.dtype != np.uint32:
            raise ValueError("raw actor-ID mask must be uint32 with shape (H,W)")
        if tuple(sorted(actor_pose_wxyz)) != tuple(sorted(self.actor_names)):
            raise ValueError("actor pose keys do not match the frozen actor list")
        actor_pose = np.stack(
            [np.asarray(actor_pose_wxyz[name], dtype=np.float64) for name in self.actor_names]
        )
        values = {
            "frame_index": int(frame_index),
            "physics_step": int(physics_step),
            "simulator_time_seconds": float(simulator_time_seconds),
            "rgb": rgb_array,
            "actor_id_mask": mask_array,
            "actor_pose": actor_pose,
            "left_eef": np.asarray(left_eef_pose_wxyz, dtype=np.float64),
            "right_eef": np.asarray(right_eef_pose_wxyz, dtype=np.float64),
            "left_gripper": float(left_gripper),
            "right_gripper": float(right_gripper),
            "intrinsic": np.asarray(camera_intrinsic_cv, dtype=np.float64),
            "extrinsic": np.asarray(camera_extrinsic_cv, dtype=np.float64),
            "cam2world": np.asarray(camera_cam2world_gl, dtype=np.float64),
        }
        for name, value in values.items():
            array = np.asarray(value)
            if array.dtype.kind in "fc" and not np.all(np.isfinite(array)):
                raise ValueError(f"{name} contains NaN or infinity")
            target = self._datasets[name]
            target.resize(self.frame_count + 1, axis=0)
            target[self.frame_count] = value
        self.frame_count += 1

    def finalize(self, *, status: str, reason: str) -> Mapping[str, str]:
        self._ensure_open()
        self._commands.flush()
        self._contacts.flush()
        self._commands.close()
        self._contacts.close()
        self._h5.flush()
        self._h5.close()
        self._closed = True
        names = ("actor_id_map.json", "commands.jsonl", "contacts.jsonl", "sidecar.hdf5")
        hashes = {name: sha256_file(self.output_dir / name) for name in names}
        record = {
            **self.metadata,
            "status": str(status),
            "acceptance_or_rejection_reason": str(reason),
            "frame_count": self.frame_count,
            "file_sha256": hashes,
        }
        with (self.output_dir / "metadata.json").open("w", encoding="utf-8") as stream:
            json.dump(_jsonable(record), stream, indent=2, sort_keys=True)
            stream.write("\n")
        return hashes

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Sidecar writer is closed")


@dataclass(frozen=True)
class SidecarValidation:
    passed: bool
    frame_count: int
    errors: Tuple[str, ...]


def validate_sidecar(output_dir: Path) -> SidecarValidation:
    root = Path(output_dir)
    errors = []
    required = (
        "actor_id_map.json",
        "commands.jsonl",
        "contacts.jsonl",
        "metadata.json",
        "sidecar.hdf5",
    )
    for name in required:
        if not (root / name).is_file():
            errors.append(f"missing:{name}")
    if errors:
        return SidecarValidation(False, 0, tuple(errors))
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    for name, expected in metadata.get("file_sha256", {}).items():
        if sha256_file(root / name) != expected:
            errors.append(f"hash:{name}")
    with h5py.File(root / "sidecar.hdf5", "r") as sidecar:
        frame_index = sidecar["frames/frame_index"][:]
        frame_count = len(frame_index)
        if not np.array_equal(frame_index, np.arange(frame_count, dtype=np.int64)):
            errors.append("frame_index")
        first_dimensions = []
        sidecar.visititems(
            lambda _name, item: first_dimensions.append(item.shape[0])
            if isinstance(item, h5py.Dataset)
            else None
        )
        if any(length != frame_count for length in first_dimensions):
            errors.append("dataset_lengths")
        if sidecar["frames/actor_id_mask/head_camera"].dtype != np.dtype(np.uint32):
            errors.append("mask_dtype")
        physics = sidecar["frames/physics_step"][:]
        if frame_count and (np.any(np.diff(physics) <= 0) or physics[0] < 0):
            errors.append("physics_steps")
        times = sidecar["frames/simulator_time_seconds"][:]
        if frame_count and (np.any(np.diff(times) <= 0) or times[0] < 0):
            errors.append("simulator_times")
    command_steps = []
    for line in (root / "commands.jsonl").read_text(encoding="utf-8").splitlines():
        command_steps.append(int(json.loads(line)["physics_step"]))
    if command_steps and any(
        b <= a for a, b in zip(command_steps, command_steps[1:])
    ):
        errors.append("command_steps")
    for line in (root / "contacts.jsonl").read_text(encoding="utf-8").splitlines():
        frame = int(json.loads(line)["frame_index"])
        if frame < -1 or frame >= frame_count:
            errors.append("contact_frame")
            break
    return SidecarValidation(
        not errors,
        frame_count,
        tuple(sorted(set(errors))),
    )
