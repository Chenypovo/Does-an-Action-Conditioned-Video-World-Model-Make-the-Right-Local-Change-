"""RoboTwin/SAPIEN adapter for the Stage 3 synchronous sidecar.

This module uses duck typing and does not import SAPIEN, so extraction and
command logging remain testable without starting a simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Literal, Mapping, MutableMapping, Optional, Tuple

import numpy as np

from .simulator_sidecar import PhysicsSampleClock, Stage3SidecarWriter

GRIPPER_HOLD_MODES = ("preserve_drive_target", "match_realised_state")
GripperHoldMode = Literal["preserve_drive_target", "match_realised_state"]


def _call_or_value(value: Any) -> Any:
    return value() if callable(value) else value


def _entity_name(entity: Any) -> str:
    for attribute in ("get_name", "name"):
        if hasattr(entity, attribute):
            name = _call_or_value(getattr(entity, attribute))
            if name is not None:
                return str(name)
    raise ValueError(f"Cannot read entity name from {type(entity).__name__}")


def _entity_actor_id(entity: Any) -> int:
    """Read SAPIEN's per-scene actor ID without palette conversion."""
    source = entity
    component_entity = getattr(source, "entity", None)
    if component_entity is None and hasattr(source, "get_entity"):
        component_entity = _call_or_value(getattr(source, "get_entity"))
    if component_entity is not None:
        entity = component_entity
    for attribute in ("get_per_scene_id", "per_scene_id", "get_id", "id"):
        if hasattr(entity, attribute):
            raw = _call_or_value(getattr(entity, attribute))
            if raw is not None:
                actor_id = int(raw)
                if actor_id < 0 or actor_id > np.iinfo(np.uint32).max:
                    raise ValueError(f"Actor ID outside uint32 range: {actor_id}")
                return actor_id
    raise ValueError(f"Cannot read actor ID from {_entity_name(source)!r}")


def _pose_wxyz(source: Any) -> np.ndarray:
    pose = _call_or_value(getattr(source, "get_pose")) if hasattr(source, "get_pose") else source
    if hasattr(pose, "p") and hasattr(pose, "q"):
        result = np.concatenate(
            [np.asarray(pose.p, dtype=np.float64), np.asarray(pose.q, dtype=np.float64)]
        )
    else:
        result = np.asarray(pose, dtype=np.float64)
    if result.shape != (7,) or not np.all(np.isfinite(result)):
        raise ValueError("Actor pose must be finite [xyz,qw,qx,qy,qz]")
    return result


def _scene_entities(scene: Any) -> Tuple[Any, ...]:
    entities = list(scene.get_all_actors())
    if hasattr(scene, "get_all_articulations"):
        for articulation in scene.get_all_articulations():
            if hasattr(articulation, "get_links"):
                entities.extend(articulation.get_links())
    unique: MutableMapping[int, Any] = {}
    for entity in entities:
        unique.setdefault(id(entity), entity)
    return tuple(unique.values())


def build_actor_id_map(scene: Any) -> Mapping[str, Any]:
    """Return full scene name-to-ID and ID-to-name maps, preserving duplicates."""
    name_to_ids: Dict[str, list[int]] = {}
    id_to_name: Dict[str, str] = {}
    for entity in _scene_entities(scene):
        name = _entity_name(entity)
        actor_id = _entity_actor_id(entity)
        name_to_ids.setdefault(name, []).append(actor_id)
        old = id_to_name.setdefault(str(actor_id), name)
        if old != name:
            raise ValueError(f"Actor ID {actor_id} maps to both {old!r} and {name!r}")
    for ids in name_to_ids.values():
        ids.sort()
    return {
        "id_semantics": "raw_sapien_segmentation_channel_1_per_scene_actor_id",
        "name_to_ids": dict(sorted(name_to_ids.items())),
        "id_to_name": dict(sorted(id_to_name.items(), key=lambda item: int(item[0]))),
    }


def actor_source_ids(source: Any) -> Tuple[int, ...]:
    """Resolve a RoboTwin Actor wrapper to rigid-entity or articulation-link IDs."""
    raw = getattr(source, "actor", source)
    if hasattr(raw, "get_links"):
        ids = tuple(sorted(_entity_actor_id(link) for link in raw.get_links()))
    else:
        ids = (_entity_actor_id(raw),)
    if not ids:
        raise ValueError("Related actor has no per-scene IDs")
    return ids


def actual_normalized_gripper_state(robot: Any, arm: str) -> float:
    """Read physical gripper qpos and normalize it with embodiment limits."""
    articulation = getattr(robot, f"{arm}_entity")
    gripper_pairs = getattr(robot, f"{arm}_gripper")
    scale = np.asarray(getattr(robot, f"{arm}_gripper_scale"), dtype=np.float64)
    if not gripper_pairs:
        raise ValueError(f"{arm} gripper has no active joint")
    if scale.shape != (2,) or scale[1] == scale[0]:
        raise ValueError(f"Invalid {arm} gripper scale")
    base_joint = gripper_pairs[0][0]
    active_joints = list(articulation.get_active_joints())
    try:
        joint_index = active_joints.index(base_joint)
    except ValueError as error:
        raise ValueError(f"{arm} gripper base joint is not active") from error
    qpos = np.asarray(articulation.get_qpos(), dtype=np.float64)
    normalized = (float(qpos[joint_index]) - float(scale[0])) / float(scale[1] - scale[0])
    return float(np.clip(normalized, 0.0, 1.0))


def commanded_normalized_gripper_drive_target(robot: Any, arm: str) -> float:
    """Read the normalized actuator drive target currently producing grasp force."""
    gripper_pairs = getattr(robot, f"{arm}_gripper")
    scale = np.asarray(getattr(robot, f"{arm}_gripper_scale"), dtype=np.float64)
    if not gripper_pairs:
        raise ValueError(f"{arm} gripper has no active joint")
    if scale.shape != (2,) or scale[1] == scale[0]:
        raise ValueError(f"Invalid {arm} gripper scale")
    base_joint = gripper_pairs[0][0]
    if not hasattr(base_joint, "get_drive_target"):
        raise ValueError(f"{arm} gripper base joint does not expose its drive target")
    raw_target = np.asarray(base_joint.get_drive_target(), dtype=np.float64).reshape(-1)
    if raw_target.size != 1 or not np.all(np.isfinite(raw_target)):
        raise ValueError(f"Invalid {arm} gripper drive target")
    normalized = (float(raw_target[0]) - float(scale[0])) / float(scale[1] - scale[0])
    return float(np.clip(normalized, 0.0, 1.0))


def feedback_preload_drive_target(
    *, anchor: float, realised: float, offset: float, gain: float
) -> float:
    values = np.asarray([anchor, realised, offset, gain], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Feedback preload values must be finite")
    if not 0.0 <= anchor <= 1.0 or not 0.0 <= realised <= 1.0:
        raise ValueError("Feedback preload anchor and realised state must be in [0,1]")
    if not 0.0 < offset <= 1.0 or gain < 0.0:
        raise ValueError("Feedback preload offset must be positive and gain non-negative")
    target = anchor - offset + gain * (anchor - realised)
    return float(np.clip(target, 0.0, 1.0))


def actual_arm_joint_state(robot: Any, arm: str) -> np.ndarray:
    articulation = getattr(robot, f"{arm}_entity")
    active_joints = list(articulation.get_active_joints())
    qpos = np.asarray(articulation.get_qpos(), dtype=np.float64)
    joints = list(getattr(robot, f"{arm}_arm_joints"))
    result = np.asarray([qpos[active_joints.index(joint)] for joint in joints], dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"Non-finite {arm} arm joint state")
    return result


def _body_entity(body: Any) -> Any:
    return getattr(body, "entity", body)


def contact_records(
    contacts: Iterable[Any], *, physics_step: int, frame_index: int
) -> Tuple[Mapping[str, Any], ...]:
    records = []
    for contact_index, contact in enumerate(contacts):
        bodies = tuple(contact.bodies)
        if len(bodies) != 2:
            raise ValueError("SAPIEN contact must contain exactly two bodies")
        entities = tuple(_body_entity(body) for body in bodies)
        common = {
            "physics_step": int(physics_step),
            "frame_index": int(frame_index),
            "contact_index": int(contact_index),
            "body0": _entity_name(entities[0]),
            "body1": _entity_name(entities[1]),
            "body0_actor_id": _entity_actor_id(entities[0]),
            "body1_actor_id": _entity_actor_id(entities[1]),
        }
        for point_index, point in enumerate(contact.points):
            point_record = dict(common)
            point_record["point_index"] = int(point_index)
            point_record["point"] = np.asarray(point.position, dtype=np.float64)
            for source_name, output_name in (
                ("normal", "normal"),
                ("impulse", "impulse"),
                ("separation", "separation_m"),
            ):
                if hasattr(point, source_name):
                    point_record[output_name] = _call_or_value(getattr(point, source_name))
            records.append(point_record)
    return tuple(records)


def _sequence_length(control: Optional[Mapping[str, Any]], kind: str) -> int:
    if control is None:
        return 0
    if kind == "arm":
        return int(np.asarray(control["position"]).shape[0])
    return int(control["num_step"])


def _applied_command_record(
    control_seq: Mapping[str, Optional[Mapping[str, Any]]], control_index: int
) -> Mapping[str, Any]:
    record: Dict[str, Any] = {"control_sequence_index": int(control_index)}
    for arm in ("left", "right"):
        arm_control = control_seq[f"{arm}_arm"]
        if arm_control is not None and control_index < _sequence_length(arm_control, "arm"):
            record[f"{arm}_arm_position"] = np.asarray(arm_control["position"])[control_index]
            record[f"{arm}_arm_velocity"] = np.asarray(arm_control["velocity"])[control_index]
        else:
            record[f"{arm}_arm_position"] = None
            record[f"{arm}_arm_velocity"] = None
        gripper = control_seq[f"{arm}_gripper"]
        if gripper is not None and control_index < _sequence_length(gripper, "gripper"):
            record[f"{arm}_gripper_normalized"] = float(gripper["result"][control_index])
            record[f"{arm}_gripper_step_limit"] = float(gripper["per_step"])
        else:
            record[f"{arm}_gripper_normalized"] = None
            record[f"{arm}_gripper_step_limit"] = None
    return record


@dataclass(frozen=True)
class HeldLowLevelState:
    left_arm_position: np.ndarray
    right_arm_position: np.ndarray
    left_gripper: float
    right_gripper: float
    left_gripper_drive_target: float
    right_gripper_drive_target: float


class RoboTwinSidecarAdapter:
    """Execute RoboTwin dense commands while producing a synchronous sidecar."""

    def __init__(
        self,
        task: Any,
        output_dir: Path,
        *,
        related_actor_sources: Mapping[str, Any],
        metadata: Mapping[str, Any],
        physics_hz: int = 250,
        sample_hz: int = 30,
        compression_level: int = 4,
    ) -> None:
        self.task = task
        self.related_actor_sources = dict(related_actor_sources)
        if not self.related_actor_sources:
            raise ValueError("At least one related actor is required")
        self.clock = PhysicsSampleClock(physics_hz=physics_hz, sample_hz=sample_hz)
        self.physics_step = 0
        self.latest_frame_index = -1
        self.head_camera = self._find_head_camera()
        height = int(getattr(self.head_camera, "height"))
        width = int(getattr(self.head_camera, "width"))
        self.writer = Stage3SidecarWriter(
            output_dir,
            actor_names=tuple(self.related_actor_sources),
            actor_id_map=build_actor_id_map(task.scene),
            frame_shape=(height, width),
            metadata=metadata,
            compression_level=compression_level,
        )
        first = self.clock.pop_due_frame(0)
        if first != 0:
            raise AssertionError("Clock did not expose frame zero")
        self._capture_frame(first)

    def _find_head_camera(self) -> Any:
        cameras = self.task.cameras
        for name, camera in zip(cameras.static_camera_name, cameras.static_camera_list):
            if name == "head_camera":
                return camera
        raise ValueError("RoboTwin head_camera is not configured")

    def _nearest_frame_index(self, physics_step: int) -> int:
        numerator = int(physics_step) * self.clock.sample_hz * 2 + self.clock.physics_hz
        return numerator // (2 * self.clock.physics_hz)

    def _capture_frame(self, frame_index: int) -> None:
        self.task._update_render()
        self.head_camera.take_picture()
        color = np.asarray(self.head_camera.get_picture("Color"))
        rgb = (color[..., :3] * 255.0).clip(0, 255).astype(np.uint8)
        segmentation = np.asarray(self.head_camera.get_picture("Segmentation"))
        if segmentation.ndim != 3 or segmentation.shape[-1] < 2:
            raise ValueError("SAPIEN Segmentation must have at least two channels")
        raw_ids = segmentation[..., 1]
        if np.any(raw_ids < 0) or np.any(raw_ids > np.iinfo(np.uint32).max):
            raise ValueError("Raw actor-ID mask outside uint32 range")
        actor_id_mask = raw_ids.astype(np.uint32, copy=False)
        self.writer.append_frame(
            frame_index=frame_index,
            physics_step=self.physics_step,
            simulator_time_seconds=self.physics_step / self.clock.physics_hz,
            rgb=rgb,
            actor_id_mask=actor_id_mask,
            actor_pose_wxyz={
                name: _pose_wxyz(source) for name, source in self.related_actor_sources.items()
            },
            left_eef_pose_wxyz=np.asarray(self.task.robot.get_left_ee_pose(), dtype=np.float64),
            right_eef_pose_wxyz=np.asarray(self.task.robot.get_right_ee_pose(), dtype=np.float64),
            left_gripper=actual_normalized_gripper_state(self.task.robot, "left"),
            right_gripper=actual_normalized_gripper_state(self.task.robot, "right"),
            camera_intrinsic_cv=np.asarray(self.head_camera.get_intrinsic_matrix()),
            camera_extrinsic_cv=np.asarray(self.head_camera.get_extrinsic_matrix()),
            camera_cam2world_gl=np.asarray(self.head_camera.get_model_matrix()),
        )
        self.latest_frame_index = int(frame_index)

    def _step_after_applied_command(self, command: Mapping[str, Any]) -> None:
        next_step = self.physics_step + 1
        self.writer.append_command({"physics_step": next_step, **command})
        self.task.scene.step()
        self.physics_step = next_step
        nearest_frame = self._nearest_frame_index(next_step)
        self.writer.append_contacts(
            contact_records(
                self.task.scene.get_contacts(), physics_step=next_step, frame_index=nearest_frame
            )
        )
        due = self.clock.pop_due_frame(next_step)
        if due is not None:
            self._capture_frame(due)

    def take_dense_action(self, control_seq: Mapping[str, Any], save_freq: int = -1) -> bool:
        """Drop-in replacement for RoboTwin ``take_dense_action`` with logging."""
        if save_freq not in (-1, None):
            raise ValueError("Stage 3 uses its sidecar sampler; RoboTwin save_freq must be disabled")
        left_arm = control_seq["left_arm"]
        left_gripper = control_seq["left_gripper"]
        right_arm = control_seq["right_arm"]
        right_gripper = control_seq["right_gripper"]
        max_length = max(
            _sequence_length(left_arm, "arm"),
            _sequence_length(left_gripper, "gripper"),
            _sequence_length(right_arm, "arm"),
            _sequence_length(right_gripper, "gripper"),
        )
        for index in range(max_length):
            if left_arm is not None and index < _sequence_length(left_arm, "arm"):
                self.task.robot.set_arm_joints(
                    left_arm["position"][index], left_arm["velocity"][index], "left"
                )
            if left_gripper is not None and index < _sequence_length(left_gripper, "gripper"):
                self.task.robot.set_gripper(
                    left_gripper["result"][index], "left", left_gripper["per_step"]
                )
            if right_arm is not None and index < _sequence_length(right_arm, "arm"):
                self.task.robot.set_arm_joints(
                    right_arm["position"][index], right_arm["velocity"][index], "right"
                )
            if right_gripper is not None and index < _sequence_length(right_gripper, "gripper"):
                self.task.robot.set_gripper(
                    right_gripper["result"][index], "right", right_gripper["per_step"]
                )
            self._step_after_applied_command(_applied_command_record(control_seq, index))
        return True

    def replay_command_log(
        self,
        commands_path: Path,
        *,
        minimum_physics_step: int | None = None,
        maximum_physics_step: int | None = None,
    ) -> Mapping[str, Any]:
        """Replay an inclusive interval of frozen low-level commands."""
        path = Path(commands_path)
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if minimum_physics_step is not None:
            minimum_physics_step = int(minimum_physics_step)
            if minimum_physics_step < 1:
                raise ValueError("Replay start must be a positive physics step")
        if (
            minimum_physics_step is not None
            and maximum_physics_step is not None
            and minimum_physics_step > int(maximum_physics_step)
        ):
            raise ValueError("Replay start must not exceed the inclusive cutoff")
        if minimum_physics_step is not None:
            records = [
                record
                for record in records
                if int(record.get("physics_step", -1)) >= minimum_physics_step
            ]
        if maximum_physics_step is not None:
            maximum_physics_step = int(maximum_physics_step)
            if maximum_physics_step < 1:
                raise ValueError("Replay cutoff must be a positive physics step")
            records = [
                record
                for record in records
                if int(record.get("physics_step", -1)) <= maximum_physics_step
            ]
        if not records:
            raise ValueError("Canonical command log is empty after applying the cutoff")
        for record_index, record in enumerate(records):
            expected_step = self.physics_step + 1
            if int(record.get("physics_step", -1)) != expected_step:
                raise ValueError(
                    f"Canonical command step mismatch at record {record_index}: "
                    f"expected {expected_step}, got {record.get('physics_step')}"
                )
            for arm in ("left", "right"):
                position = record.get(f"{arm}_arm_position")
                velocity = record.get(f"{arm}_arm_velocity")
                if (position is None) != (velocity is None):
                    raise ValueError(f"Incomplete {arm} arm command at record {record_index}")
                if position is not None:
                    self.task.robot.set_arm_joints(
                        np.asarray(position, dtype=np.float64),
                        np.asarray(velocity, dtype=np.float64),
                        arm,
                    )
                gripper = record.get(f"{arm}_gripper_normalized")
                step_limit = record.get(f"{arm}_gripper_step_limit")
                if (gripper is None) != (step_limit is None):
                    raise ValueError(f"Incomplete {arm} gripper command at record {record_index}")
                if gripper is not None:
                    self.task.robot.set_gripper(float(gripper), arm, float(step_limit))
            payload = dict(record)
            del payload["physics_step"]
            self._step_after_applied_command(payload)
        result = {
            "command_count": len(records),
            "final_physics_step": self.physics_step,
            "final_frame_index": self.latest_frame_index,
        }
        if minimum_physics_step is not None:
            result["minimum_physics_step"] = minimum_physics_step
        if maximum_physics_step is not None:
            result["maximum_physics_step"] = maximum_physics_step
        return result

    def freeze_low_level_state(self) -> HeldLowLevelState:
        return HeldLowLevelState(
            left_arm_position=actual_arm_joint_state(self.task.robot, "left"),
            right_arm_position=actual_arm_joint_state(self.task.robot, "right"),
            left_gripper=actual_normalized_gripper_state(self.task.robot, "left"),
            right_gripper=actual_normalized_gripper_state(self.task.robot, "right"),
            left_gripper_drive_target=commanded_normalized_gripper_drive_target(
                self.task.robot, "left"
            ),
            right_gripper_drive_target=commanded_normalized_gripper_drive_target(
                self.task.robot, "right"
            ),
        )

    def hold_one_physics_step(
        self,
        held: HeldLowLevelState,
        *,
        gripper_hold_mode: GripperHoldMode = "preserve_drive_target",
        active_gripper_preload_feedback: Mapping[str, Any] | None = None,
    ) -> None:
        if gripper_hold_mode not in GRIPPER_HOLD_MODES:
            raise ValueError(f"Unknown gripper hold mode: {gripper_hold_mode!r}")
        zeros_left = np.zeros_like(held.left_arm_position)
        zeros_right = np.zeros_like(held.right_arm_position)
        preserve_force = gripper_hold_mode == "preserve_drive_target"
        left_gripper_command = (
            held.left_gripper_drive_target if preserve_force else held.left_gripper
        )
        right_gripper_command = (
            held.right_gripper_drive_target if preserve_force else held.right_gripper
        )
        feedback_record: Dict[str, Any] = {}
        feedback_enabled = active_gripper_preload_feedback is not None
        if feedback_enabled:
            if not preserve_force:
                raise ValueError("Feedback preload requires preserve_drive_target mode")
            required = {"active_arm", "offset", "gain"}
            if set(active_gripper_preload_feedback) != required:
                raise ValueError(f"Feedback preload must contain exactly {sorted(required)}")
            active_arm = str(active_gripper_preload_feedback["active_arm"])
            if active_arm not in {"left", "right"}:
                raise ValueError(f"Unknown feedback preload active arm: {active_arm!r}")
            anchor = held.left_gripper if active_arm == "left" else held.right_gripper
            realised = actual_normalized_gripper_state(self.task.robot, active_arm)
            feedback_command = feedback_preload_drive_target(
                anchor=anchor,
                realised=realised,
                offset=float(active_gripper_preload_feedback["offset"]),
                gain=float(active_gripper_preload_feedback["gain"]),
            )
            if active_arm == "left":
                left_gripper_command = feedback_command
            else:
                right_gripper_command = feedback_command
            feedback_record = {
                "feedback_preload_active_arm": active_arm,
                "feedback_preload_anchor": anchor,
                "feedback_preload_realised_before_command": realised,
                "feedback_preload_offset": float(active_gripper_preload_feedback["offset"]),
                "feedback_preload_gain": float(active_gripper_preload_feedback["gain"]),
            }
        self.task.robot.set_arm_joints(held.left_arm_position, zeros_left, "left")
        self.task.robot.set_arm_joints(held.right_arm_position, zeros_right, "right")
        self.task.robot.set_gripper(left_gripper_command, "left", 0.0)
        self.task.robot.set_gripper(right_gripper_command, "right", 0.0)
        self._step_after_applied_command(
            {
                "control_sequence_index": 0,
                "mode": (
                    "hold_realised_eef_with_closed_loop_gripper_preload"
                    if feedback_enabled
                    else (
                        "hold_realised_eef_with_preserved_gripper_drive_target"
                        if preserve_force
                        else "hold_realised_low_level_state"
                    )
                ),
                "left_arm_position": held.left_arm_position,
                "left_arm_velocity": zeros_left,
                "left_gripper_normalized": left_gripper_command,
                "left_gripper_step_limit": 0.0,
                "left_gripper_realised_anchor": held.left_gripper,
                "right_arm_position": held.right_arm_position,
                "right_arm_velocity": zeros_right,
                "right_gripper_normalized": right_gripper_command,
                "right_gripper_step_limit": 0.0,
                "right_gripper_realised_anchor": held.right_gripper,
                **feedback_record,
            }
        )

    def hold_until_frame(
        self,
        held: HeldLowLevelState,
        target_frame_index: int,
        *,
        gripper_hold_mode: GripperHoldMode = "preserve_drive_target",
        active_gripper_preload_feedback: Mapping[str, Any] | None = None,
    ) -> None:
        target_step = self.clock.physics_step_for_frame(target_frame_index)
        if target_step < self.physics_step:
            raise ValueError("Target frame is already in the past")
        while self.physics_step < target_step:
            self.hold_one_physics_step(
                held,
                gripper_hold_mode=gripper_hold_mode,
                active_gripper_preload_feedback=active_gripper_preload_feedback,
            )
        if self.latest_frame_index != target_frame_index:
            raise RuntimeError("Hold ended without capturing the requested frame")

    def finalize(self, *, status: str, reason: str) -> Mapping[str, str]:
        return self.writer.finalize(status=status, reason=reason)
