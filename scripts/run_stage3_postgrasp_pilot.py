#!/usr/bin/env python3
"""Stable post-grasp Stage 3 pilot runner v2.1.

This runner is intentionally separate from the frozen pre-contact Stage 3
workflow.  It reuses the accepted seed-0 reset and the already executed
canonical low-level grasp/retention commands, inserts one fixed nine-frame
post-grasp hold, saves one SAPIEN physics checkpoint per task, and forks the
three branches from that checkpoint.  V2 adds fixed Cartesian waypoints,
normalisation evidence, provenance-complete log splicing, and a terminal hold
without realised-joint re-anchoring.  V2.1 replaces repeated waypoint execution
with one constrained plan retimed onto a fixed shared clock.  The Stage 2
normalisation audit keeps exact p01/p99 and zero clipping hard, but records the
later symmetric interior-margin heuristic only as a warning.  This runner never
imports or runs BWM/SAM2.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import difflib
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Mapping, NamedTuple, Sequence

import h5py
import numpy as np
import yaml


TASKS = ("adjust_bottle", "stack_blocks_two", "move_can_pot")
BRANCHES = ("A", "A_prime", "A0")
SEED = 0
HISTORY_FRAMES = 9
FUTURE_FRAMES = 132
REFERENCE_FRAMES = 141
TPG_LOCAL = 8
TE_LOCAL = 140
PHYSICS_HZ = 250
SAMPLE_HZ = 30

PROTOCOL_V2 = "stable_postgrasp_cartesian_waypoint_v2"
PROTOCOL_V21 = "stable_postgrasp_fixed_time_cartesian_v2_1"
PROTOCOL_V21_PLAN_ONLY = (
    "stable_postgrasp_boundary_plan_only_v2_1_stage2_guard_corrected"
)
PLAN_ONLY_BRANCH = "boundary_plan_only"
V1_PROTOCOL = "stable_postgrasp_checkpoint_v1"
V1_ADJUST_A_ARTIFACT_ROOT = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_postgrasp_three_task_seed000_pilot_20260825_06"
)
V1_ADJUST_A_RAW_ARTIFACT_ROOT = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_postgrasp_three_task_seed000_pilot_20260825_05"
)
V1_EXECUTED_RUNNER_SHA256 = (
    "9dcd1a8391101c8632e46d2916bc78ec1fea71a0bb6ffb0148949fb6a6b46b10"
)
V1_DIAGNOSIS_SHA256 = (
    "be70e3b301820bc1848dfa2cc5e69bba5d47f493fd019174ce1b7ba00347d6ee"
)
V1_DIAGNOSIS_MD_SHA256 = (
    "86125a4d41822dad070bdb160b295988a813d1ed7a84afeea6908f5fd57bb501"
)

# A waypoint is emitted for every <=5 mm of registered planar motion.  This is
# a fixed spatial resolution, not an adjustable sampling knob.  Reducing the
# waypoint count after seeing simulator behaviour is forbidden.
CARTESIAN_WAYPOINT_MAX_XY_STEP_M = 0.005
# V2.1 freezes one real second for terminal observation.  The remaining
# t_pg-to-t_e physics steps are the common movement interval for every task and
# branch.  This is a clock formula, not a branch-dependent tuning parameter.
V21_TERMINAL_HOLD_SECONDS = 1.0
V21_TERMINAL_HOLD_PHYSICS_STEPS = int(PHYSICS_HZ * V21_TERMINAL_HOLD_SECONDS)
V21_MOVEMENT_START_LOCAL_FRAME = TPG_LOCAL + 1
V21_MOVEMENT_COMPLETE_LOCAL_FRAME = 110
V21_TERMINAL_HOLD_START_LOCAL_FRAME = V21_MOVEMENT_COMPLETE_LOCAL_FRAME + 1
# cuRobo PoseCostMetric order is angular xyz, then linear xyz.  Hold all
# orientation axes and world/base z; x/y are the registered planar variables.
V21_CUROBO_HOLD_VEC_WEIGHT = (1.0, 1.0, 1.0, 0.0, 0.0, 1.0)
POSITION_RESTORE_TOLERANCE_M = 0.0005
ROTATION_RESTORE_TOLERANCE_RAD = 0.005
SAFETY_SETTLING_MULTIPLIER = 2.0
SAFETY_FLOAT32_ULP_MULTIPLIER = 8.0
STABILISATION_TARGET_GUARD_MULTIPLIER = 2.0
# The frozen v2 guard measured settling from v1 frames 32--140 inclusive.
# Stack and Move have no accepted v2 history yet, so their task-specific
# boundary-only launch measures the same fixed 109-frame common hold before
# stabilisation.  This is not a search window or a branch-dependent setting.
TASK_SPECIFIC_SETTLING_FRAMES = REFERENCE_FRAMES - 32

NORMALISATION_GUARD_AUDIT_HASHES = {
    "docs/stage2_normalization_safety_guard_audit.md": (
        "c117977dc8f6b7595b1ac3ae0054cfb5c6292975bdb0ca9f1f491e4927ce5131"
    ),
    "docs/stage2_normalization_safety_guard_audit.json": (
        "85abd3b5e67ea86b2bd6c68cf749c8da9176f7e5bd9b6ca00e9f62bddbf3024d"
    ),
    "docs/stage3_stack_move_v21_plan_only_handoff.md": (
        "c80df5f562620e7fc327e4941c1c7ccb18afc2985b060597eb10d4238db0b8d4"
    ),
    "docs/stage3_stack_move_v21_plan_only_gate.json": (
        "9c973797932b0517978ae039ee1e0c871dd8f3688e7973645ab2519bd680b177"
    ),
}

EEF14_NAMES = (
    "left_eef_pos_x_m",
    "left_eef_pos_y_m",
    "left_eef_pos_z_m",
    "left_eef_rot_euler_x_rad",
    "left_eef_rot_euler_y_rad",
    "left_eef_rot_euler_z_rad",
    "left_gripper_open",
    "right_eef_pos_x_m",
    "right_eef_pos_y_m",
    "right_eef_pos_z_m",
    "right_eef_rot_euler_x_rad",
    "right_eef_rot_euler_y_rad",
    "right_eef_rot_euler_z_rad",
    "right_gripper_open",
)
POSITION_DIMS = (0, 1, 2, 7, 8, 9)
ROTATION_DIMS = (3, 4, 5, 10, 11, 12)
GRIPPER_DIMS = (6, 13)

ATTEMPT09 = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_simulator_attempt_09_shared_command_replay"
)
STAT_JSON = Path("/root/autodl-tmp/stage1/upstreams/boundless-world-model/demo/stat.json")

EXPECTED_HASHES = {
    "config": "6e5c62760536ca8c4b885d891410acedd830a579298fe70dab1f3db750a9a771",
    "attempt09_manifest": "281c26b9b1695504245ca989eb66bc51f2af9619b87e18235277e68ef03bb965",
    "accepted_states": "3882f605abc5cb8ec67a5cb52edab61782b4ec6da0a0bf59316554e2e50ca731",
    "stat_json": "77bd14fad80f855a28bb6767e379aac44660a1a588568ed0a2f8f2806a68c06c",
}

TASK_INPUTS = {
    "adjust_bottle": {
        "state_id": "adjust_bottle_seed_000_lift_00",
        "target": "bottle",
        "intervention": "camera_horizontal_world_minus_x_m",
        "A": 0.10,
        "A_prime": 0.04,
        "separation_px": 32.0,
    },
    "stack_blocks_two": {
        "state_id": "stack_blocks_two_seed_000_contact_nearmiss_01",
        "target": "red_block",
        "reference": "green_block",
        "intervention": "lateral_goal_offset_relative_to_green_m",
        "A": 0.01,
        "A_prime": 0.07,
        "separation_px": 32.0,
    },
    "move_can_pot": {
        "state_id": "move_can_pot_seed_000_direction_d08_p00",
        "target": "can",
        "reference": "pot",
        "intervention": "planar_direction_degrees_at_0p08m",
        "A": {"angle_degrees": 0.0, "distance_m": 0.08},
        "A_prime": {"angle_degrees": 90.0, "distance_m": 0.08},
        "separation_px": 49.594,
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jsonable(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def initialise_launch_marker(
    *, execution_index: int, task: str, branch: str
) -> Mapping[str, Any]:
    """Create the new accounting record without claiming scientific action."""

    return {
        "execution_index": int(execution_index),
        "task": str(task),
        "branch": str(branch),
        "seed": SEED,
        "launched_at_utc": utc_now(),
        "counts_as_simulator_execution": True,
        "planner_attempted": [],
        "intervention_command_emitted": False,
        "scientific_launch": False,
    }


def record_planner_attempt(marker_path: Path, *, branch: str) -> None:
    marker = read_json(marker_path)
    attempts = list(marker.get("planner_attempted", []))
    attempts.append({"branch": str(branch), "at_utc": utc_now()})
    marker["planner_attempted"] = attempts
    write_json(marker_path, marker)


def record_intervention_command_emitted(marker_path: Path, *, branch: str) -> None:
    """Mark science only immediately before the first real simulator command."""

    marker = read_json(marker_path)
    if marker.get("intervention_command_emitted"):
        raise RuntimeError("intervention_command_emitted_marker_already_set")
    timestamp = utc_now()
    marker.update(
        intervention_command_emitted=True,
        intervention_command_emitted_at_utc=timestamp,
        intervention_branch=str(branch),
        scientific_launch=True,
        # Compatibility alias for readers of the earlier runner.  Its meaning
        # is corrected here: it is written only when a command is emitted.
        intervention_started_at_utc=timestamp,
    )
    write_json(marker_path, marker)


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def physics_step_for_frame(frame: int) -> int:
    return (int(frame) * PHYSICS_HZ * 2 + SAMPLE_HZ) // (2 * SAMPLE_HZ)


def nearest_frame(step: int) -> int:
    return (int(step) * SAMPLE_HZ * 2 + PHYSICS_HZ) // (2 * PHYSICS_HZ)


def _source_phase_record(
    *,
    phase: str,
    path: Path,
    source_step_range: Sequence[int],
    destination_step_range: Sequence[int],
    row_count: int,
) -> Mapping[str, Any]:
    return {
        "phase": phase,
        "source_path": str(Path(path)),
        "source_sha256": sha256_file(Path(path)),
        "source_physics_step_range_inclusive": [
            int(source_step_range[0]),
            int(source_step_range[1]),
        ],
        "destination_physics_step_range_inclusive": [
            int(destination_step_range[0]),
            int(destination_step_range[1]),
        ],
        "row_count": int(row_count),
    }


def splice_reference_log_rows(
    *,
    canonical_path: Path,
    suffix_path: Path,
    history_start_global: int,
    tpg_global: int,
    is_contact_log: bool,
) -> tuple[list[dict[str, Any]], list[Mapping[str, Any]]]:
    """Splice canonical nine-frame history and the matching raw suffix.

    This function deliberately has no branch-name special case.  Recovered A,
    A-prime and A0 all use the same source rule, which prevents the v1
    canonical-only recovered-A regression.
    """

    canonical_path = Path(canonical_path)
    suffix_path = Path(suffix_path)
    lower = physics_step_for_frame(int(history_start_global))
    boundary = physics_step_for_frame(int(tpg_global))
    suffix_end = physics_step_for_frame(FUTURE_FRAMES)
    offset = physics_step_for_frame(TPG_LOCAL)
    output: list[dict[str, Any]] = []
    provenance: list[Mapping[str, Any]] = []

    canonical_rows = [
        row
        for row in load_lines(canonical_path)
        if lower < int(row["physics_step"]) <= boundary
    ]
    for row in canonical_rows:
        item = dict(row)
        item["physics_step"] = int(row["physics_step"]) - lower
        if is_contact_log:
            item["frame_index"] = nearest_frame(item["physics_step"])
        output.append(item)
    provenance.append(
        _source_phase_record(
            phase="shared_history",
            path=canonical_path,
            source_step_range=(lower + 1, boundary),
            destination_step_range=(1, boundary - lower),
            row_count=len(canonical_rows),
        )
    )

    same_source = canonical_path.resolve() == suffix_path.resolve()
    if same_source:
        source_lower = boundary
        source_upper = physics_step_for_frame(tpg_global + FUTURE_FRAMES)
        suffix_rows = [
            row
            for row in load_lines(suffix_path)
            if source_lower < int(row["physics_step"]) <= source_upper
        ]
        for row in suffix_rows:
            item = dict(row)
            item["physics_step"] = int(row["physics_step"]) - lower
            if is_contact_log:
                item["frame_index"] = nearest_frame(item["physics_step"])
            output.append(item)
        destination_range = (boundary - lower + 1, source_upper - lower)
        source_range = (source_lower + 1, source_upper)
    else:
        suffix_rows = [
            row
            for row in load_lines(suffix_path)
            if 0 < int(row["physics_step"]) <= suffix_end
        ]
        for row in suffix_rows:
            item = dict(row)
            item["physics_step"] = int(row["physics_step"]) + offset
            if is_contact_log:
                item["frame_index"] = nearest_frame(item["physics_step"])
            output.append(item)
        destination_range = (offset + 1, offset + suffix_end)
        source_range = (1, suffix_end)
    provenance.append(
        _source_phase_record(
            phase="branch_suffix",
            path=suffix_path,
            source_step_range=source_range,
            destination_step_range=destination_range,
            row_count=len(suffix_rows),
        )
    )
    if any(
        int(output[index]["physics_step"])
        > int(output[index + 1]["physics_step"])
        for index in range(len(output) - 1)
    ):
        raise RuntimeError("spliced_log_physics_steps_not_monotonic")
    return output, provenance


def quat_geodesic(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left = left / np.linalg.norm(left, axis=-1, keepdims=True)
    right = right / np.linalg.norm(right, axis=-1, keepdims=True)
    cosine = np.abs(np.sum(left * right, axis=-1))
    return 2.0 * np.arccos(np.clip(cosine, 0.0, 1.0))


def frozen_eef_restore_comparator(
    canonical_pose_wxyz: np.ndarray,
    restored_pose_wxyz: np.ndarray,
    *,
    position_tolerance_m: float,
    rotation_tolerance_rad: float,
) -> Mapping[str, Any]:
    """Apply the existing Stage 3 EEF position/quaternion comparator unchanged."""
    canonical = np.asarray(canonical_pose_wxyz, dtype=np.float64)
    restored = np.asarray(restored_pose_wxyz, dtype=np.float64)
    finite = bool(
        canonical.shape == (7,)
        and restored.shape == (7,)
        and np.isfinite(canonical).all()
        and np.isfinite(restored).all()
        and np.isfinite(position_tolerance_m)
        and np.isfinite(rotation_tolerance_rad)
    )
    if not finite:
        return {
            "passed": False,
            "finite": False,
            "position_difference_m": None,
            "rotation_difference_rad": None,
            "position_tolerance_m": float(position_tolerance_m),
            "rotation_tolerance_rad": float(rotation_tolerance_rad),
        }
    position = float(np.linalg.norm(canonical[:3] - restored[:3]))
    rotation = float(quat_geodesic(canonical[None, 3:], restored[None, 3:])[0])
    passed = bool(
        np.isfinite(position)
        and np.isfinite(rotation)
        and position <= float(position_tolerance_m)
        and rotation <= float(rotation_tolerance_rad)
    )
    return {
        "passed": passed,
        "finite": bool(np.isfinite(position) and np.isfinite(rotation)),
        "position_difference_m": position,
        "rotation_difference_rad": rotation,
        "position_tolerance_m": float(position_tolerance_m),
        "rotation_tolerance_rad": float(rotation_tolerance_rad),
    }


def quat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.asarray(left, dtype=np.float64)
    w2, x2, y2, z2 = np.asarray(right, dtype=np.float64)
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_conjugate(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).copy()
    result[1:] *= -1.0
    return result


def quat_rotate(value: np.ndarray, vector: np.ndarray) -> np.ndarray:
    q = np.asarray(value, dtype=np.float64)
    q = q / np.linalg.norm(q)
    pure = np.concatenate([[0.0], np.asarray(vector, dtype=np.float64)])
    return quat_mul(quat_mul(q, pure), quat_conjugate(q))[1:]


def relative_pose(target: np.ndarray, eef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inverse = quat_conjugate(eef[3:] / np.linalg.norm(eef[3:]))
    translation = quat_rotate(inverse, target[:3] - eef[:3])
    rotation = quat_mul(inverse, target[3:] / np.linalg.norm(target[3:]))
    return translation, rotation


def load_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dump_lines(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(jsonable(row), sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


class CartesianWaypointPlan(NamedTuple):
    """Frozen planar Cartesian waypoint contract for one branch."""

    start_pose_wxyz: np.ndarray
    requested_delta_xy_m: np.ndarray
    waypoints_pose_wxyz: np.ndarray
    maximum_xy_step_m: float


class V21TemporalContract(NamedTuple):
    """Branch-independent fixed clock from t_pg through t_e."""

    future_physics_steps: int
    movement_physics_steps: int
    terminal_hold_physics_steps: int
    movement_start_local_frame: int
    movement_complete_local_frame: int
    terminal_hold_start_local_frame: int
    terminal_local_frame: int


def v21_temporal_contract() -> V21TemporalContract:
    """Return and internally verify the immutable v2.1 temporal allocation."""

    future_steps = physics_step_for_frame(TE_LOCAL) - physics_step_for_frame(TPG_LOCAL)
    movement_steps = future_steps - V21_TERMINAL_HOLD_PHYSICS_STEPS
    completion_step = (
        physics_step_for_frame(V21_MOVEMENT_COMPLETE_LOCAL_FRAME)
        - physics_step_for_frame(TPG_LOCAL)
    )
    if future_steps != 1100:
        raise AssertionError("v21_future_physics_budget_changed")
    if movement_steps != 850 or completion_step != movement_steps:
        raise AssertionError("v21_movement_clock_changed")
    if (
        physics_step_for_frame(TE_LOCAL)
        - physics_step_for_frame(V21_MOVEMENT_COMPLETE_LOCAL_FRAME)
        != V21_TERMINAL_HOLD_PHYSICS_STEPS
    ):
        raise AssertionError("v21_terminal_hold_clock_changed")
    return V21TemporalContract(
        future_physics_steps=future_steps,
        movement_physics_steps=movement_steps,
        terminal_hold_physics_steps=V21_TERMINAL_HOLD_PHYSICS_STEPS,
        movement_start_local_frame=V21_MOVEMENT_START_LOCAL_FRAME,
        movement_complete_local_frame=V21_MOVEMENT_COMPLETE_LOCAL_FRAME,
        terminal_hold_start_local_frame=V21_TERMINAL_HOLD_START_LOCAL_FRAME,
        terminal_local_frame=TE_LOCAL,
    )


def minimum_jerk_progress(value: np.ndarray | float) -> np.ndarray:
    """Fixed 10u^3-15u^4+6u^5 time law on [0, 1]."""

    u = np.asarray(value, dtype=np.float64)
    if not np.isfinite(u).all() or np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("v21_minimum_jerk_domain")
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def build_v21_cartesian_target_schedule(
    plan: CartesianWaypointPlan,
) -> tuple[np.ndarray, Mapping[str, Any]]:
    """Build every fixed-time Cartesian drive target before execution.

    The schedule has exactly 850 physics-step targets.  The endpoint is reached
    at local frame 110, after which the runner holds it for one real second.
    The old <=5 mm waypoints remain audit landmarks; they are not independently
    accelerated/decelerated motion segments.
    """

    waypoint_gate = validate_cartesian_waypoint_plan(plan)
    temporal = v21_temporal_contract()
    step_index = np.arange(1, temporal.movement_physics_steps + 1, dtype=np.float64)
    progress = minimum_jerk_progress(step_index / temporal.movement_physics_steps)
    targets = np.repeat(
        np.asarray(plan.start_pose_wxyz, dtype=np.float64)[None, :],
        temporal.movement_physics_steps,
        axis=0,
    )
    targets[:, :2] += progress[:, None] * np.asarray(
        plan.requested_delta_xy_m, dtype=np.float64
    )[None, :]
    targets[-1] = np.asarray(plan.waypoints_pose_wxyz[-1], dtype=np.float64)
    landmark_rows = []
    for index, waypoint in enumerate(plan.waypoints_pose_wxyz, start=1):
        fraction = index / len(plan.waypoints_pose_wxyz)
        nearest = int(np.argmin(np.abs(progress - fraction)))
        error = float(np.linalg.norm(targets[nearest, :2] - waypoint[:2]))
        landmark_rows.append(
            {
                "waypoint_index": index,
                "planar_fraction": fraction,
                "movement_physics_step": nearest + 1,
                "position_error_to_frozen_waypoint_m": error,
            }
        )
    gate = validate_v21_cartesian_target_schedule(
        plan, targets, landmark_rows=landmark_rows
    )
    gate.update(
        waypoint_contract=waypoint_gate,
        temporal_contract=temporal._asdict(),
        scalar_time_law="10u^3-15u^4+6u^5",
        landmark_rows=landmark_rows,
    )
    return targets, gate


def validate_v21_cartesian_target_schedule(
    plan: CartesianWaypointPlan,
    targets_pose_wxyz: np.ndarray,
    *,
    landmark_rows: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    """Reject any v2.1 target schedule that changes the frozen path or clock."""

    targets = np.asarray(targets_pose_wxyz, dtype=np.float64)
    temporal = v21_temporal_contract()
    start = np.asarray(plan.start_pose_wxyz, dtype=np.float64)
    endpoint = np.asarray(plan.waypoints_pose_wxyz[-1], dtype=np.float64)
    reasons: list[str] = []
    if targets.shape != (temporal.movement_physics_steps, 7):
        reasons.append("shape")
    if not np.isfinite(targets).all():
        reasons.append("nonfinite")
    if reasons:
        raise ValueError("v21_cartesian_target_schedule_invalid:" + ",".join(reasons))
    if not np.array_equal(targets[:, 2], np.repeat(start[2], len(targets))):
        reasons.append("world_z_changed")
    if not np.array_equal(
        targets[:, 3:], np.repeat(start[None, 3:], len(targets), axis=0)
    ):
        reasons.append("orientation_changed")
    if not np.array_equal(targets[-1], endpoint):
        reasons.append("endpoint_changed")
    delta = np.asarray(plan.requested_delta_xy_m, dtype=np.float64)
    if float(np.linalg.norm(delta)) > 0.0:
        direction = delta / np.linalg.norm(delta)
        displacement = targets[:, :2] - start[None, :2]
        along = displacement @ direction
        off_axis = displacement - along[:, None] * direction[None, :]
        if float(np.linalg.norm(off_axis, axis=1).max()) > 1e-12:
            reasons.append("unregistered_xy_component")
        if np.any(np.diff(along) < -1e-12):
            reasons.append("nonmonotonic_planar_progress")
    maximum_landmark_error = max(
        float(item["position_error_to_frozen_waypoint_m"])
        for item in landmark_rows
    )
    if maximum_landmark_error > POSITION_RESTORE_TOLERANCE_M:
        reasons.append("frozen_waypoint_not_reached_within_position_comparator")
    if reasons:
        raise ValueError("v21_cartesian_target_schedule_invalid:" + ",".join(reasons))
    return {
        "passed": True,
        "physics_step_count": int(len(targets)),
        "endpoint_pose_wxyz": endpoint.tolist(),
        "constant_world_z": True,
        "constant_orientation_wxyz": True,
        "maximum_frozen_waypoint_error_m": maximum_landmark_error,
        "frozen_waypoint_position_tolerance_m": POSITION_RESTORE_TOLERANCE_M,
    }


def retime_joint_path_v21(
    native_position: np.ndarray,
) -> Mapping[str, np.ndarray | int | float]:
    """Retain one planner path geometry but execute it on the fixed 850-step clock."""

    position = np.asarray(native_position, dtype=np.float64)
    temporal = v21_temporal_contract()
    if position.ndim != 2 or position.shape[0] < 2 or position.shape[1] < 1:
        raise ValueError("v21_native_joint_path_shape")
    if not np.isfinite(position).all():
        raise ValueError("v21_native_joint_path_nonfinite")
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(position, axis=0), axis=1))]
    )
    keep = np.concatenate([[True], np.diff(arc) > 0.0])
    source_arc = arc[keep]
    source_position = position[keep]
    if len(source_arc) < 2 or float(source_arc[-1]) <= 0.0:
        raise ValueError("v21_native_joint_path_zero_length")
    step_index = np.arange(1, temporal.movement_physics_steps + 1, dtype=np.float64)
    progress = minimum_jerk_progress(step_index / temporal.movement_physics_steps)
    sample_arc = progress * source_arc[-1]
    retimed = np.column_stack(
        [
            np.interp(sample_arc, source_arc, source_position[:, joint])
            for joint in range(source_position.shape[1])
        ]
    )
    retimed[-1] = source_position[-1]
    velocity = np.gradient(retimed, 1.0 / PHYSICS_HZ, axis=0)
    velocity[0] = 0.0
    velocity[-1] = 0.0
    if not np.isfinite(retimed).all() or not np.isfinite(velocity).all():
        raise ValueError("v21_retimed_joint_path_nonfinite")
    return {
        "position": retimed,
        "velocity": velocity,
        "native_physics_steps": int(len(position)),
        "retimed_physics_steps": int(len(retimed)),
        "native_joint_arc_length": float(source_arc[-1]),
    }


def validate_v21_planned_fk_path(
    fk_pose_wxyz: np.ndarray,
    *,
    requested_distance_m: float,
) -> Mapping[str, Any]:
    """Use the frozen EEF comparator on the entire pre-execution FK path."""

    poses = np.asarray(fk_pose_wxyz, dtype=np.float64)
    temporal = v21_temporal_contract()
    if poses.shape != (temporal.movement_physics_steps + 1, 7):
        raise ValueError("v21_fk_path_shape")
    if not np.isfinite(poses).all():
        raise ValueError("v21_fk_path_nonfinite")
    if np.any(np.linalg.norm(poses[:, 3:], axis=1) <= 0.0):
        raise ValueError("v21_fk_path_invalid_quaternion")
    progress = np.concatenate(
        [
            [0.0],
            minimum_jerk_progress(
                np.arange(1, temporal.movement_physics_steps + 1, dtype=np.float64)
                / temporal.movement_physics_steps
            ),
        ]
    )
    start = poses[0, :3]
    endpoint_delta = poses[-1, :3] - start
    endpoint_distance = float(np.linalg.norm(endpoint_delta))
    expected_line = start[None, :] + progress[:, None] * endpoint_delta[None, :]
    line_error = np.linalg.norm(poses[:, :3] - expected_line, axis=1)
    z_peak = float(np.abs(poses[:, 2] - poses[0, 2]).max())
    rotation_peak = float(
        quat_geodesic(
            poses[:, 3:], np.repeat(poses[0:1, 3:], len(poses), axis=0)
        ).max()
    )
    endpoint_error = abs(endpoint_distance - float(requested_distance_m))
    reasons: list[str] = []
    if endpoint_error > POSITION_RESTORE_TOLERANCE_M:
        reasons.append("endpoint_distance")
    if float(line_error.max()) > POSITION_RESTORE_TOLERANCE_M:
        reasons.append("cartesian_line_tracking")
    if z_peak > POSITION_RESTORE_TOLERANCE_M:
        reasons.append("world_z")
    if rotation_peak > ROTATION_RESTORE_TOLERANCE_RAD:
        reasons.append("orientation")
    workspace_bounds = ((-0.60, 0.60), (-0.40, 0.40), (0.70, 1.50))
    workspace_violations = []
    for axis, (low, high) in enumerate(workspace_bounds):
        if np.any(poses[:, axis] < low) or np.any(poses[:, axis] > high):
            workspace_violations.append(axis)
            reasons.append(f"workspace_axis_{axis}")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "position_tolerance_m": POSITION_RESTORE_TOLERANCE_M,
        "rotation_tolerance_rad": ROTATION_RESTORE_TOLERANCE_RAD,
        "endpoint_distance_m": endpoint_distance,
        "requested_distance_m": float(requested_distance_m),
        "endpoint_distance_error_m": endpoint_error,
        "maximum_cartesian_line_error_m": float(line_error.max()),
        "maximum_z_drift_m": z_peak,
        "maximum_rotation_drift_rad": rotation_peak,
        "workspace_bounds_m": [list(item) for item in workspace_bounds],
        "workspace_violation_axes": workspace_violations,
        "workspace_passed": not workspace_violations,
    }


def validate_v21_joint_dynamics(
    joint_position: np.ndarray,
    joint_velocity: np.ndarray,
    *,
    position_limits: np.ndarray,
    velocity_limits: np.ndarray,
    acceleration_limits: np.ndarray,
    jerk_limits: np.ndarray,
) -> Mapping[str, Any]:
    """Reject fixed-time retiming that exceeds the frozen robot limits."""

    position = np.asarray(joint_position, dtype=np.float64)
    velocity = np.asarray(joint_velocity, dtype=np.float64)
    limits = [
        np.asarray(value, dtype=np.float64)
        for value in (
            position_limits,
            velocity_limits,
            acceleration_limits,
            jerk_limits,
        )
    ]
    if position.ndim != 2 or velocity.shape != position.shape:
        raise ValueError("v21_joint_dynamics_shape")
    if not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError("v21_joint_dynamics_nonfinite")
    if any(value.shape != (position.shape[1], 2) for value in limits):
        raise ValueError("v21_joint_limit_shape")
    if not all(np.isfinite(value).all() for value in limits):
        raise ValueError("v21_joint_limit_nonfinite")
    acceleration = np.gradient(velocity, 1.0 / PHYSICS_HZ, axis=0)
    jerk = np.gradient(acceleration, 1.0 / PHYSICS_HZ, axis=0)
    observed = (position, velocity, acceleration, jerk)
    labels = ("position", "velocity", "acceleration", "jerk")
    reasons: list[str] = []
    per_quantity = {}
    for label, values, bound in zip(labels, observed, limits):
        lower_violation = np.maximum(bound[:, 0][None, :] - values, 0.0)
        upper_violation = np.maximum(values - bound[:, 1][None, :], 0.0)
        maximum_violation = float(max(lower_violation.max(), upper_violation.max()))
        if maximum_violation > 0.0:
            reasons.append(label)
        per_quantity[label] = {
            "observed_min_per_joint": values.min(axis=0).tolist(),
            "observed_max_per_joint": values.max(axis=0).tolist(),
            "limit_lower_per_joint": bound[:, 0].tolist(),
            "limit_upper_per_joint": bound[:, 1].tolist(),
            "maximum_violation": maximum_violation,
        }
    return {"passed": not reasons, "reasons": reasons, **per_quantity}


def _curobo_active_joint_limits(task_obj: Any, active_arm: str) -> Mapping[str, np.ndarray]:
    """Read, without changing them, the frozen cuRobo active-joint limits."""

    planner = getattr(task_obj.robot, f"{active_arm}_planner")
    limits = planner.motion_gen.kinematics.get_joint_limits()
    indices = [limits.joint_names.index(name) for name in planner.active_joints_name]

    def selected(value: Any) -> np.ndarray:
        raw = np.asarray(value.detach().cpu(), dtype=np.float64)
        if raw.shape == (2, len(limits.joint_names)):
            raw = raw.T
        if raw.shape != (len(limits.joint_names), 2):
            raise ValueError("v21_curobo_joint_limit_shape")
        return raw[indices]

    return {
        "position_limits": selected(limits.position),
        "velocity_limits": selected(limits.velocity),
        "acceleration_limits": selected(limits.acceleration),
        "jerk_limits": selected(limits.jerk),
    }


def _curobo_fk_pose_sequence(
    task_obj: Any, active_arm: str, joint_position: np.ndarray
) -> np.ndarray:
    """Evaluate a candidate plan without applying a simulator command."""

    from curobo.types.robot import JointState

    planner = getattr(task_obj.robot, f"{active_arm}_planner")
    tensor = planner.motion_gen.tensor_args.to_device(
        np.asarray(joint_position, dtype=np.float32)
    )
    state = planner.motion_gen.compute_kinematics(
        JointState.from_position(tensor, joint_names=planner.active_joints_name)
    )
    position = np.asarray(state.ee_pose.position.detach().cpu(), dtype=np.float64)
    quaternion = np.asarray(state.ee_pose.quaternion.detach().cpu(), dtype=np.float64)
    return np.concatenate([position, quaternion], axis=1)


def assert_v2_output_root(path: Path) -> None:
    """Prevent v2 from writing into, below, or over the immutable v1 root."""

    candidate = Path(path).resolve()
    for v1_path in (V1_ADJUST_A_ARTIFACT_ROOT, V1_ADJUST_A_RAW_ARTIFACT_ROOT):
        v1 = v1_path.resolve()
        if candidate == v1 or v1 in candidate.parents:
            raise ValueError("v2_output_must_not_overlap_immutable_v1_artifact")
    if candidate.exists():
        raise ValueError("v2_output_root_must_not_exist")


def build_cartesian_waypoint_plan(
    start_pose_wxyz: np.ndarray,
    requested_delta_xy_m: np.ndarray,
    *,
    maximum_xy_step_m: float = CARTESIAN_WAYPOINT_MAX_XY_STEP_M,
) -> CartesianWaypointPlan:
    """Build the complete fixed-z/fixed-quaternion planar waypoint path."""

    start = np.asarray(start_pose_wxyz, dtype=np.float64)
    delta = np.asarray(requested_delta_xy_m, dtype=np.float64)
    if start.shape != (7,) or delta.shape != (2,):
        raise ValueError("cartesian_waypoint_shape_mismatch")
    if not np.isfinite(start).all() or not np.isfinite(delta).all():
        raise ValueError("cartesian_waypoint_nonfinite")
    if not np.isfinite(maximum_xy_step_m) or maximum_xy_step_m <= 0.0:
        raise ValueError("cartesian_waypoint_invalid_maximum_step")
    quaternion_norm = float(np.linalg.norm(start[3:]))
    if abs(quaternion_norm - 1.0) > 1e-6:
        raise ValueError("cartesian_waypoint_start_quaternion_not_unit")
    distance = float(np.linalg.norm(delta))
    segments = max(1, int(np.ceil(distance / float(maximum_xy_step_m))))
    alpha = np.arange(1, segments + 1, dtype=np.float64) / float(segments)
    waypoints = np.repeat(start[None, :], segments, axis=0)
    waypoints[:, :2] = start[None, :2] + alpha[:, None] * delta[None, :]
    plan = CartesianWaypointPlan(
        start_pose_wxyz=start,
        requested_delta_xy_m=delta,
        waypoints_pose_wxyz=waypoints,
        maximum_xy_step_m=float(maximum_xy_step_m),
    )
    validate_cartesian_waypoint_plan(plan)
    return plan


def validate_cartesian_waypoint_plan(plan: CartesianWaypointPlan) -> Mapping[str, Any]:
    """Reject any planned z/orientation/off-axis or sampling-contract change."""

    start = np.asarray(plan.start_pose_wxyz, dtype=np.float64)
    delta = np.asarray(plan.requested_delta_xy_m, dtype=np.float64)
    waypoints = np.asarray(plan.waypoints_pose_wxyz, dtype=np.float64)
    reasons: list[str] = []
    if (
        start.shape != (7,)
        or delta.shape != (2,)
        or waypoints.ndim != 2
        or waypoints.shape[1:] != (7,)
        or len(waypoints) < 1
    ):
        reasons.append("shape")
    if not (
        np.isfinite(start).all()
        and np.isfinite(delta).all()
        and np.isfinite(waypoints).all()
        and np.isfinite(plan.maximum_xy_step_m)
    ):
        reasons.append("nonfinite")
    if reasons:
        raise ValueError("cartesian_waypoint_plan_invalid:" + ",".join(reasons))
    expected_segments = max(
        1,
        int(
            np.ceil(
                float(np.linalg.norm(delta)) / float(plan.maximum_xy_step_m)
            )
        ),
    )
    if len(waypoints) != expected_segments:
        reasons.append("waypoint_density_changed")
    alpha = np.arange(1, len(waypoints) + 1, dtype=np.float64) / float(
        len(waypoints)
    )
    expected_xy = start[None, :2] + alpha[:, None] * delta[None, :]
    if not np.array_equal(waypoints[:, 2], np.repeat(start[2], len(waypoints))):
        reasons.append("world_z_changed")
    if not np.array_equal(
        waypoints[:, 3:], np.repeat(start[None, 3:], len(waypoints), axis=0)
    ):
        reasons.append("orientation_changed")
    if not np.allclose(waypoints[:, :2], expected_xy, rtol=0.0, atol=1e-12):
        reasons.append("unregistered_xy_component")
    points = np.vstack([start[None, :2], waypoints[:, :2]])
    maximum_segment = float(np.linalg.norm(np.diff(points, axis=0), axis=1).max())
    if maximum_segment > float(plan.maximum_xy_step_m) + 1e-12:
        reasons.append("maximum_xy_step_exceeded")
    if reasons:
        raise ValueError("cartesian_waypoint_plan_invalid:" + ",".join(reasons))
    return {
        "passed": True,
        "waypoint_count": int(len(waypoints)),
        "maximum_xy_step_m": float(plan.maximum_xy_step_m),
        "actual_maximum_xy_step_m": maximum_segment,
        "constant_world_z": True,
        "constant_orientation_wxyz": True,
        "start_pose_wxyz": start.tolist(),
        "endpoint_pose_wxyz": waypoints[-1].tolist(),
        "requested_delta_xy_m": delta.tolist(),
        "waypoints_pose_wxyz": waypoints.tolist(),
    }


def terminal_hold_command_from_last_applied(
    last_command: Mapping[str, Any], *, active_arm: str | None
) -> Mapping[str, Any]:
    """Continue the final drive target without freezing a new realised q vector."""

    if active_arm not in (None, "left", "right"):
        raise ValueError("terminal_hold_unknown_active_arm")
    result: dict[str, Any] = {
        "control_sequence_index": 0,
        "mode": "terminal_hold_continue_last_drive_target_v2",
        "phase": "terminal_hold",
        "source_physics_step": int(last_command["physics_step"]),
        "no_realised_joint_refreeze": True,
        "no_position_reanchor": True,
    }
    arms = ("left", "right") if active_arm is None else (active_arm,)
    for arm in ("left", "right"):
        position = last_command.get(f"{arm}_arm_position")
        if arm in arms:
            if position is None:
                raise ValueError(f"terminal_hold_missing_last_{arm}_arm_target")
            array = np.asarray(position, dtype=np.float64)
            if array.ndim != 1 or not np.isfinite(array).all():
                raise ValueError(f"terminal_hold_invalid_last_{arm}_arm_target")
            result[f"{arm}_arm_position"] = array
            result[f"{arm}_arm_velocity"] = np.zeros_like(array)
        else:
            result[f"{arm}_arm_position"] = None
            result[f"{arm}_arm_velocity"] = None
        # Existing drive targets remain active.  Reissuing a gripper command
        # would create another branch-specific anchor, so v2 records None.
        result[f"{arm}_gripper_normalized"] = None
        result[f"{arm}_gripper_step_limit"] = None
    return result


def continue_terminal_hold_without_reanchor(
    adapter: Any,
    last_command: Mapping[str, Any],
    *,
    active_arm: str | None,
    target_frame_index: int,
) -> Mapping[str, Any]:
    """Apply a zero-velocity hold at the last command target to the horizon."""

    command = terminal_hold_command_from_last_applied(
        last_command, active_arm=active_arm
    )
    first_step = int(adapter.physics_step) + 1
    target_step = adapter.clock.physics_step_for_frame(int(target_frame_index))
    if target_step < int(adapter.physics_step):
        raise ValueError("terminal_hold_target_frame_in_past")
    while int(adapter.physics_step) < target_step:
        for arm in ("left", "right"):
            position = command[f"{arm}_arm_position"]
            if position is not None:
                adapter.task.robot.set_arm_joints(
                    position, command[f"{arm}_arm_velocity"], arm
                )
        adapter._step_after_applied_command(command)
    if int(adapter.latest_frame_index) != int(target_frame_index):
        raise RuntimeError("terminal_hold_did_not_capture_target_frame")
    return {
        "phase": "terminal_hold",
        "mode": command["mode"],
        "source_command_physics_step": int(last_command["physics_step"]),
        "first_physics_step": first_step,
        "last_physics_step": target_step,
        "active_arm_only": active_arm,
        "inactive_arm_commanded": False if active_arm is not None else True,
        "position_target_byte_equal_to_last_applied": True,
        "velocity_zeroed": True,
        "no_realised_joint_refreeze": True,
        "no_position_reanchor": True,
    }


def input_paths(project_root: Path, task: str) -> Mapping[str, Path]:
    accepted = read_json(ATTEMPT09 / "accepted_states.json")["accepted"][task]
    state_id = TASK_INPUTS[task]["state_id"]
    canonical = ATTEMPT09 / accepted["canonical_common_prefix"]
    source_a = ATTEMPT09 / "references" / state_id / "A"
    return {
        "config": project_root / "configs" / "stage3_simulator.yaml",
        "canonical": canonical,
        "canonical_commands": canonical / "commands.jsonl",
        "canonical_metadata": canonical / "metadata.json",
        "continuation": canonical / "post_tb_shared_approach_continuation.jsonl",
        "source_a": source_a,
        "source_a_commands": source_a / "commands.jsonl",
        "source_a_metadata": source_a / "metadata.json",
    }


def verify_inputs(project_root: Path) -> Mapping[str, Any]:
    from bwm_smoke.stage3_execution import project_source_hashes

    checks: dict[str, Any] = {
        "project_head": subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "expected_project_head": "82b3c33a61ca77ec3fc29aed35902305e90ff913",
        "hashes": {},
        "task_inputs": {},
        "normalisation_guard_audit": {},
    }
    fixed = {
        "config": project_root / "configs" / "stage3_simulator.yaml",
        "attempt09_manifest": ATTEMPT09 / "stage3_manifest.json",
        "accepted_states": ATTEMPT09 / "accepted_states.json",
        "stat_json": STAT_JSON,
    }
    for name, path in fixed.items():
        actual = sha256_file(path)
        checks["hashes"][name] = {
            "path": str(path),
            "actual": actual,
            "expected": EXPECTED_HASHES[name],
            "passed": actual == EXPECTED_HASHES[name],
        }
    for relative, expected in NORMALISATION_GUARD_AUDIT_HASHES.items():
        path = project_root / relative
        actual = sha256_file(path) if path.is_file() else None
        checks["normalisation_guard_audit"][relative] = {
            "path": str(path),
            "actual": actual,
            "expected": expected,
            "passed": actual == expected,
        }
    frozen_hash_path = ATTEMPT09 / "_orchestration" / "frozen_source_hashes.json"
    frozen = read_json(frozen_hash_path)
    current = project_source_hashes(project_root)
    expected_sources = frozen.get("project_source_sha256", frozen)
    source_mismatches = {
        key: {"expected": value, "actual": current.get(key)}
        for key, value in expected_sources.items()
        if current.get(key) != value
    }
    checks["source_hash_manifest"] = str(frozen_hash_path)
    checks["source_hash_manifest_sha256"] = sha256_file(frozen_hash_path)
    checks["source_hash_count"] = len(expected_sources)
    checks["source_hash_mismatches"] = source_mismatches
    accepted = read_json(ATTEMPT09 / "accepted_states.json")["accepted"]
    for task in TASKS:
        paths = input_paths(project_root, task)
        state = accepted[task]
        source_meta = read_json(paths["source_a_metadata"])
        interval = source_meta["post_tb_shared_grasp_and_lift"]
        item = {
            "canonical_commands_sha256": sha256_file(paths["canonical_commands"]),
            "canonical_commands_expected": state["canonical_commands_sha256"],
            "canonical_metadata_sha256": sha256_file(paths["canonical_metadata"]),
            "canonical_metadata_expected": state["canonical_metadata_sha256"],
            "continuation_sha256": sha256_file(paths["continuation"]),
            "continuation_expected": read_json(paths["canonical_metadata"])[
                "post_tb_shared_approach_continuation"
            ]["sha256"],
            "source_a_commands_sha256": sha256_file(paths["source_a_commands"]),
            "source_a_commands_expected": source_meta["file_sha256"]["commands.jsonl"],
            "shared_interval": interval,
        }
        item["passed"] = (
            item["canonical_commands_sha256"] == item["canonical_commands_expected"]
            and item["canonical_metadata_sha256"] == item["canonical_metadata_expected"]
            and item["continuation_sha256"] == item["continuation_expected"]
            and item["source_a_commands_sha256"] == item["source_a_commands_expected"]
            and interval["mode"] == "planned_nominal_A_source"
        )
        checks["task_inputs"][task] = item
    checks["passed"] = (
        checks["project_head"] == checks["expected_project_head"]
        and not source_mismatches
        and all(item["passed"] for item in checks["hashes"].values())
        and all(
            item["passed"]
            for item in checks["normalisation_guard_audit"].values()
        )
        and all(item["passed"] for item in checks["task_inputs"].values())
    )
    return checks


def active_gripper_names(task: Any, active_arm: str) -> list[str]:
    all_names = set(str(name) for name in task.robot.gripper_name)
    names = []
    for link in getattr(task.robot, f"{active_arm}_entity").get_links():
        name = str(link.get_name())
        if name in all_names:
            names.append(name)
    if not names:
        raise RuntimeError("active_gripper_body_names_unresolved")
    return sorted(names)


def held_to_json(held: Any) -> Mapping[str, Any]:
    return {
        "left_arm_position": held.left_arm_position,
        "right_arm_position": held.right_arm_position,
        "left_gripper": held.left_gripper,
        "right_gripper": held.right_gripper,
        "left_gripper_drive_target": held.left_gripper_drive_target,
        "right_gripper_drive_target": held.right_gripper_drive_target,
    }


def held_from_json(value: Mapping[str, Any]) -> Any:
    from bwm_smoke.robotwin_sidecar_adapter import HeldLowLevelState

    return HeldLowLevelState(
        left_arm_position=np.asarray(value["left_arm_position"], dtype=np.float64),
        right_arm_position=np.asarray(value["right_arm_position"], dtype=np.float64),
        left_gripper=float(value["left_gripper"]),
        right_gripper=float(value["right_gripper"]),
        left_gripper_drive_target=float(value["left_gripper_drive_target"]),
        right_gripper_drive_target=float(value["right_gripper_drive_target"]),
    )


def reconstruct_recovered_boundary(source_task_root: Path) -> Mapping[str, Any]:
    """Rebuild only the JSON wrapper around an already saved physics checkpoint."""
    from bwm_smoke.robotwin_sidecar_adapter import HeldLowLevelState

    raw = source_task_root / "raw" / "A"
    checkpoint = source_task_root / "checkpoint" / "physx_boundary.pack"
    failure = read_json(raw / "failure.json")
    stored_gate = failure.get("boundary_gate")
    if not isinstance(stored_gate, Mapping) or not stored_gate.get("passed"):
        raise RuntimeError("recovered_source_lacks_passed_boundary_gate")
    with h5py.File(raw / "sidecar.hdf5", "r") as h5:
        tpg = len(h5["frames/frame_index"]) - 1
        history_start = tpg - HISTORY_FRAMES + 1
        left_gripper = float(h5["frames/eef/left_gripper"][tpg])
        right_gripper = float(h5["frames/eef/right_gripper"][tpg])
    if tpg != int(stored_gate["t_pg_global"]) or history_start != int(
        stored_gate["history_start_global"]
    ):
        raise RuntimeError("recovered_boundary_frame_indices_mismatch")
    commands = load_lines(raw / "commands.jsonl")
    if not commands:
        raise RuntimeError("recovered_boundary_command_log_empty")
    last = commands[-1]
    held = HeldLowLevelState(
        left_arm_position=np.asarray(last["left_arm_position"], dtype=np.float64),
        right_arm_position=np.asarray(last["right_arm_position"], dtype=np.float64),
        left_gripper=left_gripper,
        right_gripper=right_gripper,
        left_gripper_drive_target=float(last["left_gripper_normalized"]),
        right_gripper_drive_target=float(last["right_gripper_normalized"]),
    )
    metadata = read_json(raw / "metadata.json")
    recomputed = history_boundary_gate(
        raw, metadata, "bottle", history_start, tpg, held
    )
    if not recomputed["passed"]:
        raise RuntimeError(f"recovered_boundary_readback_failed:{recomputed['reasons']}")
    if recomputed["history_rgb_sha256"] != stored_gate["history_rgb_sha256"]:
        raise RuntimeError("recovered_boundary_history_hash_mismatch")
    if not checkpoint.is_file():
        raise RuntimeError("recovered_physx_checkpoint_missing")
    return {
        **recomputed,
        "task": "adjust_bottle",
        "seed": SEED,
        "active_arm": metadata["active_arm"],
        "active_gripper_body_names": metadata["active_gripper_body_names"],
        "held_low_level_state": held_to_json(held),
        "physx_checkpoint_sha256": sha256_file(checkpoint),
        "physx_checkpoint_size_bytes": checkpoint.stat().st_size,
        "actor_id_map_sha256": sha256_file(raw / "actor_id_map.json"),
        "recovered_from_engineering_failure": True,
        "recovered_source_task_root": str(source_task_root),
        "recovered_failure_sha256": sha256_file(raw / "failure.json"),
        "recovered_raw_sidecar_sha256": sha256_file(raw / "sidecar.hdf5"),
        "recovered_raw_commands_sha256": sha256_file(raw / "commands.jsonl"),
        "recovered_raw_contacts_sha256": sha256_file(raw / "contacts.jsonl"),
    }


def prepare_recovered_adjust(
    artifact_root: Path,
    source_task_root: Path,
    runner_path: Path,
    checkpoint_restore_failure: Path | None = None,
    completed_adjust_a_task_source: Path | None = None,
) -> Mapping[str, Any]:
    """Copy immutable pre-intervention evidence into a new recovery artifact."""
    source_task_root = source_task_root.resolve()
    task_root = artifact_root / "tasks" / "adjust_bottle"
    canonical_destination = task_root / "canonical_raw"
    checkpoint_destination = task_root / "checkpoint"
    if task_root.exists():
        raise RuntimeError("recovered_adjust_destination_already_exists")
    boundary = reconstruct_recovered_boundary(source_task_root)
    canonical_destination.parent.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source_task_root / "raw" / "A", canonical_destination)
    checkpoint_destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(
        source_task_root / "checkpoint" / "physx_boundary.pack",
        checkpoint_destination / "physx_boundary.pack",
    )
    write_json(checkpoint_destination / "boundary.json", boundary)
    if sha256_file(checkpoint_destination / "physx_boundary.pack") != boundary[
        "physx_checkpoint_sha256"
    ]:
        raise RuntimeError("copied_recovered_checkpoint_hash_mismatch")
    if sha256_file(canonical_destination / "sidecar.hdf5") != boundary[
        "recovered_raw_sidecar_sha256"
    ]:
        raise RuntimeError("copied_recovered_sidecar_hash_mismatch")

    repairs_root = artifact_root / "engineering_repairs"
    repairs_root.mkdir(parents=True, exist_ok=False)
    attempt02_runner = (
        source_task_root.parent.parent.parent
        / "stage3_postgrasp_three_task_seed000_pilot_20260825_02"
        / "run_stage3_postgrasp_pilot.py"
    )
    attempt03_runner = source_task_root.parents[1] / "run_stage3_postgrasp_pilot.py"
    sources = [
        ("01_target_actor_index", attempt02_runner, attempt03_runner),
        (
            "02_json_serialisation_and_checkpoint_recovery",
            attempt03_runner,
            (
                checkpoint_restore_failure.resolve().parents[4]
                / "run_stage3_postgrasp_pilot.py"
                if checkpoint_restore_failure is not None
                else runner_path
            ),
        ),
    ]
    if checkpoint_restore_failure is not None:
        checkpoint_restore_failure = checkpoint_restore_failure.resolve()
        attempt04_root = checkpoint_restore_failure.parents[4]
        attempt04_runner = attempt04_root / "run_stage3_postgrasp_pilot.py"
        checkpoint_comparator_fixed_runner = (
            completed_adjust_a_task_source.resolve().parents[1]
            / "run_stage3_postgrasp_pilot.py"
            if completed_adjust_a_task_source is not None
            else runner_path
        )
        sources.append(
            (
                "03_frozen_eef_checkpoint_restore_comparator",
                attempt04_runner,
                checkpoint_comparator_fixed_runner,
            )
        )
    if completed_adjust_a_task_source is not None:
        completed_adjust_a_task_source = completed_adjust_a_task_source.resolve()
        attempt05_root = completed_adjust_a_task_source.parents[1]
        attempt05_runner = attempt05_root / "run_stage3_postgrasp_pilot.py"
        sources.append(
            (
                "04_checkpoint_suffix_reference_assembly",
                attempt05_runner,
                runner_path,
            )
        )
    repair_records = []
    for repair_id, old_runner, fixed_runner in sources:
        if not old_runner.is_file() or not fixed_runner.is_file():
            raise RuntimeError(
                f"engineering_repair_source_missing:{old_runner}:{fixed_runner}"
            )
        old_text = old_runner.read_text(encoding="utf-8").splitlines(keepends=True)
        fixed_text = fixed_runner.read_text(encoding="utf-8").splitlines(keepends=True)
        diff = "".join(
            difflib.unified_diff(
                old_text,
                fixed_text,
                fromfile=str(old_runner),
                tofile=str(fixed_runner),
            )
        )
        (repairs_root / f"{repair_id}.diff").write_text(diff, encoding="utf-8")
        repair_records.append(
            {
                "repair_id": repair_id,
                "old_runner": str(old_runner),
                "old_runner_sha256": sha256_file(old_runner),
                "fixed_runner": str(fixed_runner),
                "fixed_runner_sha256": sha256_file(fixed_runner),
                "diff": str(repairs_root / f"{repair_id}.diff"),
                "diff_sha256": sha256_file(repairs_root / f"{repair_id}.diff"),
            }
        )
    failures = repairs_root / "failure_logs"
    failures.mkdir()
    failure_sources = {
        "execution_01_index_failure.json": source_task_root.parent.parent.parent
        / "stage3_postgrasp_three_task_seed000_pilot_20260825_02"
        / "tasks/adjust_bottle/raw/A/failure.json",
        "execution_02_json_failure.json": source_task_root / "raw/A/failure.json",
    }
    if checkpoint_restore_failure is not None:
        failure_sources["execution_03_original_1e-9_restore_gate.json"] = (
            checkpoint_restore_failure
        )
        failure_sources["execution_03_run_result.json"] = (
            attempt04_root / "tasks/adjust_bottle/raw/A/run_result.json"
        )
        failure_sources["execution_03_marker.json"] = (
            attempt04_root / "executions/03_adjust_bottle_A.json"
        )
        failure_sources["execution_03_process.json"] = (
            attempt04_root / "processes/03_adjust_bottle_A/process.json"
        )
        failure_sources["execution_03_stderr.log"] = (
            attempt04_root / "processes/03_adjust_bottle_A/stderr.log"
        )
    completed_adjust_a_record = None
    if completed_adjust_a_task_source is not None:
        source_raw_a = completed_adjust_a_task_source / "raw/A"
        from bwm_smoke.simulator_sidecar import validate_sidecar

        source_validation = validate_sidecar(source_raw_a)
        if not source_validation.passed or source_validation.frame_count != FUTURE_FRAMES + 1:
            raise RuntimeError(
                f"completed_adjust_a_source_invalid:{source_validation.errors}:"
                f"{source_validation.frame_count}"
            )
        copied_raw_a = task_root / "raw/A"
        copied_raw_a.parent.mkdir(parents=True, exist_ok=False)
        shutil.copytree(source_raw_a, copied_raw_a)
        copied_validation = validate_sidecar(copied_raw_a)
        if copied_validation != source_validation:
            raise RuntimeError("completed_adjust_a_copied_validation_mismatch")
        source_hashes = {
            path.name: sha256_file(path)
            for path in sorted(source_raw_a.iterdir())
            if path.is_file()
        }
        copied_hashes = {
            path.name: sha256_file(path)
            for path in sorted(copied_raw_a.iterdir())
            if path.is_file()
        }
        if copied_hashes != source_hashes:
            raise RuntimeError("completed_adjust_a_copied_hash_mismatch")
        failure_sources["execution_04_reference_assembly_failure.json"] = (
            source_raw_a / "failure.json"
        )
        failure_sources["execution_04_marker.json"] = (
            attempt05_root / "executions/04_adjust_bottle_A.json"
        )
        failure_sources["execution_04_process.json"] = (
            attempt05_root / "processes/04_adjust_bottle_A/process.json"
        )
        failure_sources["execution_04_stderr.log"] = (
            attempt05_root / "processes/04_adjust_bottle_A/stderr.log"
        )
        completed_adjust_a_record = {
            "source_task_root": str(completed_adjust_a_task_source),
            "source_validation": asdict(source_validation),
            "copied_validation": asdict(copied_validation),
            "source_file_sha256": source_hashes,
            "copied_file_sha256": copied_hashes,
            "simulator_execution_index": 4,
            "intervention_reexecuted": False,
        }
    failure_hashes = {}
    for name, source in failure_sources.items():
        shutil.copy2(source, failures / name)
        failure_hashes[name] = sha256_file(failures / name)
    provenance = {
        "status": "recovered_same_verified_pre_intervention_checkpoint",
        "scientific_protocol_changed": False,
        "conditioning_changed": False,
        "trajectory_changed": False,
        "checkpoint_bytes_changed": False,
        "source_task_root": str(source_task_root),
        "source_checkpoint_sha256": boundary["physx_checkpoint_sha256"],
        "copied_checkpoint_sha256": sha256_file(
            checkpoint_destination / "physx_boundary.pack"
        ),
        "boundary": boundary,
        "repairs": repair_records,
        "failure_log_sha256": failure_hashes,
        "completed_adjust_a_raw_recovery": completed_adjust_a_record,
    }
    write_json(repairs_root / "recovery_provenance.json", provenance)
    return provenance


def flush_adapter(adapter: Any) -> None:
    adapter.writer._commands.flush()
    adapter.writer._contacts.flush()
    adapter.writer._h5.flush()


def history_boundary_gate(
    raw_dir: Path,
    metadata: Mapping[str, Any],
    target_name: str,
    history_start: int,
    tpg: int,
    held: Any,
) -> Mapping[str, Any]:
    from bwm_smoke.simulator_sidecar import quaternion_geodesic_rad

    reasons: list[str] = []
    with h5py.File(raw_dir / "sidecar.hdf5", "r") as h5:
        names = tuple(json.loads(h5.attrs["actor_names_json"]))
        target_index = names.index(target_name)
        target = h5["frames/actors/pose_wxyz"][history_start : tpg + 1, target_index]
        active_arm = metadata["active_arm"]
        eef = h5[f"frames/eef/{active_arm}_pose_wxyz"][history_start : tpg + 1]
        gripper = h5[f"frames/eef/{active_arm}_gripper"][history_start : tpg + 1]
        masks = h5["frames/actor_id_mask/head_camera"][history_start : tpg + 1]
        initial_target = h5["frames/actors/pose_wxyz"][0, target_index]
        camera_k = h5["frames/camera/intrinsic_cv"][tpg]
        camera_e = h5["frames/camera/extrinsic_cv"][tpg]
        rgb = h5["frames/rgb/head_camera"][history_start : tpg + 1]
        physics = h5["frames/physics_step"][history_start : tpg + 1]
    translations = []
    rotations = []
    for target_pose, eef_pose in zip(target, eef):
        translation, rotation = relative_pose(target_pose, eef_pose)
        translations.append(translation)
        rotations.append(rotation)
    translations = np.asarray(translations)
    rotations = np.asarray(rotations)
    translation_variation = float(
        np.linalg.norm(translations - translations[0], axis=-1).max()
    )
    rotation_variation = float(
        quaternion_geodesic_rad(rotations, np.repeat(rotations[0:1], len(rotations), axis=0)).max()
    )
    gripper_variation = float(np.ptp(gripper))
    target_ids = set(int(value) for value in metadata["related_actor_ids"][target_name])
    mask_metrics = []
    for frame, mask in enumerate(masks, start=history_start):
        ys, xs = np.where(np.isin(mask, list(target_ids)))
        item = {"frame": frame, "area_px": int(len(xs))}
        if len(xs):
            item.update(
                centroid_xy=[float(xs.mean()), float(ys.mean())],
                bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            )
        else:
            reasons.append(f"history_target_mask_empty_frame_{frame}")
        mask_metrics.append(item)
    contact_rows = load_lines(raw_dir / "contacts.jsonl")
    gripper_names = set(metadata["active_gripper_body_names"])
    max_impulse = 0.0
    history_impulse = 0.0
    for row in contact_rows:
        ids = {int(row["body0_actor_id"]), int(row["body1_actor_id"])}
        names_pair = {str(row["body0"]), str(row["body1"])}
        if ids & target_ids and names_pair & gripper_names:
            impulse = float(np.linalg.norm(np.asarray(row.get("impulse", [0, 0, 0]))))
            if int(row["frame_index"]) <= tpg:
                max_impulse = max(max_impulse, impulse)
            if history_start <= int(row["frame_index"]) <= tpg:
                history_impulse = max(history_impulse, impulse)
    lift = float(target[-1, 2] - initial_target[2])
    if max_impulse <= 0.0:
        reasons.append("no_nonzero_active_gripper_target_impulse_before_boundary")
    if history_impulse <= 0.0:
        reasons.append("no_nonzero_active_gripper_target_impulse_during_history")
    if max(float(held.left_gripper_drive_target), float(held.right_gripper_drive_target)) > 1.0:
        reasons.append("invalid_gripper_drive_target")
    active_drive = (
        held.left_gripper_drive_target
        if metadata["active_arm"] == "left"
        else held.right_gripper_drive_target
    )
    if float(active_drive) > 0.20:
        reasons.append(f"active_gripper_not_closed:{active_drive}")
    if gripper_variation > 0.01:
        reasons.append(f"history_gripper_variation:{gripper_variation}")
    if translation_variation > 0.002:
        reasons.append(f"history_target_eef_translation_variation:{translation_variation}")
    if rotation_variation > 0.017453292519943295:
        reasons.append(f"history_target_eef_rotation_variation:{rotation_variation}")
    if lift < 0.03:
        reasons.append(f"retention_lift_below_existing_gate:{lift}")
    bounds = ((-0.60, 0.60), (-0.40, 0.40), (0.70, 1.50))
    for axis, (low, high) in enumerate(bounds):
        if np.any(target[:, axis] < low) or np.any(target[:, axis] > high):
            reasons.append(f"history_target_workspace_axis_{axis}")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "history_start_global": int(history_start),
        "t_pg_global": int(tpg),
        "physics_steps": physics.tolist(),
        "history_rgb_sha256": [array_sha256(frame) for frame in rgb],
        "target_mask_metrics": mask_metrics,
        "target_eef_relative_translation_variation_m": translation_variation,
        "target_eef_relative_rotation_variation_rad": rotation_variation,
        "active_gripper_realised_variation": gripper_variation,
        "active_gripper_drive_target": float(active_drive),
        "maximum_active_gripper_target_impulse_before_boundary": max_impulse,
        "maximum_active_gripper_target_impulse_during_history": history_impulse,
        "retention_lift_m": lift,
        "camera_intrinsic_cv": camera_k.tolist(),
        "camera_extrinsic_cv": camera_e.tolist(),
    }


def branch_planar_delta(
    task_obj: Any, task_name: str, branch: str
) -> np.ndarray:
    if branch == "A0":
        return np.zeros(2, dtype=np.float64)
    value = TASK_INPUTS[task_name][branch]
    if task_name == "adjust_bottle":
        delta = np.asarray([-float(value), 0.0], dtype=np.float64)
    elif task_name == "stack_blocks_two":
        red = np.asarray(task_obj.block1.get_pose().p, dtype=np.float64)
        green = np.asarray(task_obj.block2.get_pose().p, dtype=np.float64)
        delta = green[:2] + np.asarray([0.0, float(value)]) - red[:2]
    else:
        can = np.asarray(task_obj.can.get_pose().p[:2], dtype=np.float64)
        pot = np.asarray(task_obj.pot.get_pose().p[:2], dtype=np.float64)
        direction = pot - can
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-9:
            raise RuntimeError("can_to_pot_direction_is_degenerate")
        direction /= norm
        angle = np.deg2rad(float(value["angle_degrees"]))
        rotation = np.asarray(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        delta = rotation @ direction * float(value["distance_m"])
    if delta.shape != (2,) or not np.isfinite(delta).all():
        raise RuntimeError("intervention_planar_delta_invalid")
    return delta


def execute_intervention(
    task_obj: Any,
    task_name: str,
    arm: Any,
    branch: str,
    *,
    plan_path: Path,
    requested_delta_xy_m: np.ndarray | None = None,
) -> Mapping[str, Any]:
    """Execute every frozen Cartesian waypoint as an absolute 7-D pose."""

    active_arm = str(arm)
    start_pose = np.asarray(task_obj.get_arm_pose(arm_tag=arm), dtype=np.float64)
    delta = (
        branch_planar_delta(task_obj, task_name, branch)
        if requested_delta_xy_m is None
        else np.asarray(requested_delta_xy_m, dtype=np.float64)
    )
    plan = build_cartesian_waypoint_plan(start_pose, delta)
    gate = dict(validate_cartesian_waypoint_plan(plan))
    gate.update(
        protocol=PROTOCOL_V2,
        task=task_name,
        branch=branch,
        active_arm=active_arm,
        planned_before_first_intervention_command=True,
    )
    write_json(plan_path, gate)
    if branch == "A0":
        return gate
    for waypoint_index, waypoint in enumerate(plan.waypoints_pose_wxyz):
        action = task_obj.move_to_pose(
            arm_tag=arm, target_pose=np.asarray(waypoint, dtype=np.float64)
        )
        if not task_obj.move(action) or not task_obj.plan_success:
            raise RuntimeError(f"intervention_waypoint_planner_failed:{waypoint_index}")
    return gate


def execute_intervention_v21(
    task_obj: Any,
    task_name: str,
    arm: Any,
    branch: str,
    *,
    plan_path: Path,
    requested_delta_xy_m: np.ndarray | None = None,
    fk_pose_provider: Any | None = None,
    joint_limit_provider: Any | None = None,
    emit_intervention_command: bool = True,
    planner_attempt_callback: Any | None = None,
    intervention_command_callback: Any | None = None,
    raise_on_gate_failure: bool = True,
) -> Mapping[str, Any]:
    """Plan once, preflight the whole path, then execute exactly 850 steps.

    The provider injection exists only for CPU tests.  Production uses cuRobo
    FK on the planned joint path before the first simulator command.
    """

    active_arm = str(arm)
    start_pose = np.asarray(task_obj.get_arm_pose(arm_tag=arm), dtype=np.float64)
    delta = (
        branch_planar_delta(task_obj, task_name, branch)
        if requested_delta_xy_m is None
        else np.asarray(requested_delta_xy_m, dtype=np.float64)
    )
    plan = build_cartesian_waypoint_plan(start_pose, delta)
    targets, schedule_gate = build_v21_cartesian_target_schedule(plan)
    gate: dict[str, Any] = {
        **dict(validate_cartesian_waypoint_plan(plan)),
        "protocol": PROTOCOL_V21,
        "task": task_name,
        "branch": branch,
        "active_arm": active_arm,
        "planned_before_first_intervention_command": True,
        "single_planner_call": branch != "A0",
        "planner_call_count": 0 if branch == "A0" else 1,
        "repeated_move_to_pose_execution_count": 0,
        "curobo_hold_vec_weight_angular_xyz_linear_xyz": list(
            V21_CUROBO_HOLD_VEC_WEIGHT
        ),
        "cartesian_target_schedule_gate": schedule_gate,
    }
    write_json(plan_path, gate)
    if branch == "A0":
        gate["movement_execution"] = {
            "mode": "hold_boundary_drive_targets_on_shared_v21_clock",
            "movement_physics_steps": v21_temporal_contract().movement_physics_steps,
        }
        write_json(plan_path, gate)
        return gate

    plan_method = getattr(task_obj, f"{active_arm}_move_to_pose")
    if planner_attempt_callback is not None:
        planner_attempt_callback()
    native = plan_method(
        np.asarray(plan.waypoints_pose_wxyz[-1], dtype=np.float64),
        constraint_pose=list(V21_CUROBO_HOLD_VEC_WEIGHT),
    )
    planner_feasible = not (
        native is None
        or native.get("status") != "Success"
        or not bool(task_obj.plan_success)
    )
    gate["planner_result"] = {
        "attempted": True,
        "feasible": bool(planner_feasible),
        "native_status": None if native is None else native.get("status"),
        "task_plan_success": bool(task_obj.plan_success),
        "intervention_command_emitted": False,
    }
    write_json(plan_path, gate)
    if not planner_feasible:
        gate["passed"] = False
        gate["stop_reason"] = "v21_single_constrained_planner_failed"
        write_json(plan_path, gate)
        if raise_on_gate_failure:
            raise RuntimeError("v21_single_constrained_planner_failed")
        return gate
    retimed = retime_joint_path_v21(np.asarray(native["position"], dtype=np.float64))
    limit_provider = (
        _curobo_active_joint_limits
        if joint_limit_provider is None
        else joint_limit_provider
    )
    dynamic_gate = validate_v21_joint_dynamics(
        np.asarray(retimed["position"], dtype=np.float64),
        np.asarray(retimed["velocity"], dtype=np.float64),
        **limit_provider(task_obj, active_arm),
    )
    # Include the native start state so FK row zero is the boundary comparator.
    fk_joint_position = np.vstack(
        [np.asarray(native["position"], dtype=np.float64)[0], retimed["position"]]
    )
    provider = _curobo_fk_pose_sequence if fk_pose_provider is None else fk_pose_provider
    fk_poses = np.asarray(
        provider(task_obj, active_arm, fk_joint_position), dtype=np.float64
    )
    fk_gate = validate_v21_planned_fk_path(
        fk_poses, requested_distance_m=float(np.linalg.norm(delta))
    )
    gate["planned_fk_gate"] = fk_gate
    gate["joint_dynamics_gate"] = dynamic_gate
    gate["movement_execution"] = {
        "mode": "one_constrained_plan_fixed_time_dense_execution",
        "native_planner_physics_steps": int(retimed["native_physics_steps"]),
        "retimed_physics_steps": int(retimed["retimed_physics_steps"]),
        "native_joint_arc_length": float(retimed["native_joint_arc_length"]),
        "endpoint_reached_at_local_frame": V21_MOVEMENT_COMPLETE_LOCAL_FRAME,
        "terminal_hold_starts_local_frame": V21_TERMINAL_HOLD_START_LOCAL_FRAME,
        "terminal_hold_ends_local_frame": TE_LOCAL,
        "intervention_command_emitted": False,
    }
    gate["passed"] = bool(dynamic_gate["passed"] and fk_gate["passed"])
    write_json(plan_path, gate)
    if not dynamic_gate["passed"]:
        if not raise_on_gate_failure:
            gate["stop_reason"] = "v21_joint_dynamics_gate_failed"
            write_json(plan_path, gate)
            return gate
        raise RuntimeError(
            "v21_joint_dynamics_gate_failed:"
            + ",".join(dynamic_gate["reasons"])
        )
    if not fk_gate["passed"]:
        if not raise_on_gate_failure:
            gate["stop_reason"] = "v21_planned_fk_gate_failed"
            write_json(plan_path, gate)
            return gate
        raise RuntimeError(
            "v21_planned_fk_gate_failed:" + ",".join(fk_gate["reasons"])
        )
    if not emit_intervention_command:
        gate["movement_execution"]["mode"] = "planning_only_no_simulator_command"
        gate["movement_execution"]["intervention_command_emitted"] = False
        write_json(plan_path, gate)
        return gate
    control_seq = {
        "left_arm": None,
        "left_gripper": None,
        "right_arm": None,
        "right_gripper": None,
    }
    control_seq[f"{active_arm}_arm"] = {
        "status": "Success",
        "position": np.asarray(retimed["position"], dtype=np.float64),
        "velocity": np.asarray(retimed["velocity"], dtype=np.float64),
    }
    if intervention_command_callback is not None:
        intervention_command_callback()
    task_obj.take_dense_action(control_seq)
    gate["planner_result"]["intervention_command_emitted"] = True
    gate["movement_execution"]["intervention_command_emitted"] = True
    write_json(plan_path, gate)
    return gate


def copy_reference_h5(
    destination: Path,
    *,
    full_source: Path,
    history_start: int,
    tpg_global: int,
    suffix_source: Path | None,
) -> None:
    with h5py.File(full_source, "r") as full, h5py.File(destination, "w") as out:
        for key, value in full.attrs.items():
            out.attrs[key] = value
        datasets: list[str] = []
        full.visititems(
            lambda name, obj: datasets.append(name) if isinstance(obj, h5py.Dataset) else None
        )
        for name in datasets:
            source = full[name]
            if suffix_source is None:
                data = source[history_start : tpg_global + FUTURE_FRAMES + 1]
            else:
                with h5py.File(suffix_source, "r") as suffix:
                    data = np.concatenate(
                        [source[history_start : tpg_global + 1], suffix[name][1 : FUTURE_FRAMES + 1]],
                        axis=0,
                    )
            if name == "frames/frame_index":
                data = np.arange(REFERENCE_FRAMES, dtype=np.int64)
            elif name == "frames/physics_step":
                data = np.asarray(
                    [physics_step_for_frame(frame) for frame in range(REFERENCE_FRAMES)],
                    dtype=np.int64,
                )
            elif name == "frames/simulator_time_seconds":
                data = np.asarray(
                    [physics_step_for_frame(frame) / PHYSICS_HZ for frame in range(REFERENCE_FRAMES)],
                    dtype=np.float64,
                )
            kwargs: dict[str, Any] = {}
            if source.compression:
                kwargs.update(
                    compression=source.compression,
                    compression_opts=source.compression_opts,
                    shuffle=source.shuffle,
                )
            out.create_dataset(name, data=data, chunks=source.chunks, **kwargs)


def build_reference(
    *,
    final_dir: Path,
    task: str,
    branch: str,
    raw_full_dir: Path,
    raw_branch_dir: Path,
    boundary: Mapping[str, Any],
    checkpoint_path: Path,
) -> Mapping[str, Any]:
    final_dir.mkdir(parents=True, exist_ok=False)
    history_start = int(boundary["history_start_global"])
    tpg_global = int(boundary["t_pg_global"])
    # A is a full execution only when it bootstraps the boundary itself.  A
    # recovered checkpoint A is, like A_prime/A0, a suffix beginning at t_pg.
    suffix = (
        None
        if raw_branch_dir.resolve() == raw_full_dir.resolve()
        else raw_branch_dir / "sidecar.hdf5"
    )
    copy_reference_h5(
        final_dir / "sidecar.hdf5",
        full_source=raw_full_dir / "sidecar.hdf5",
        history_start=history_start,
        tpg_global=tpg_global,
        suffix_source=suffix,
    )
    shutil.copy2(raw_full_dir / "actor_id_map.json", final_dir / "actor_id_map.json")
    suffix_log_dir = raw_branch_dir if suffix is not None else raw_full_dir
    command_rows, command_provenance = splice_reference_log_rows(
        canonical_path=raw_full_dir / "commands.jsonl",
        suffix_path=suffix_log_dir / "commands.jsonl",
        history_start_global=history_start,
        tpg_global=tpg_global,
        is_contact_log=False,
    )
    contact_rows, contact_provenance = splice_reference_log_rows(
        canonical_path=raw_full_dir / "contacts.jsonl",
        suffix_path=suffix_log_dir / "contacts.jsonl",
        history_start_global=history_start,
        tpg_global=tpg_global,
        is_contact_log=True,
    )
    dump_lines(final_dir / "commands.jsonl", command_rows)
    dump_lines(final_dir / "contacts.jsonl", contact_rows)
    h5_provenance = [
        {
            "phase": "shared_history",
            "source_path": str(raw_full_dir / "sidecar.hdf5"),
            "source_sha256": sha256_file(raw_full_dir / "sidecar.hdf5"),
            "source_frame_range_inclusive": [history_start, tpg_global],
            "destination_frame_range_inclusive": [0, TPG_LOCAL],
        },
        {
            "phase": "branch_suffix",
            "source_path": str(
                suffix_log_dir / "sidecar.hdf5"
                if suffix is not None
                else raw_full_dir / "sidecar.hdf5"
            ),
            "source_sha256": sha256_file(
                suffix_log_dir / "sidecar.hdf5"
                if suffix is not None
                else raw_full_dir / "sidecar.hdf5"
            ),
            "source_frame_range_inclusive": (
                [1, FUTURE_FRAMES]
                if suffix is not None
                else [tpg_global + 1, tpg_global + FUTURE_FRAMES]
            ),
            "destination_frame_range_inclusive": [TPG_LOCAL + 1, TE_LOCAL],
        },
    ]
    phase_provenance = {
        "protocol": PROTOCOL_V21,
        "task": task,
        "branch": branch,
        "reference_frame_range_inclusive": [0, TE_LOCAL],
        "history_frame_range_inclusive": [0, TPG_LOCAL],
        "suffix_frame_range_inclusive": [TPG_LOCAL + 1, TE_LOCAL],
        "hdf5": h5_provenance,
        "commands": command_provenance,
        "contacts": contact_provenance,
        "actor_id_map": {
            "source_path": str(raw_full_dir / "actor_id_map.json"),
            "source_sha256": sha256_file(raw_full_dir / "actor_id_map.json"),
            "destination_path": str(final_dir / "actor_id_map.json"),
            "destination_sha256": sha256_file(final_dir / "actor_id_map.json"),
        },
        "canonical_only_reference_logs_forbidden": True,
    }
    write_json(final_dir / "phase_provenance.json", phase_provenance)
    raw_meta = read_json(raw_branch_dir / "metadata.json")
    metadata = {
        **raw_meta,
        "status": "postgrasp_reference_complete_pending_gate",
        "protocol": PROTOCOL_V21,
        "task": task,
        "branch": branch,
        "seed": SEED,
        "intervention": {
            "variable": TASK_INPUTS[task]["intervention"],
            "branch_value": None if branch == "A0" else TASK_INPUTS[task][branch],
        },
        "tb_global": TPG_LOCAL,
        "t_pg_global_in_raw_A": tpg_global,
        "t_pg_local": TPG_LOCAL,
        "te_global": TE_LOCAL,
        "te_local": TE_LOCAL,
        "history_start_local": 0,
        "history_source": str(raw_full_dir),
        "history_rgb_sha256": boundary["history_rgb_sha256"],
        "boundary_checkpoint": str(checkpoint_path),
        "boundary_checkpoint_sha256": sha256_file(checkpoint_path),
        "frame_count": REFERENCE_FRAMES,
        "frame_alignment": {
            "rgb_state_offset": 0,
            "inclusive_end": True,
            "four_n_plus_one": True,
            "history_frames": HISTORY_FRAMES,
        },
        "phase_provenance": str(final_dir / "phase_provenance.json"),
        "phase_provenance_sha256": sha256_file(
            final_dir / "phase_provenance.json"
        ),
    }
    core_names = (
        "actor_id_map.json",
        "commands.jsonl",
        "contacts.jsonl",
        "sidecar.hdf5",
        "phase_provenance.json",
    )
    metadata["file_sha256"] = {
        name: sha256_file(final_dir / name) for name in core_names
    }
    write_json(final_dir / "metadata.json", metadata)
    return metadata


def recover_completed_adjust_a_reference(artifact_root: Path) -> Mapping[str, Any]:
    """Reassemble launch 4 from immutable raw bytes; never execute physics."""
    task_root = artifact_root / "tasks/adjust_bottle"
    final_dir = artifact_root / "references/adjust_bottle/A"
    boundary = read_json(task_root / "checkpoint/boundary.json")
    metadata = build_reference(
        final_dir=final_dir,
        task="adjust_bottle",
        branch="A",
        raw_full_dir=task_root / "canonical_raw",
        raw_branch_dir=task_root / "raw/A",
        boundary=boundary,
        checkpoint_path=task_root / "checkpoint/physx_boundary.pack",
    )
    metadata.update(
        recovered_from_completed_scientific_launch=True,
        recovered_simulator_execution_index=4,
        simulator_reexecuted=False,
        recovery_kind="offline_reference_assembly_only",
    )
    write_json(final_dir / "metadata.json", metadata)
    gate = branch_gate(final_dir, "adjust_bottle", "A")
    write_json(
        final_dir / "run_result.json",
        {
            "task": "adjust_bottle",
            "branch": "A",
            "seed": SEED,
            "execution_index": 4,
            "status": "passed" if gate["passed"] else "branch_gate_failed",
            "branch_gate": gate,
            "recovered_from_completed_scientific_launch": True,
            "simulator_reexecuted": False,
            "completed_at_utc": utc_now(),
        },
    )
    return {
        "passed": bool(gate["passed"]),
        "reference": str(final_dir),
        "reference_sidecar_sha256": sha256_file(final_dir / "sidecar.hdf5"),
        "reference_metadata_sha256": sha256_file(final_dir / "metadata.json"),
        "branch_gate_sha256": sha256_file(final_dir / "gate.json"),
        "branch_gate": gate,
        "simulator_execution_index": 4,
        "simulator_reexecuted": False,
    }


def mask_metrics(mask: np.ndarray, target_ids: set[int]) -> Mapping[str, Any]:
    ys, xs = np.where(np.isin(mask, list(target_ids)))
    if not len(xs):
        return {"area_px": 0, "centroid_xy": None, "bbox_xyxy": None, "border_touch": False}
    height, width = mask.shape
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return {
        "area_px": int(len(xs)),
        "centroid_xy": [float(xs.mean()), float(ys.mean())],
        "bbox_xyxy": bbox,
        "border_touch": bool(
            bbox[0] == 0 or bbox[1] == 0 or bbox[2] == width - 1 or bbox[3] == height - 1
        ),
    }


def project_pose(pose: np.ndarray, intrinsic: np.ndarray, extrinsic: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([np.asarray(pose[:3], dtype=np.float64), [1.0]])
    camera = np.asarray(extrinsic, dtype=np.float64) @ homogeneous
    pixel = np.asarray(intrinsic, dtype=np.float64) @ camera
    return pixel[:2] / pixel[2]


def capture_planner_simulator_state(
    task_obj: Any,
    adapter: Any,
) -> Mapping[str, Any]:
    """Capture strict simulator evidence before/after a planning-only call."""

    from bwm_smoke.robotwin_sidecar_adapter import (
        _entity_actor_id,
        _pose_wxyz,
        _scene_entities,
        commanded_normalized_gripper_drive_target,
    )

    flush_adapter(adapter)
    task_obj._update_render()
    camera = adapter.head_camera
    camera.take_picture()
    segmentation = np.asarray(camera.get_picture("Segmentation"))
    if segmentation.ndim != 3 or segmentation.shape[-1] < 2:
        raise RuntimeError("planner_snapshot_segmentation_invalid")
    actor_mask = segmentation[..., 1].astype(np.uint32, copy=False)
    actors = {
        str(_entity_actor_id(entity)): _pose_wxyz(entity).tolist()
        for entity in _scene_entities(task_obj.scene)
    }
    eef14, robot_state = _current_robot_eef14(task_obj)
    commands_path = Path(adapter.writer.output_dir) / "commands.jsonl"
    contacts_path = Path(adapter.writer.output_dir) / "contacts.jsonl"
    record = {
        "physics_step": int(adapter.physics_step),
        "latest_frame_index": int(adapter.latest_frame_index),
        "actor_pose_wxyz_by_actor_id": dict(sorted(actors.items(), key=lambda item: int(item[0]))),
        "eef14": eef14.tolist(),
        "robot_state": robot_state,
        "left_gripper_drive_target": commanded_normalized_gripper_drive_target(
            task_obj.robot, "left"
        ),
        "right_gripper_drive_target": commanded_normalized_gripper_drive_target(
            task_obj.robot, "right"
        ),
        "camera_intrinsic_cv": np.asarray(camera.get_intrinsic_matrix()).tolist(),
        "camera_extrinsic_cv": np.asarray(camera.get_extrinsic_matrix()).tolist(),
        "camera_cam2world_gl": np.asarray(camera.get_model_matrix()).tolist(),
        "raw_actor_id_mask_shape": list(actor_mask.shape),
        "raw_actor_id_mask_sha256": array_sha256(actor_mask),
        "physx_pack_sha256": sha256(task_obj.scene.get_physx_system().pack()).hexdigest(),
        "commands_sha256": sha256_file(commands_path),
        "contacts_sha256": sha256_file(contacts_path),
        "command_row_count": len(load_lines(commands_path)),
        "contact_row_count": len(load_lines(contacts_path)),
    }
    record["strict_state_sha256"] = sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return record


def compare_planner_simulator_state(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Require exact equality; no tolerance or rounded comparison is used."""

    left = dict(before)
    right = dict(after)
    left_digest = left.pop("strict_state_sha256", None)
    right_digest = right.pop("strict_state_sha256", None)
    differing = [key for key in sorted(left) if left.get(key) != right.get(key)]
    if set(left) != set(right):
        differing.extend(sorted(set(left) ^ set(right)))
    differing = sorted(set(differing))
    return {
        "passed": not differing and left_digest == right_digest,
        "comparison": "strict_exact_without_rounding",
        "differing_fields": differing,
        "before_state_sha256": left_digest,
        "after_state_sha256": right_digest,
        "before": before,
        "after": after,
    }


def planned_target_projection_gate(
    task_obj: Any,
    task_name: str,
    *,
    branch_deltas: Mapping[str, np.ndarray],
    boundary_gate: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Project current target endpoints without executing either branch."""

    from bwm_smoke.robotwin_sidecar_adapter import _pose_wxyz

    if set(branch_deltas) != {"A", "A_prime"}:
        raise ValueError("projection_gate_requires_A_and_A_prime")
    target_name = str(TASK_INPUTS[task_name]["target"])
    target_source = stage3_related_actors(task_obj, task_name)[target_name]
    start_pose = _pose_wxyz(target_source)
    intrinsic = np.asarray(boundary_gate["camera_intrinsic_cv"], dtype=np.float64)
    extrinsic = np.asarray(boundary_gate["camera_extrinsic_cv"], dtype=np.float64)
    start_pixel = project_pose(start_pose, intrinsic, extrinsic)
    branches: dict[str, Any] = {}
    for branch, delta in branch_deltas.items():
        endpoint = start_pose.copy()
        endpoint[:2] += np.asarray(delta, dtype=np.float64)
        endpoint_pixel = project_pose(endpoint, intrinsic, extrinsic)
        bounds = ((-0.60, 0.60), (-0.40, 0.40), (0.70, 1.50))
        workspace_passed = all(
            low <= float(endpoint[axis]) <= high
            for axis, (low, high) in enumerate(bounds)
        )
        branches[branch] = {
            "delta_xy_m": np.asarray(delta, dtype=np.float64).tolist(),
            "target_start_pose_wxyz": start_pose.tolist(),
            "target_endpoint_pose_wxyz": endpoint.tolist(),
            "target_start_pixel_xy": start_pixel.tolist(),
            "target_endpoint_pixel_xy": endpoint_pixel.tolist(),
            "target_pixel_displacement_xy": (endpoint_pixel - start_pixel).tolist(),
            "target_workspace_passed": workspace_passed,
        }
    separation = float(
        np.linalg.norm(
            np.asarray(branches["A"]["target_endpoint_pixel_xy"])
            - np.asarray(branches["A_prime"]["target_endpoint_pixel_xy"])
        )
    )
    visibility: dict[str, Any] = {"mode": "not_applicable"}
    if task_name == "move_can_pot":
        last_mask = boundary_gate["target_mask_metrics"][-1]
        bbox = np.asarray(last_mask["bbox_xyxy"], dtype=np.float64)
        height, width = 480, 640
        predicted = {}
        for branch in ("A", "A_prime"):
            shift = np.asarray(branches[branch]["target_pixel_displacement_xy"])
            predicted_bbox = bbox + np.asarray([shift[0], shift[1], shift[0], shift[1]])
            border_or_outside = bool(
                predicted_bbox[0] <= 0.0
                or predicted_bbox[1] <= 0.0
                or predicted_bbox[2] >= width - 1
                or predicted_bbox[3] >= height - 1
            )
            predicted[branch] = {
                "boundary_bbox_xyxy": bbox.tolist(),
                "translated_bbox_xyxy": predicted_bbox.tolist(),
                "border_or_outside_risk": border_or_outside,
                "area_model": "translation_only_area_unchanged_unverified",
            }
        visibility = {
            "mode": "static_translation_of_last_history_raw_mask_bbox",
            "image_width": width,
            "image_height": height,
            "branches": predicted,
            "full_frame_visibility": "unresolved_without_execution",
        }
    return {
        "passed": bool(
            separation >= float(TASK_INPUTS[task_name]["separation_px"])
            and all(item["target_workspace_passed"] for item in branches.values())
        ),
        "task": task_name,
        "projection_formula": "pixel = K @ E_world_to_camera_cv @ [x,y,z,1]; divide by depth",
        "branches": branches,
        "projected_A_A_prime_endpoint_separation_px": separation,
        "minimum_required_separation_px": float(TASK_INPUTS[task_name]["separation_px"]),
        "visibility_risk": visibility,
        "physical_contact_status": (
            "planned_unresolved_without_execution"
            if task_name == "stack_blocks_two"
            else "not_evaluated_without_execution"
        ),
    }


def stage3_related_actors(task_obj: Any, task_name: str) -> Mapping[str, Any]:
    """Small indirection so CPU tests can replace task actor lookup."""

    import bwm_smoke.stage3_execution as stage3

    return stage3._related_actors(task_obj, task_name)


def angle_degrees(first: np.ndarray, second: np.ndarray) -> float | None:
    left = float(np.linalg.norm(first))
    right = float(np.linalg.norm(second))
    if left <= 1e-12 or right <= 1e-12:
        return None
    cosine = float(np.dot(first, second) / (left * right))
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))


def stat_arrays() -> tuple[np.ndarray, np.ndarray]:
    from bwm_smoke.conversion import state_pose_stats_to_eef14

    data = read_json(STAT_JSON)["state_pose"]
    return (
        state_pose_stats_to_eef14(np.asarray(data["p01"])),
        state_pose_stats_to_eef14(np.asarray(data["p99"])),
    )


def observed_v1_terminal_settling_envelope(
    diagnosis: Mapping[str, Any], *, terminal_start_frame: int = 32
) -> np.ndarray:
    values = np.asarray(diagnosis["normalisation"]["realised_eef14"], dtype=np.float64)
    if values.shape != (REFERENCE_FRAMES, 14) or not np.isfinite(values).all():
        raise ValueError("v1_diagnosis_eef14_invalid")
    if terminal_start_frame < 0 or terminal_start_frame >= len(values):
        raise ValueError("v1_terminal_start_frame_invalid")
    return np.max(
        np.abs(values[terminal_start_frame:] - values[terminal_start_frame]), axis=0
    )


def normalisation_safety_guard(
    *,
    p01: np.ndarray,
    p99: np.ndarray,
    observed_values: np.ndarray,
    settling_envelope: np.ndarray,
) -> Mapping[str, Any]:
    """Record the superseded symmetric margin as warning-only evidence."""

    lower = np.asarray(p01, dtype=np.float64)
    upper = np.asarray(p99, dtype=np.float64)
    values = np.asarray(observed_values, dtype=np.float64)
    settling = np.asarray(settling_envelope, dtype=np.float64)
    if lower.shape != (14,) or upper.shape != (14,) or settling.shape != (14,):
        raise ValueError("normalisation_guard_shape_mismatch")
    if values.ndim != 2 or values.shape[1] != 14:
        raise ValueError("normalisation_guard_values_shape_mismatch")
    if not (
        np.isfinite(lower).all()
        and np.isfinite(upper).all()
        and np.isfinite(values).all()
        and np.isfinite(settling).all()
    ):
        raise ValueError("normalisation_guard_nonfinite")
    if np.any(upper <= lower) or np.any(settling < 0.0):
        raise ValueError("normalisation_guard_invalid_range")
    ulp = np.maximum.reduce(
        [
            np.abs(np.spacing(lower.astype(np.float32))).astype(np.float64),
            np.abs(np.spacing(upper.astype(np.float32))).astype(np.float64),
            np.max(
                np.abs(np.spacing(values.astype(np.float32))).astype(np.float64),
                axis=0,
            ),
        ]
    )
    restore = np.zeros(14, dtype=np.float64)
    restore[list(POSITION_DIMS)] = POSITION_RESTORE_TOLERANCE_M
    restore[list(ROTATION_DIMS)] = ROTATION_RESTORE_TOLERANCE_RAD
    guard = (
        restore
        + SAFETY_SETTLING_MULTIPLIER * settling
        + SAFETY_FLOAT32_ULP_MULTIPLIER * ulp
    )
    return {
        "formula": (
            "restore_tolerance + 2 * observed_v1_terminal_settling_envelope "
            "+ 8 * worst_float32_ulp"
        ),
        "restore_tolerance": restore.tolist(),
        "observed_settling_envelope": settling.tolist(),
        "worst_float32_ulp": ulp.tolist(),
        "required_margin": guard.tolist(),
        "role": "warning_only",
        "hard_gate": False,
        "stage2_audit_decision": (
            "restore tolerance is not a normalization margin; symmetric settling "
            "and eight-ULP terms are informational only"
        ),
    }


def directional_normalisation_forecast(
    stable_history_eef14: np.ndarray,
    *,
    p01: np.ndarray,
    p99: np.ndarray,
    forecast_future_frames: int = FUTURE_FRAMES,
) -> Mapping[str, Any]:
    """Hard-stop only a monotone position trend forecast to cross p01/p99.

    The Stage 2 audit does not justify componentwise Euler or symmetric gripper
    forecasts. Those dimensions remain warning-only until an exact planned or
    realised float32 value actually exceeds the frozen bounds.
    """

    history = np.asarray(stable_history_eef14, dtype=np.float32)
    lower = np.asarray(p01, dtype=np.float32)
    upper = np.asarray(p99, dtype=np.float32)
    if history.shape != (HISTORY_FRAMES, 14):
        raise ValueError("directional_forecast_requires_real_nine_frame_history")
    if lower.shape != (14,) or upper.shape != (14,):
        raise ValueError("directional_forecast_statistics_shape")
    if not (
        np.isfinite(history).all()
        and np.isfinite(lower).all()
        and np.isfinite(upper).all()
    ):
        raise ValueError("directional_forecast_nonfinite")
    if int(forecast_future_frames) < 0:
        raise ValueError("directional_forecast_negative_horizon")
    rows: list[Mapping[str, Any]] = []
    hard_stop_dimensions: list[int] = []
    for dimension in range(14):
        values = history[:, dimension].astype(np.float64)
        current = float(values[-1])
        lower_margin = current - float(lower[dimension])
        upper_margin = float(upper[dimension]) - current
        nearest_bound = "lower" if lower_margin <= upper_margin else "upper"
        steps = np.diff(values)
        if nearest_bound == "lower":
            outward_steps = -steps
            signed_outward = float(values[0] - values[-1])
        else:
            outward_steps = steps
            signed_outward = float(values[-1] - values[0])
        dimension_kind = (
            "position"
            if dimension in POSITION_DIMS
            else ("rotation" if dimension in ROTATION_DIMS else "gripper")
        )
        clear_outward = bool(
            dimension_kind == "position"
            and signed_outward > 0.0
            and np.all(outward_steps >= 0.0)
            and np.any(outward_steps > 0.0)
        )
        rate = signed_outward / float(HISTORY_FRAMES - 1)
        forecast = (
            current - rate * int(forecast_future_frames)
            if nearest_bound == "lower"
            else current + rate * int(forecast_future_frames)
        )
        projected_crossing = bool(
            clear_outward
            and (
                forecast < float(lower[dimension])
                or forecast > float(upper[dimension])
            )
        )
        hard_stop = bool(dimension_kind == "position" and projected_crossing)
        if hard_stop:
            hard_stop_dimensions.append(dimension)
        rows.append(
            {
                "dimension": dimension,
                "name": EEF14_NAMES[dimension],
                "kind": dimension_kind,
                "nearest_bound": nearest_bound,
                "signed_outward_drift_last_nine": signed_outward,
                "monotone_outward": clear_outward,
                "forecast_future_frames": int(forecast_future_frames),
                "forecast_value": forecast,
                "projected_p01_p99_crossing": projected_crossing,
                "hard_stop": hard_stop,
                "policy": (
                    "directional_position_forecast"
                    if dimension_kind == "position"
                    else "warning_only_exact_range_remains_hard"
                ),
            }
        )
    return {
        "passed": not hard_stop_dimensions,
        "hard_stop_dimensions": hard_stop_dimensions,
        "criterion": (
            "all eight signed position steps monotone outward, nonzero net drift, "
            "and linear forecast over the fixed 132 future frames crosses p01/p99"
        ),
        "rotation_policy": "quaternion physical checks; exact Euler p01/p99 only",
        "gripper_policy": "physical [0,1] and exact p01/p99; no symmetric forecast",
        "per_dimension": rows,
    }


def normalisation_margin_gate(
    eef14: np.ndarray,
    *,
    p01: np.ndarray,
    p99: np.ndarray,
    required_margin: np.ndarray,
    source_identity: Mapping[str, Any],
    expected_checkpoint_sha256: str,
    expected_history_sha256: str,
    expected_source_kind: str = "current_postgrasp_v2_checkpoint_history",
    stable_history_eef14: np.ndarray | None = None,
) -> Mapping[str, Any]:
    """Apply frozen range gates and record the later interior margin as warning."""

    values = np.asarray(eef14, dtype=np.float32)
    lower = np.asarray(p01, dtype=np.float32)
    upper = np.asarray(p99, dtype=np.float32)
    guard = np.asarray(required_margin, dtype=np.float64)
    reasons: list[str] = []
    if values.ndim != 2 or values.shape[1] != 14:
        reasons.append("eef14_shape")
    if lower.shape != (14,) or upper.shape != (14,) or guard.shape != (14,):
        reasons.append("statistics_shape")
    if reasons:
        return {"passed": False, "reasons": reasons}
    if not (
        np.isfinite(values).all()
        and np.isfinite(lower).all()
        and np.isfinite(upper).all()
        and np.isfinite(guard).all()
    ):
        reasons.append("nonfinite")
    if source_identity.get("kind") != expected_source_kind:
        reasons.append("source_is_not_current_v2_checkpoint_history")
    if source_identity.get("checkpoint_sha256") != expected_checkpoint_sha256:
        reasons.append("checkpoint_sha256_mismatch")
    if source_identity.get("history_eef14_sha256") != expected_history_sha256:
        reasons.append("history_eef14_sha256_mismatch")
    if reasons:
        return {"passed": False, "reasons": reasons}
    lower_margin = np.min(values.astype(np.float64) - lower.astype(np.float64), axis=0)
    upper_margin = np.min(upper.astype(np.float64) - values.astype(np.float64), axis=0)
    minimum_margin = np.minimum(lower_margin, upper_margin)
    out_of_range = np.where(minimum_margin < 0.0)[0]
    below_guard = np.where(minimum_margin < guard)[0]
    if len(out_of_range):
        reasons.append(f"p01_p99_violation_dimensions:{out_of_range.tolist()}")
    directional = None
    if stable_history_eef14 is not None:
        directional = directional_normalisation_forecast(
            stable_history_eef14,
            p01=lower,
            p99=upper,
            forecast_future_frames=FUTURE_FRAMES,
        )
        if directional["hard_stop_dimensions"]:
            reasons.append(
                "directional_forecast_crossing_dimensions:"
                f"{directional['hard_stop_dimensions']}"
            )
    per_dimension = [
        {
            "dimension": index,
            "name": EEF14_NAMES[index],
            "p01": float(lower[index]),
            "p99": float(upper[index]),
            "actual_min": float(values[:, index].min()),
            "actual_max": float(values[:, index].max()),
            "lower_margin": float(lower_margin[index]),
            "upper_margin": float(upper_margin[index]),
            "minimum_margin": float(minimum_margin[index]),
            "required_safety_margin": float(guard[index]),
            "inside_p01_p99": bool(minimum_margin[index] >= 0.0),
            "safety_margin_passed": bool(minimum_margin[index] >= guard[index]),
            "interior_safety_status": (
                "pass" if minimum_margin[index] >= guard[index] else "warning"
            ),
        }
        for index in range(14)
    ]
    return {
        "passed": not reasons,
        "reasons": reasons,
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "finite": True,
        "source_identity": dict(source_identity),
        "minimum_margin_per_dimension": minimum_margin.tolist(),
        "required_margin_per_dimension": guard.tolist(),
        "interior_safety_guard_role": "warning_only",
        "interior_safety_warning_dimensions": below_guard.tolist(),
        "directional_forecast_gate": directional,
        "minimum_margin_dimension": int(np.argmin(minimum_margin)),
        "minimum_margin": float(np.min(minimum_margin)),
        "per_dimension": per_dimension,
    }


def planned_eef14_contract(
    history_eef14: np.ndarray,
    *,
    active_arm: str,
    requested_delta_xy_m: np.ndarray,
) -> tuple[np.ndarray, Mapping[str, Any]]:
    """Create the 141-row CPU contract from exact history and fixed waypoints."""

    history = np.asarray(history_eef14, dtype=np.float32)
    delta = np.asarray(requested_delta_xy_m, dtype=np.float64)
    if history.shape != (HISTORY_FRAMES, 14) or not np.isfinite(history).all():
        raise ValueError("planned_eef14_history_invalid")
    if active_arm not in ("left", "right") or delta.shape != (2,):
        raise ValueError("planned_eef14_branch_definition_invalid")
    if not np.isfinite(delta).all():
        raise ValueError("planned_eef14_delta_nonfinite")
    distance = float(np.linalg.norm(delta))
    waypoint_count = max(
        1, int(np.ceil(distance / CARTESIAN_WAYPOINT_MAX_XY_STEP_M))
    )
    boundary = history[-1].astype(np.float64)
    rows = np.repeat(boundary[None, :], waypoint_count, axis=0)
    position_start = 0 if active_arm == "left" else 7
    alpha = np.arange(1, waypoint_count + 1, dtype=np.float64) / waypoint_count
    rows[:, position_start : position_start + 2] += alpha[:, None] * delta[None, :]
    if HISTORY_FRAMES + waypoint_count > REFERENCE_FRAMES:
        raise ValueError("planned_eef14_waypoints_exceed_fixed_horizon")
    padding = np.repeat(
        rows[-1:], REFERENCE_FRAMES - HISTORY_FRAMES - waypoint_count, axis=0
    )
    contract = np.concatenate([history.astype(np.float64), rows, padding], axis=0).astype(
        np.float32
    )
    if contract.shape != (REFERENCE_FRAMES, 14):
        raise AssertionError("planned_eef14_contract_not_141_by_14")
    z_dimension = position_start + 2
    rotation_dimensions = tuple(range(position_start + 3, position_start + 6))
    if not np.array_equal(
        contract[TPG_LOCAL:, z_dimension],
        np.repeat(contract[TPG_LOCAL, z_dimension], REFERENCE_FRAMES - TPG_LOCAL),
    ):
        raise ValueError("planned_eef14_world_z_changed")
    for dimension in rotation_dimensions:
        if not np.array_equal(
            contract[TPG_LOCAL:, dimension],
            np.repeat(contract[TPG_LOCAL, dimension], REFERENCE_FRAMES - TPG_LOCAL),
        ):
            raise ValueError("planned_eef14_orientation_changed")
    return contract, {
        "frame_count": REFERENCE_FRAMES,
        "waypoint_count": waypoint_count,
        "maximum_xy_step_m": CARTESIAN_WAYPOINT_MAX_XY_STEP_M,
        "active_arm": active_arm,
        "requested_delta_xy_m": delta.tolist(),
        "constant_world_z": True,
        "constant_orientation": True,
        "terminal_padding_starts_local_frame": HISTORY_FRAMES + waypoint_count,
    }


def planned_eef14_contract_v21(
    history_eef14: np.ndarray,
    *,
    active_arm: str,
    requested_delta_xy_m: np.ndarray,
) -> tuple[np.ndarray, Mapping[str, Any]]:
    """Create the fixed-time 141-row conditioning contract for v2.1."""

    history = np.asarray(history_eef14, dtype=np.float32)
    delta = np.asarray(requested_delta_xy_m, dtype=np.float64)
    temporal = v21_temporal_contract()
    if history.shape != (HISTORY_FRAMES, 14) or not np.isfinite(history).all():
        raise ValueError("planned_v21_eef14_history_invalid")
    if active_arm not in ("left", "right") or delta.shape != (2,):
        raise ValueError("planned_v21_eef14_branch_definition_invalid")
    if not np.isfinite(delta).all():
        raise ValueError("planned_v21_eef14_delta_nonfinite")
    boundary = history[-1].astype(np.float64)
    movement_frames = np.arange(
        temporal.movement_start_local_frame,
        temporal.movement_complete_local_frame + 1,
        dtype=np.int64,
    )
    elapsed_steps = np.asarray(
        [
            physics_step_for_frame(int(frame)) - physics_step_for_frame(TPG_LOCAL)
            for frame in movement_frames
        ],
        dtype=np.float64,
    )
    progress = minimum_jerk_progress(elapsed_steps / temporal.movement_physics_steps)
    movement = np.repeat(boundary[None, :], len(movement_frames), axis=0)
    position_start = 0 if active_arm == "left" else 7
    movement[:, position_start : position_start + 2] += (
        progress[:, None] * delta[None, :]
    )
    movement[-1, position_start : position_start + 2] = (
        boundary[position_start : position_start + 2] + delta
    )
    terminal_count = TE_LOCAL - temporal.terminal_hold_start_local_frame + 1
    terminal = np.repeat(movement[-1:], terminal_count, axis=0)
    contract = np.concatenate(
        [history.astype(np.float64), movement, terminal], axis=0
    ).astype(np.float32)
    if contract.shape != (REFERENCE_FRAMES, 14):
        raise AssertionError("planned_v21_eef14_contract_not_141_by_14")
    z_dimension = position_start + 2
    rotation_dimensions = tuple(range(position_start + 3, position_start + 6))
    if not np.array_equal(
        contract[TPG_LOCAL:, z_dimension],
        np.repeat(contract[TPG_LOCAL, z_dimension], REFERENCE_FRAMES - TPG_LOCAL),
    ):
        raise ValueError("planned_v21_eef14_world_z_changed")
    for dimension in rotation_dimensions:
        if not np.array_equal(
            contract[TPG_LOCAL:, dimension],
            np.repeat(contract[TPG_LOCAL, dimension], REFERENCE_FRAMES - TPG_LOCAL),
        ):
            raise ValueError("planned_v21_eef14_orientation_changed")
    if not np.array_equal(
        contract[temporal.terminal_hold_start_local_frame :],
        np.repeat(
            contract[temporal.movement_complete_local_frame][None, :],
            terminal_count,
            axis=0,
        ),
    ):
        raise ValueError("planned_v21_terminal_hold_changed")
    return contract, {
        "protocol": PROTOCOL_V21,
        "frame_count": REFERENCE_FRAMES,
        "active_arm": active_arm,
        "requested_delta_xy_m": delta.tolist(),
        "constant_world_z": True,
        "constant_orientation": True,
        "movement_start_local_frame": temporal.movement_start_local_frame,
        "movement_complete_local_frame": temporal.movement_complete_local_frame,
        "movement_sampled_frames": int(len(movement_frames)),
        "movement_physics_steps": temporal.movement_physics_steps,
        "terminal_hold_start_local_frame": temporal.terminal_hold_start_local_frame,
        "terminal_hold_sampled_frames": terminal_count,
        "terminal_hold_physics_steps": temporal.terminal_hold_physics_steps,
        "terminal_local_frame": temporal.terminal_local_frame,
        "scalar_time_law": "10u^3-15u^4+6u^5",
    }


def inactive_stabilisation_plan(
    current_eef14: np.ndarray,
    *,
    active_arm: str,
    p01: np.ndarray,
    p99: np.ndarray,
    required_margin: np.ndarray,
) -> Mapping[str, Any]:
    """Record margin warnings without moving the robot to manufacture margin."""

    current = np.asarray(current_eef14, dtype=np.float64)
    lower = np.asarray(p01, dtype=np.float64)
    upper = np.asarray(p99, dtype=np.float64)
    guard = np.asarray(required_margin, dtype=np.float64)
    if current.shape != (14,) or not np.isfinite(current).all():
        raise ValueError("inactive_stabilisation_current_eef14_invalid")
    if active_arm not in ("left", "right"):
        raise ValueError("inactive_stabilisation_active_arm_invalid")
    minimum_margin = np.minimum(current - lower, upper - current)
    out_of_range = np.where(minimum_margin < 0.0)[0].tolist()
    warnings = np.where(minimum_margin < guard)[0].tolist()
    return {
        "passed": not out_of_range,
        "reasons": (
            []
            if not out_of_range
            else [f"p01_p99_violation_dimensions:{out_of_range}"]
        ),
        "active_arm": active_arm,
        "inactive_arm": "right" if active_arm == "left" else "left",
        "required": False,
        "automatic_margin_stabilisation_disabled": True,
        "maximum_common_actions": 0,
        "must_execute_before_shared_nine_frame_history": True,
        "branch_specific": False,
        "source_eef14": current.tolist(),
        "target_eef14": current.tolist(),
        "changes": [],
        "interior_safety_guard_role": "warning_only",
        "interior_safety_warning_dimensions": warnings,
        "minimum_margin_per_dimension": minimum_margin.tolist(),
        "required_margin_per_dimension_informational_only": guard.tolist(),
    }


def _current_robot_eef14(task_obj: Any) -> tuple[np.ndarray, Mapping[str, Any]]:
    from bwm_smoke.conversion import ConversionContract, convert_robotwin_eef14
    from bwm_smoke.robotwin_sidecar_adapter import actual_normalized_gripper_state

    left_pose = np.asarray(task_obj.robot.get_left_ee_pose(), dtype=np.float64)
    right_pose = np.asarray(task_obj.robot.get_right_ee_pose(), dtype=np.float64)
    left_gripper = float(actual_normalized_gripper_state(task_obj.robot, "left"))
    right_gripper = float(actual_normalized_gripper_state(task_obj.robot, "right"))
    eef14 = convert_robotwin_eef14(
        left_pose[None, :],
        np.asarray([left_gripper]),
        right_pose[None, :],
        np.asarray([right_gripper]),
        contract=ConversionContract(),
    )[0]
    return eef14, {
        "left_pose_wxyz": left_pose.tolist(),
        "right_pose_wxyz": right_pose.tolist(),
        "left_gripper": left_gripper,
        "right_gripper": right_gripper,
    }


def load_v1_diagnosis_for_guard(
    project_root: Path, *, task_name: str
) -> Mapping[str, Any]:
    if task_name != "adjust_bottle":
        raise RuntimeError(
            f"v2_task_specific_restore_settling_evidence_unavailable:{task_name}"
        )
    config = yaml.safe_load(
        (Path(project_root) / "configs/stage3_simulator.yaml").read_text(
            encoding="utf-8"
        )
    )
    comparator = config["reproducibility_gate"]["common_prefix_terminal"]
    if (
        float(comparator["eef_translation_m_max"])
        != POSITION_RESTORE_TOLERANCE_M
        or float(comparator["eef_rotation_rad_max"])
        != ROTATION_RESTORE_TOLERANCE_RAD
    ):
        raise RuntimeError("frozen_restore_tolerance_source_mismatch")
    path = Path(project_root) / "docs/stage3_adjust_A_failure_diagnosis.json"
    if not path.is_file() or sha256_file(path) != V1_DIAGNOSIS_SHA256:
        raise RuntimeError("frozen_v1_diagnosis_hash_mismatch")
    return read_json(path)


def collect_task_specific_settling_evidence(
    adapter: Any,
    *,
    raw_dir: Path,
    task_name: str,
    output_path: Path,
) -> Mapping[str, Any]:
    """Measure the frozen 109-frame common settling interval for Stack/Move.

    The interval is executed before stabilisation and before the shared
    nine-frame history.  It uses one held low-level state and is never used to
    search for a favourable position.
    """

    from bwm_smoke.conversion import ConversionContract, convert_robotwin_eef14

    if task_name not in ("stack_blocks_two", "move_can_pot"):
        raise ValueError("task_specific_settling_evidence_task_not_authorised")
    if TASK_SPECIFIC_SETTLING_FRAMES != 109:
        raise AssertionError("task_specific_settling_frame_contract_changed")
    start_frame = int(adapter.clock.next_frame_index)
    end_frame = start_frame + TASK_SPECIFIC_SETTLING_FRAMES - 1
    held = adapter.freeze_low_level_state()
    adapter.hold_until_frame(
        held,
        end_frame,
        gripper_hold_mode="preserve_drive_target",
    )
    flush_adapter(adapter)
    with h5py.File(Path(raw_dir) / "sidecar.hdf5", "r") as h5:
        left = np.asarray(h5["frames/eef/left_pose_wxyz"][start_frame : end_frame + 1])
        right = np.asarray(h5["frames/eef/right_pose_wxyz"][start_frame : end_frame + 1])
        left_gripper = np.asarray(h5["frames/eef/left_gripper"][start_frame : end_frame + 1])
        right_gripper = np.asarray(h5["frames/eef/right_gripper"][start_frame : end_frame + 1])
    eef14 = convert_robotwin_eef14(
        left,
        left_gripper,
        right,
        right_gripper,
        contract=ConversionContract(),
    )
    if eef14.shape != (TASK_SPECIFIC_SETTLING_FRAMES, 14):
        raise RuntimeError("task_specific_settling_eef14_shape")
    if not np.isfinite(eef14).all():
        raise RuntimeError("task_specific_settling_eef14_nonfinite")
    settling = np.max(np.abs(eef14 - eef14[0]), axis=0)
    p01, p99 = stat_arrays()
    guard = normalisation_safety_guard(
        p01=p01,
        p99=p99,
        observed_values=eef14,
        settling_envelope=settling,
    )
    record = {
        "passed": True,
        "protocol": PROTOCOL_V21_PLAN_ONLY,
        "task": task_name,
        "source_kind": "current_task_specific_common_prehistory_settling_hold",
        "branch_specific": False,
        "search_performed": False,
        "frame_count": TASK_SPECIFIC_SETTLING_FRAMES,
        "frame_range_inclusive": [start_frame, end_frame],
        "physics_step_range_inclusive": [
            physics_step_for_frame(start_frame),
            physics_step_for_frame(end_frame),
        ],
        "eef14_sha256": array_sha256(eef14),
        "eef14_start": eef14[0].tolist(),
        "eef14_end": eef14[-1].tolist(),
        "settling_envelope": settling.tolist(),
        "guard": guard,
        "held_low_level_state": held_to_json(held),
    }
    write_json(output_path, record)
    return record


def prepare_common_inactive_stabilisation(
    task_obj: Any,
    *,
    task_name: str,
    active_arm_obj: Any,
    project_root: Path,
    output_path: Path,
    task_specific_settling_evidence: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    """Apply the corrected audit policy without automatic margin motion."""

    p01, p99 = stat_arrays()
    if task_specific_settling_evidence is None:
        diagnosis = load_v1_diagnosis_for_guard(project_root, task_name=task_name)
        diagnosis_values = np.asarray(
            diagnosis["normalisation"]["realised_eef14"], dtype=np.float64
        )
        settling = observed_v1_terminal_settling_envelope(diagnosis)
        guard_record = normalisation_safety_guard(
            p01=p01,
            p99=p99,
            observed_values=diagnosis_values,
            settling_envelope=settling,
        )
        guard_source = {
            "kind": "frozen_adjust_v1_terminal_settling",
            "diagnosis_sha256": V1_DIAGNOSIS_SHA256,
        }
    else:
        evidence = dict(task_specific_settling_evidence)
        if (
            evidence.get("task") != task_name
            or evidence.get("source_kind")
            != "current_task_specific_common_prehistory_settling_hold"
            or int(evidence.get("frame_count", -1)) != TASK_SPECIFIC_SETTLING_FRAMES
            or evidence.get("search_performed") is not False
        ):
            raise RuntimeError("task_specific_settling_evidence_identity_failed")
        guard_record = dict(evidence["guard"])
        guard_source = {
            "kind": evidence["source_kind"],
            "task": task_name,
            "eef14_sha256": evidence["eef14_sha256"],
            "frame_range_inclusive": evidence["frame_range_inclusive"],
        }
    guard = np.asarray(guard_record["required_margin"], dtype=np.float64)
    before_eef14, before_state = _current_robot_eef14(task_obj)
    active_arm = str(active_arm_obj)
    plan = dict(
        inactive_stabilisation_plan(
            before_eef14,
            active_arm=active_arm,
            p01=p01,
            p99=p99,
            required_margin=guard,
        )
    )
    plan["protocol"] = PROTOCOL_V21
    plan["guard"] = guard_record
    plan["guard_source"] = guard_source
    plan["before_state"] = before_state
    if not plan["passed"]:
        write_json(output_path, plan)
        raise RuntimeError(f"inactive_stabilisation_plan_failed:{plan['reasons']}")
    if plan["required"]:
        raise AssertionError("stage2_audit_forbids_automatic_margin_stabilisation")
    plan["execution"] = {
        "passed": True,
        "action_count": 0,
        "reason": "normalisation_margin_automation_disabled_by_stage2_audit",
        "eef_rotation_gripper_unchanged": True,
    }
    after_eef14, after_state = _current_robot_eef14(task_obj)
    live_hash = array_sha256(after_eef14.astype(np.float32))
    live_gate = normalisation_margin_gate(
        after_eef14[None, :],
        p01=p01,
        p99=p99,
        required_margin=guard,
        source_identity={
            "kind": "current_postgrasp_v2_live_pre_history",
            "checkpoint_sha256": live_hash,
            "history_eef14_sha256": live_hash,
        },
        expected_checkpoint_sha256=live_hash,
        expected_history_sha256=live_hash,
        expected_source_kind="current_postgrasp_v2_live_pre_history",
    )
    plan["after_state"] = after_state
    plan["live_pre_history_margin_gate"] = live_gate
    write_json(output_path, plan)
    if not live_gate["passed"]:
        raise RuntimeError(
            f"live_pre_history_normalisation_failed:{live_gate['reasons']}"
        )
    return plan


def exact_history_eef14_preflight(
    *,
    raw_dir: Path,
    history_start: int,
    tpg: int,
    checkpoint_sha256: str,
    project_root: Path,
    task_name: str,
    active_arm: str,
    branch_delta_xy_m: np.ndarray,
    task_specific_guard_record: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    """Gate the exact current nine rows plus the fixed-time v2.1 contract."""

    from bwm_smoke.conversion import ConversionContract, convert_robotwin_eef14

    with h5py.File(Path(raw_dir) / "sidecar.hdf5", "r") as h5:
        left = np.asarray(
            h5["frames/eef/left_pose_wxyz"][history_start : tpg + 1]
        )
        right = np.asarray(
            h5["frames/eef/right_pose_wxyz"][history_start : tpg + 1]
        )
        left_gripper = np.asarray(
            h5["frames/eef/left_gripper"][history_start : tpg + 1]
        )
        right_gripper = np.asarray(
            h5["frames/eef/right_gripper"][history_start : tpg + 1]
        )
    history = convert_robotwin_eef14(
        left,
        left_gripper,
        right,
        right_gripper,
        contract=ConversionContract(),
    )
    if history.shape != (HISTORY_FRAMES, 14):
        raise RuntimeError("exact_v2_history_is_not_nine_by_14")
    contract, plan = planned_eef14_contract_v21(
        history,
        active_arm=active_arm,
        requested_delta_xy_m=branch_delta_xy_m,
    )
    p01, p99 = stat_arrays()
    if task_specific_guard_record is None:
        diagnosis = load_v1_diagnosis_for_guard(project_root, task_name=task_name)
        diagnosis_values = np.asarray(
            diagnosis["normalisation"]["realised_eef14"], dtype=np.float64
        )
        guard_record = normalisation_safety_guard(
            p01=p01,
            p99=p99,
            observed_values=diagnosis_values,
            settling_envelope=observed_v1_terminal_settling_envelope(diagnosis),
        )
        guard_source = "frozen_adjust_v1_terminal_settling"
    else:
        guard_record = dict(task_specific_guard_record)
        if (
            guard_record.get("formula")
            != "restore_tolerance + 2 * observed_v1_terminal_settling_envelope + 8 * worst_float32_ulp"
        ):
            raise RuntimeError("task_specific_guard_formula_changed")
        guard_source = "current_task_specific_common_prehistory_settling_hold"
    history_hash = array_sha256(history)
    gate = normalisation_margin_gate(
        contract,
        p01=p01,
        p99=p99,
        required_margin=np.asarray(guard_record["required_margin"]),
        source_identity={
            "kind": "current_postgrasp_v21_checkpoint_history",
            "checkpoint_sha256": checkpoint_sha256,
            "history_eef14_sha256": history_hash,
        },
        expected_checkpoint_sha256=checkpoint_sha256,
        expected_history_sha256=history_hash,
        expected_source_kind="current_postgrasp_v21_checkpoint_history",
        stable_history_eef14=history,
    )
    return {
        "passed": bool(gate["passed"]),
        "protocol": PROTOCOL_V21,
        "exact_history_eef14_sha256": history_hash,
        "exact_history_eef14": history.tolist(),
        "planned_contract_eef14_sha256": array_sha256(contract),
        "planned_contract": plan,
        "guard": guard_record,
        "guard_source": guard_source,
        "normalisation_margin_gate": gate,
    }


def branch_gate(reference_dir: Path, task: str, branch: str) -> Mapping[str, Any]:
    from bwm_smoke.simulator_sidecar import validate_sidecar
    from bwm_smoke.stage3_reference import (
        load_reference_window,
        validate_normalisation_contract,
    )

    reasons: list[str] = []
    sidecar_validation = validate_sidecar(reference_dir)
    if not sidecar_validation.passed:
        reasons.extend(f"sidecar:{value}" for value in sidecar_validation.errors)
    window = load_reference_window(
        reference_dir, tb_global=TPG_LOCAL, te_global=TE_LOCAL,
        history_frames=HISTORY_FRAMES, expected_frames=REFERENCE_FRAMES,
    )
    p01, p99 = stat_arrays()
    normalisation = validate_normalisation_contract(window, p01, p99)
    if normalisation["clipped_values"] != 0:
        reasons.append(f"normalisation_clipped_values:{normalisation['clipped_values']}")
    metadata = read_json(reference_dir / "metadata.json")
    target = TASK_INPUTS[task]["target"]
    target_index = window.actor_names.index(target)
    target_track = window.actor_pose_wxyz[:, target_index]
    active_arm = metadata["active_arm"]
    active_eef = (
        window.left_eef_pose_wxyz if active_arm == "left" else window.right_eef_pose_wxyz
    )
    inactive_eef = (
        window.right_eef_pose_wxyz if active_arm == "left" else window.left_eef_pose_wxyz
    )
    active_gripper = window.left_gripper if active_arm == "left" else window.right_gripper
    inactive_gripper = window.right_gripper if active_arm == "left" else window.left_gripper
    target_ids = set(int(value) for value in metadata["related_actor_ids"][target])
    per_frame_masks = [mask_metrics(mask, target_ids) for mask in window.actor_id_mask]
    empty_frames = [index for index, item in enumerate(per_frame_masks) if item["area_px"] == 0]
    border_frames = [index for index, item in enumerate(per_frame_masks) if item["border_touch"]]
    if empty_frames:
        reasons.append(f"target_mask_empty_frames:{empty_frames}")
    if task == "move_can_pot" and border_frames:
        reasons.append(f"move_can_pot_target_mask_border_touch_frames:{border_frames}")
    bounds = ((-0.60, 0.60), (-0.40, 0.40), (0.70, 1.50))
    for axis, (low, high) in enumerate(bounds):
        if np.any(target_track[TPG_LOCAL:, axis] < low) or np.any(
            target_track[TPG_LOCAL:, axis] > high
        ):
            reasons.append(f"target_workspace_axis_{axis}")
    contacts = load_lines(reference_dir / "contacts.jsonl")
    max_penetration = 0.0
    max_target_gripper_impulse = 0.0
    max_related_impulse = 0.0
    related_name = TASK_INPUTS[task].get("reference")
    related_ids = (
        set(int(value) for value in metadata["related_actor_ids"][related_name])
        if related_name
        else set()
    )
    gripper_names = set(metadata["active_gripper_body_names"])
    robot_ids = set(int(value) for value in metadata["robot_body_actor_ids"])
    unexpected: list[str] = []
    for row in contacts:
        if int(row["frame_index"]) < TPG_LOCAL:
            continue
        separation = row.get("separation_m")
        if separation is not None:
            max_penetration = max(max_penetration, max(0.0, -float(separation)))
        ids = {int(row["body0_actor_id"]), int(row["body1_actor_id"])}
        names_pair = {str(row["body0"]), str(row["body1"])}
        impulse = float(np.linalg.norm(np.asarray(row.get("impulse", [0, 0, 0]))))
        if ids & target_ids and names_pair & gripper_names:
            max_target_gripper_impulse = max(max_target_gripper_impulse, impulse)
        if ids & target_ids and ids & related_ids:
            max_related_impulse = max(max_related_impulse, impulse)
        if impulse > 0.0 and ids & target_ids:
            other = next((value for value in ids if value not in target_ids), None)
            allowed = other in robot_ids
            if task == "stack_blocks_two" and branch == "A" and other in related_ids:
                allowed = True
            if not allowed:
                unexpected.append(f"{row['body0']}:{row['body1']}:{row['frame_index']}")
    if max_penetration >= 0.005:
        reasons.append(f"penetration_m:{max_penetration}")
    if max_target_gripper_impulse <= 0.0:
        reasons.append("no_nonzero_active_gripper_target_impulse_after_tpg")
    if unexpected:
        reasons.append(f"unexpected_target_contacts:{unexpected[:10]}")
    inactive_position = float(
        np.linalg.norm(inactive_eef[TPG_LOCAL:, :3] - inactive_eef[TPG_LOCAL, :3], axis=-1).max()
    )
    inactive_rotation = float(
        quat_geodesic(
            inactive_eef[TPG_LOCAL:, 3:],
            np.repeat(inactive_eef[TPG_LOCAL : TPG_LOCAL + 1, 3:], REFERENCE_FRAMES - TPG_LOCAL, axis=0),
        ).max()
    )
    inactive_gripper_drift = float(
        np.abs(inactive_gripper[TPG_LOCAL:] - inactive_gripper[TPG_LOCAL]).max()
    )
    active_gripper_drift = float(
        np.abs(active_gripper[TPG_LOCAL:] - active_gripper[TPG_LOCAL]).max()
    )
    active_rotation = float(
        quat_geodesic(
            active_eef[TPG_LOCAL:, 3:],
            np.repeat(active_eef[TPG_LOCAL : TPG_LOCAL + 1, 3:], REFERENCE_FRAMES - TPG_LOCAL, axis=0),
        ).max()
    )
    if inactive_position > 0.001:
        reasons.append(f"inactive_eef_position_drift_m:{inactive_position}")
    if inactive_rotation > 0.008726646259971648:
        reasons.append(f"inactive_eef_rotation_drift_rad:{inactive_rotation}")
    if inactive_gripper_drift > 0.01:
        reasons.append(f"inactive_gripper_drift:{inactive_gripper_drift}")
    if active_gripper_drift > 0.01:
        reasons.append(f"active_gripper_drift:{active_gripper_drift}")
    if active_rotation > 0.008726646259971648:
        reasons.append(f"active_eef_orientation_drift_rad:{active_rotation}")
    target_rotation = float(
        quat_geodesic(
            target_track[TPG_LOCAL:, 3:],
            np.repeat(target_track[TPG_LOCAL : TPG_LOCAL + 1, 3:], REFERENCE_FRAMES - TPG_LOCAL, axis=0),
        ).max()
    )
    if target_rotation > 0.017453292519943295:
        reasons.append(f"target_orientation_drift_rad:{target_rotation}")
    target_eef_terminal_distance = float(
        np.linalg.norm(target_track[-1, :3] - active_eef[-1, :3])
    )
    if task == "adjust_bottle" and target_eef_terminal_distance > 0.20:
        reasons.append(f"bottle_to_active_eef_terminal_m:{target_eef_terminal_distance}")
    if branch == "A0":
        for name, eef, gripper in (
            ("active", active_eef, active_gripper),
            ("inactive", inactive_eef, inactive_gripper),
        ):
            position = float(
                np.linalg.norm(eef[TPG_LOCAL:, :3] - eef[TPG_LOCAL, :3], axis=-1).max()
            )
            rotation = float(
                quat_geodesic(
                    eef[TPG_LOCAL:, 3:],
                    np.repeat(eef[TPG_LOCAL : TPG_LOCAL + 1, 3:], REFERENCE_FRAMES - TPG_LOCAL, axis=0),
                ).max()
            )
            drift = float(np.abs(gripper[TPG_LOCAL:] - gripper[TPG_LOCAL]).max())
            if position > 0.001:
                reasons.append(f"A0_{name}_eef_position_m:{position}")
            if rotation > 0.008726646259971648:
                reasons.append(f"A0_{name}_eef_rotation_rad:{rotation}")
            if drift > 0.01:
                reasons.append(f"A0_{name}_gripper_drift:{drift}")
        target_translation = float(
            np.linalg.norm(
                target_track[TPG_LOCAL:, :3] - target_track[TPG_LOCAL, :3], axis=-1
            ).max()
        )
        if target_translation > 0.002:
            reasons.append(f"A0_target_translation_m:{target_translation}")
    if task == "adjust_bottle" and branch != "A0":
        target_z = float(np.abs(target_track[TPG_LOCAL:, 2] - target_track[TPG_LOCAL, 2]).max())
        active_z = float(np.abs(active_eef[TPG_LOCAL:, 2] - active_eef[TPG_LOCAL, 2]).max())
        if target_z > 0.002:
            reasons.append(f"adjust_target_off_axis_z_m:{target_z}")
        if active_z > 0.001:
            reasons.append(f"adjust_eef_off_axis_z_m:{active_z}")
    if task == "stack_blocks_two":
        if branch == "A" and max_related_impulse <= 0.0:
            reasons.append("stack_A_missing_red_green_contact")
        if branch in ("A_prime", "A0") and max_related_impulse > 0.0:
            reasons.append(f"stack_{branch}_unexpected_red_green_contact")
        if branch == "A_prime":
            related_index = window.actor_names.index("green_block")
            green = window.actor_pose_wxyz[-1, related_index, :2]
            red = target_track[-1, :2]
            clearance = float(np.linalg.norm(red - green) - 0.05)
            if clearance < 0.005:
                reasons.append(f"stack_near_miss_clearance_m:{clearance}")
        else:
            clearance = None
    else:
        clearance = None
    if task == "move_can_pot" and branch != "A0":
        vector = target_track[-1, :2] - target_track[TPG_LOCAL, :2]
        transport = float(np.linalg.norm(vector))
        if transport < 0.04:
            reasons.append(f"move_transport_m:{transport}")
        reference_index = window.actor_names.index("pot")
        can_to_pot = (
            window.actor_pose_wxyz[TPG_LOCAL, reference_index, :2]
            - target_track[TPG_LOCAL, :2]
        )
        value = TASK_INPUTS[task][branch]
        angle = np.deg2rad(float(value["angle_degrees"]))
        rotation = np.asarray(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        expected = rotation @ can_to_pot
        direction_error = angle_degrees(vector, expected)
        if direction_error is None or direction_error > 30.0:
            reasons.append(f"move_direction_error_degrees:{direction_error}")
        if max_related_impulse > 0.0:
            reasons.append("move_unexpected_can_pot_contact")
    else:
        transport = None
        direction_error = None
    with h5py.File(reference_dir / "sidecar.hdf5", "r") as h5:
        intrinsic = h5["frames/camera/intrinsic_cv"][:]
        extrinsic = h5["frames/camera/extrinsic_cv"][:]
    projected = np.asarray(
        [project_pose(target_track[i], intrinsic[i], extrinsic[i]) for i in range(REFERENCE_FRAMES)]
    )
    centroid = np.asarray(
        [
            item["centroid_xy"] if item["centroid_xy"] is not None else [np.nan, np.nan]
            for item in per_frame_masks
        ],
        dtype=np.float64,
    )
    raw_vector = centroid[-1] - centroid[TPG_LOCAL]
    projected_vector = projected[-1] - projected[TPG_LOCAL]
    mask_projection_direction_error = angle_degrees(raw_vector, projected_vector)
    if branch != "A0" and (
        mask_projection_direction_error is None or mask_projection_direction_error > 30.0
    ):
        reasons.append(
            f"mask_projected_pose_direction_error_degrees:{mask_projection_direction_error}"
        )
    evidence = {
        "passed": not reasons,
        "reasons": reasons,
        "sidecar_validation": asdict(sidecar_validation),
        "normalisation": normalisation,
        "target_mask_metrics": per_frame_masks,
        "empty_mask_frames": empty_frames,
        "border_touch_frames": border_frames,
        "target_world_pose_wxyz": target_track.tolist(),
        "target_raw_centroid_xy": centroid.tolist(),
        "target_projected_centroid_xy": projected.tolist(),
        "mask_projected_pose_direction_error_degrees": mask_projection_direction_error,
        "target_eef_terminal_distance_m": target_eef_terminal_distance,
        "target_orientation_drift_rad_max": target_rotation,
        "active_eef_orientation_drift_rad_max": active_rotation,
        "active_gripper_drift_max": active_gripper_drift,
        "inactive_eef_position_drift_m_max": inactive_position,
        "inactive_eef_rotation_drift_rad_max": inactive_rotation,
        "inactive_gripper_drift_max": inactive_gripper_drift,
        "maximum_penetration_m": max_penetration,
        "maximum_target_active_gripper_impulse_norm": max_target_gripper_impulse,
        "maximum_target_related_actor_impulse_norm": max_related_impulse,
        "near_miss_clearance_m": clearance,
        "transport_m": transport,
        "direction_error_degrees": direction_error,
        "eef14_shape": list(window.eef14.shape),
        "eef14_dtype": str(window.eef14.dtype),
        "eef14_finite": bool(np.isfinite(window.eef14).all()),
        "rgb_state_offset": 0,
        "four_n_plus_one": len(window.eef14) % 4 == 1,
    }
    write_json(reference_dir / "gate.json", evidence)
    return evidence


def pair_gate(root: Path, task: str) -> Mapping[str, Any]:
    from bwm_smoke.stage3_reference import load_reference_window, validate_shared_history

    paths = {branch: root / "references" / task / branch for branch in ("A", "A_prime")}
    a = load_reference_window(paths["A"], tb_global=TPG_LOCAL, te_global=TE_LOCAL)
    ap = load_reference_window(paths["A_prime"], tb_global=TPG_LOCAL, te_global=TE_LOCAL)
    a0_placeholder = a
    history_hashes = validate_shared_history([a, ap, a0_placeholder])
    target = TASK_INPUTS[task]["target"]
    target_index = a.actor_names.index(target)
    a_track = a.actor_pose_wxyz[:, target_index]
    ap_track = ap.actor_pose_wxyz[:, target_index]
    a_ids = set(read_json(paths["A"] / "metadata.json")["related_actor_ids"][target])
    ap_ids = set(read_json(paths["A_prime"] / "metadata.json")["related_actor_ids"][target])
    a_centroids = np.asarray([mask_metrics(mask, a_ids)["centroid_xy"] for mask in a.actor_id_mask])
    ap_centroids = np.asarray([mask_metrics(mask, ap_ids)["centroid_xy"] for mask in ap.actor_id_mask])
    separation = float(np.linalg.norm(a_centroids[-1] - ap_centroids[-1]))
    threshold = float(TASK_INPUTS[task]["separation_px"])
    reasons = []
    if separation < threshold:
        reasons.append(f"terminal_raw_mask_separation_px:{separation}")
    a_vector = a_track[-1, :2] - a_track[TPG_LOCAL, :2]
    ap_vector = ap_track[-1, :2] - ap_track[TPG_LOCAL, :2]
    direction_separation = angle_degrees(a_vector, ap_vector)
    if task == "adjust_bottle":
        if float(np.linalg.norm(a_vector)) <= float(np.linalg.norm(ap_vector)):
            reasons.append("adjust_realised_A_not_larger_than_A_prime")
        if direction_separation is None or direction_separation > 30.0:
            reasons.append(f"adjust_branch_direction_mismatch:{direction_separation}")
    if task == "move_can_pot" and (
        direction_separation is None or direction_separation < 60.0
    ):
        reasons.append(f"move_direction_separation_degrees:{direction_separation}")
    result = {
        "passed": not reasons,
        "reasons": reasons,
        "history_rgb_sha256": list(history_hashes),
        "terminal_raw_mask_separation_px": separation,
        "required_terminal_separation_px": threshold,
        "realised_world_xy_direction_separation_degrees": direction_separation,
        "A_target_world_xy_displacement_m": a_vector.tolist(),
        "A_prime_target_world_xy_displacement_m": ap_vector.tolist(),
        "A_terminal_centroid_xy": a_centroids[-1].tolist(),
        "A_prime_terminal_centroid_xy": ap_centroids[-1].tolist(),
    }
    write_json(root / "references" / task / "pair_gate.json", result)
    return result


def checkpoint_restore_gate(
    raw_full_dir: Path,
    raw_suffix_dir: Path,
    boundary: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Mapping[str, Any]:
    tpg = int(boundary["t_pg_global"])
    tolerance = config["reproducibility_gate"]["common_prefix_terminal"]
    position_tolerance_m = float(tolerance["eef_translation_m_max"])
    rotation_tolerance_rad = float(tolerance["eef_rotation_rad_max"])
    strict_items: dict[str, Any] = {}
    eef: dict[str, Any] = {}
    reasons: list[str] = []
    with h5py.File(raw_full_dir / "sidecar.hdf5", "r") as full, h5py.File(
        raw_suffix_dir / "sidecar.hdf5", "r"
    ) as suffix:
        for name in (
            "frames/actors/pose_wxyz",
            "frames/eef/left_gripper",
            "frames/eef/right_gripper",
            "frames/camera/intrinsic_cv",
            "frames/camera/extrinsic_cv",
            "frames/camera/cam2world_gl",
        ):
            canonical = np.asarray(full[name][tpg])
            restored = np.asarray(suffix[name][0])
            finite = bool(np.isfinite(canonical).all() and np.isfinite(restored).all())
            byte_equal = bool(np.array_equal(canonical, restored))
            strict_items[name] = {
                "finite": finite,
                "byte_equal": byte_equal,
                "maximum_absolute_difference": (
                    float(np.max(np.abs(canonical - restored))) if finite else None
                ),
                "passed": bool(finite and byte_equal),
            }
            if not strict_items[name]["passed"]:
                reasons.append(f"checkpoint_restore_strict_mismatch:{name}")
        for arm in ("left", "right"):
            name = f"frames/eef/{arm}_pose_wxyz"
            canonical = np.asarray(full[name][tpg])
            restored = np.asarray(suffix[name][0])
            arm_gate = dict(
                frozen_eef_restore_comparator(
                    canonical,
                    restored,
                    position_tolerance_m=position_tolerance_m,
                    rotation_tolerance_rad=rotation_tolerance_rad,
                )
            )
            arm_gate["maximum_componentwise_absolute_difference"] = (
                float(np.max(np.abs(canonical - restored)))
                if np.isfinite(canonical).all() and np.isfinite(restored).all()
                else None
            )
            eef[arm] = arm_gate
            if not arm_gate["passed"]:
                reasons.append(f"checkpoint_restore_eef_tolerance_failed:{arm}")
        full_rgb = full["frames/rgb/head_camera"][tpg]
        suffix_rgb = suffix["frames/rgb/head_camera"][0]
        full_mask = full["frames/actor_id_mask/head_camera"][tpg]
        suffix_mask = suffix["frames/actor_id_mask/head_camera"][0]
        actor_mask_byte_equal = bool(np.array_equal(full_mask, suffix_mask))
        if not actor_mask_byte_equal:
            reasons.append("checkpoint_restore_actor_mask_not_byte_equal")
        rgb_evidence = {
            "byte_equal": bool(np.array_equal(full_rgb, suffix_rgb)),
            "canonical_sha256": array_sha256(full_rgb),
            "restored_sha256": array_sha256(suffix_rgb),
        }
        mask_evidence = {
            "byte_equal": actor_mask_byte_equal,
            "canonical_sha256": array_sha256(full_mask),
            "restored_sha256": array_sha256(suffix_mask),
            "passed": actor_mask_byte_equal,
        }
    checkpoint_path = raw_suffix_dir.parents[1] / "checkpoint" / "physx_boundary.pack"
    checkpoint_sha256 = sha256_file(checkpoint_path) if checkpoint_path.is_file() else None
    checkpoint_sha256_equal = bool(
        checkpoint_sha256 == boundary["physx_checkpoint_sha256"]
    )
    if not checkpoint_sha256_equal:
        reasons.append("checkpoint_restore_checkpoint_sha256_mismatch")
    # RGB ray-tracing samples may differ when a restored scene is rendered.
    # The final reference always copies canonical history bytes; preserve this
    # comparison as evidence but do not confuse render noise with physics state.
    return {
        "passed": not reasons,
        "reasons": reasons,
        "comparator_source": "configs/stage3_simulator.yaml:reproducibility_gate.common_prefix_terminal",
        "checkpoint": {
            "expected_sha256": boundary["physx_checkpoint_sha256"],
            "restored_sha256": checkpoint_sha256,
            "sha256_equal": checkpoint_sha256_equal,
            "passed": checkpoint_sha256_equal,
        },
        "eef": eef,
        "strict_items": strict_items,
        "actor_id_mask": mask_evidence,
        "rgb_rerender_informational_only": rgb_evidence,
    }


def execute_boundary_plan_only_child(args: argparse.Namespace) -> int:
    """Create one current task boundary and plan A/A-prime without execution."""

    project_root = args.project_root.resolve()
    robotwin_root = args.robotwin_root.resolve()
    sys.path.insert(0, str(project_root / "src"))
    from bwm_smoke.robotwin_sidecar_adapter import (
        RoboTwinSidecarAdapter,
        actor_source_ids,
        build_actor_id_map,
    )
    import bwm_smoke.stage3_execution as stage3

    task_name = args.task
    branch = args.branch
    if task_name not in ("stack_blocks_two", "move_can_pot"):
        raise ValueError("plan_only_task_must_be_stack_or_move")
    if branch != PLAN_ONLY_BRANCH:
        raise ValueError("plan_only_branch_identity_mismatch")
    task_root = args.artifact_root / "tasks" / task_name
    raw_dir = task_root / "raw" / PLAN_ONLY_BRANCH
    checkpoint_dir = task_root / "checkpoint"
    checkpoint_path = checkpoint_dir / "physx_boundary.pack"
    boundary_path = checkpoint_dir / "boundary.json"
    marker = (
        args.artifact_root
        / "executions"
        / f"{args.execution_index:02d}_{task_name}_{PLAN_ONLY_BRANCH}.json"
    )
    marker.parent.mkdir(parents=True, exist_ok=True)
    if marker.exists() or raw_dir.exists() or checkpoint_dir.exists():
        raise RuntimeError("one_shot_plan_only_output_already_exists")
    write_json(
        marker,
        initialise_launch_marker(
            execution_index=args.execution_index,
            task=task_name,
            branch=PLAN_ONLY_BRANCH,
        ),
    )
    task_obj = None
    adapter = None
    started = time.monotonic()
    result: dict[str, Any] = {
        "task": task_name,
        "branch": PLAN_ONLY_BRANCH,
        "seed": SEED,
        "execution_index": args.execution_index,
        "protocol": PROTOCOL_V21_PLAN_ONLY,
        "started_at_utc": utc_now(),
        "intervention_execution_authorised": False,
    }
    try:
        config = yaml.safe_load((project_root / "configs/stage3_simulator.yaml").read_text())
        paths = input_paths(project_root, task_name)
        task_obj, _ = stage3._load_robotwin_task(robotwin_root, task_name, SEED, config)
        related = stage3._related_actors(task_obj, task_name)
        active_arm_obj = stage3._arm_tag(task_obj, task_name)
        active_arm = str(active_arm_obj)
        robot_identity = stage3._robot_body_identity(task_obj.robot)
        meta = {
            "task": task_name,
            "branch": PLAN_ONLY_BRANCH,
            "seed": SEED,
            "active_arm": active_arm,
            "active_gripper_body_names": active_gripper_names(task_obj, active_arm),
            "related_actor_ids": {
                name: list(actor_source_ids(source)) for name, source in related.items()
            },
            "related_actor_scene_names": {
                name: source.get_name() for name, source in related.items()
            },
            "robot_gripper_body_names": list(task_obj.robot.gripper_name),
            "robot_body_names": robot_identity["names"],
            "robot_body_actor_ids": robot_identity["actor_ids"],
            "protocol": PROTOCOL_V21_PLAN_ONLY,
            "intervention": {
                "variable": TASK_INPUTS[task_name]["intervention"],
                "A": TASK_INPUTS[task_name]["A"],
                "A_prime": TASK_INPUTS[task_name]["A_prime"],
                "executed": False,
            },
            "input_hashes": verify_inputs(project_root),
        }
        raw_dir.parent.mkdir(parents=True, exist_ok=True)
        adapter = RoboTwinSidecarAdapter(
            task_obj,
            raw_dir,
            related_actor_sources=related,
            metadata=meta,
            physics_hz=PHYSICS_HZ,
            sample_hz=SAMPLE_HZ,
            compression_level=int(config["logging"]["hdf5_compression_level"]),
        )
        task_obj.take_dense_action = adapter.take_dense_action
        adapter.replay_command_log(paths["canonical_commands"])
        adapter.replay_command_log(paths["continuation"])
        source_meta = read_json(paths["source_a_metadata"])
        interval = source_meta["post_tb_shared_grasp_and_lift"]
        adapter.replay_command_log(
            paths["source_a_commands"],
            minimum_physics_step=int(interval["first_physics_step"]),
            maximum_physics_step=int(interval["last_physics_step"]),
        )
        settling = collect_task_specific_settling_evidence(
            adapter,
            raw_dir=raw_dir,
            task_name=task_name,
            output_path=raw_dir / "v21_task_specific_settling_evidence.json",
        )
        stabilisation = prepare_common_inactive_stabilisation(
            task_obj,
            task_name=task_name,
            active_arm_obj=active_arm_obj,
            project_root=project_root,
            output_path=raw_dir / "v2_common_inactive_stabilisation.json",
            task_specific_settling_evidence=settling,
        )
        history_start = int(adapter.clock.next_frame_index)
        tpg_global = history_start + HISTORY_FRAMES - 1
        held = adapter.freeze_low_level_state()
        adapter.hold_until_frame(
            held,
            tpg_global,
            gripper_hold_mode="preserve_drive_target",
        )
        flush_adapter(adapter)
        boundary_gate = history_boundary_gate(
            raw_dir,
            meta,
            TASK_INPUTS[task_name]["target"],
            history_start,
            tpg_global,
            held,
        )
        result["boundary_gate"] = boundary_gate
        if not boundary_gate["passed"]:
            result.update(
                status="boundary_failed",
                completed_at_utc=utc_now(),
                runtime_seconds=time.monotonic() - started,
            )
            adapter.writer.metadata.update(result)
            adapter.finalize(
                status="boundary_failed",
                reason=";".join(boundary_gate["reasons"]),
            )
            write_json(raw_dir / "run_result.json", result)
            marker_value = read_json(marker)
            marker_value.update(
                completed_at_utc=utc_now(),
                exit_status=20,
                runtime_seconds=result["runtime_seconds"],
                stop_classification="shared_postgrasp_boundary_failed",
            )
            write_json(marker, marker_value)
            return 20
        checkpoint_dir.mkdir(parents=True, exist_ok=False)
        checkpoint_path.write_bytes(task_obj.scene.get_physx_system().pack())
        boundary = {
            **boundary_gate,
            "task": task_name,
            "seed": SEED,
            "active_arm": active_arm,
            "active_gripper_body_names": meta["active_gripper_body_names"],
            "held_low_level_state": held_to_json(held),
            "physx_checkpoint_sha256": sha256_file(checkpoint_path),
            "physx_checkpoint_size_bytes": checkpoint_path.stat().st_size,
            "actor_id_map_sha256": sha256_file(raw_dir / "actor_id_map.json"),
            "canonical_command_prefix_sha256": sha256_file(paths["canonical_commands"]),
            "canonical_continuation_sha256": sha256_file(paths["continuation"]),
            "shared_grasp_command_source_sha256": sha256_file(paths["source_a_commands"]),
            "shared_grasp_command_interval": interval,
            "task_specific_settling_evidence": settling,
            "task_specific_settling_evidence_sha256": sha256_file(
                raw_dir / "v21_task_specific_settling_evidence.json"
            ),
            "v2_common_inactive_stabilisation": stabilisation,
            "v2_common_inactive_stabilisation_sha256": sha256_file(
                raw_dir / "v2_common_inactive_stabilisation.json"
            ),
        }
        write_json(boundary_path, boundary)
        marker_value = read_json(marker)
        marker_value["boundary_checkpoint_sha256"] = boundary["physx_checkpoint_sha256"]
        write_json(marker, marker_value)

        deltas = {
            branch_name: branch_planar_delta(task_obj, task_name, branch_name)
            for branch_name in ("A", "A_prime")
        }
        conditioning: dict[str, Any] = {}
        for branch_name, delta in {
            **deltas,
            "A0": np.zeros(2, dtype=np.float64),
        }.items():
            branch_gate_record = exact_history_eef14_preflight(
                raw_dir=raw_dir,
                history_start=history_start,
                tpg=tpg_global,
                checkpoint_sha256=boundary["physx_checkpoint_sha256"],
                project_root=project_root,
                task_name=task_name,
                active_arm=active_arm,
                branch_delta_xy_m=delta,
                task_specific_guard_record=settling["guard"],
            )
            conditioning[branch_name] = branch_gate_record
            write_json(
                raw_dir / f"v21_preintervention_conditioning_{branch_name}.json",
                branch_gate_record,
            )
        projection = planned_target_projection_gate(
            task_obj,
            task_name,
            branch_deltas=deltas,
            boundary_gate=boundary_gate,
        )
        write_json(raw_dir / "v21_planned_projection_gate.json", projection)
        a0_hold_contract = {
            "passed": bool(conditioning["A0"]["passed"]),
            "protocol": PROTOCOL_V21,
            "command_emitted": False,
            "held_low_level_state": held_to_json(held),
            "movement_hold_physics_steps": v21_temporal_contract().movement_physics_steps,
            "terminal_hold_physics_steps": v21_temporal_contract().terminal_hold_physics_steps,
            "planned_eef14_sha256": conditioning["A0"]["planned_contract_eef14_sha256"],
        }
        write_json(raw_dir / "v21_A0_hold_contract.json", a0_hold_contract)

        flush_adapter(adapter)
        commands_before_planning = sha256_file(raw_dir / "commands.jsonl")
        command_rows_before_planning = len(load_lines(raw_dir / "commands.jsonl"))
        planner_results: dict[str, Any] = {}
        state_invariance_passed = True
        for branch_name in ("A", "A_prime"):
            if not conditioning[branch_name]["passed"]:
                planner_results[branch_name] = {
                    "planner_attempted": False,
                    "reason": "conditioning_gate_failed_before_planner",
                    "conditioning_gate": conditioning[branch_name],
                }
                continue
            before = capture_planner_simulator_state(task_obj, adapter)
            plan_path = raw_dir / f"v21_fixed_time_cartesian_plan_{branch_name}.json"
            try:
                plan_gate = execute_intervention_v21(
                    task_obj,
                    task_name,
                    active_arm_obj,
                    branch_name,
                    plan_path=plan_path,
                    requested_delta_xy_m=deltas[branch_name],
                    emit_intervention_command=False,
                    planner_attempt_callback=lambda b=branch_name: record_planner_attempt(
                        marker, branch=b
                    ),
                    raise_on_gate_failure=False,
                )
                planner_error = None
            except BaseException as error:
                plan_gate = read_json(plan_path) if plan_path.is_file() else {}
                planner_error = f"{type(error).__name__}:{error}"
            after = capture_planner_simulator_state(task_obj, adapter)
            unchanged = compare_planner_simulator_state(before, after)
            write_json(
                raw_dir / f"v21_planner_state_invariance_{branch_name}.json",
                unchanged,
            )
            planner_results[branch_name] = {
                "planner_attempted": True,
                "planner_error": planner_error,
                "plan_gate": plan_gate,
                "state_invariance": unchanged,
            }
            if not unchanged["passed"]:
                state_invariance_passed = False
                break

        flush_adapter(adapter)
        commands_after_planning = sha256_file(raw_dir / "commands.jsonl")
        command_rows_after_planning = len(load_lines(raw_dir / "commands.jsonl"))
        marker_value = read_json(marker)
        no_command_gate = {
            "passed": bool(
                commands_before_planning == commands_after_planning
                and command_rows_before_planning == command_rows_after_planning
                and not marker_value.get("intervention_command_emitted", False)
                and not marker_value.get("scientific_launch", False)
            ),
            "commands_sha256_before": commands_before_planning,
            "commands_sha256_after": commands_after_planning,
            "command_rows_before": command_rows_before_planning,
            "command_rows_after": command_rows_after_planning,
            "intervention_command_emitted": bool(
                marker_value.get("intervention_command_emitted", False)
            ),
            "scientific_launch": bool(marker_value.get("scientific_launch", False)),
        }
        write_json(raw_dir / "v21_no_intervention_command_gate.json", no_command_gate)
        if not no_command_gate["passed"]:
            result.update(
                status="forbidden_intervention_command_detected",
                planner_results=planner_results,
                completed_at_utc=utc_now(),
                runtime_seconds=time.monotonic() - started,
            )
            adapter.writer.metadata.update(result)
            adapter.finalize(
                status="forbidden_intervention_command_detected",
                reason="plan_only_command_ledger_changed",
            )
            write_json(raw_dir / "run_result.json", result)
            marker_value = read_json(marker)
            marker_value.update(
                completed_at_utc=utc_now(),
                exit_status=24,
                runtime_seconds=result["runtime_seconds"],
                stop_classification="forbidden_intervention_command_detected",
            )
            write_json(marker, marker_value)
            return 24

        result.update(
            status=(
                "plan_only_complete"
                if state_invariance_passed
                else "planner_state_invariance_failed"
            ),
            history_start_global=history_start,
            t_pg_global=tpg_global,
            task_specific_settling_evidence=settling,
            common_inactive_stabilisation=stabilisation,
            conditioning_gates=conditioning,
            planned_projection_gate=projection,
            A0_hold_contract=a0_hold_contract,
            planner_results=planner_results,
            planner_state_invariance_passed=state_invariance_passed,
            no_intervention_command_gate=no_command_gate,
            completed_at_utc=utc_now(),
            runtime_seconds=time.monotonic() - started,
        )
        adapter.writer.metadata.update(result)
        adapter.finalize(status=result["status"], reason=result["status"])
        write_json(raw_dir / "run_result.json", result)
        marker_value = read_json(marker)
        marker_value.update(
            completed_at_utc=utc_now(),
            exit_status=(0 if state_invariance_passed else 23),
            runtime_seconds=result["runtime_seconds"],
            stop_classification=result["status"],
        )
        write_json(marker, marker_value)
        return 0 if state_invariance_passed else 23
    except BaseException as error:
        result.update(
            status="exception",
            error=f"{type(error).__name__}:{error}",
            traceback=traceback.format_exc(),
            completed_at_utc=utc_now(),
            runtime_seconds=time.monotonic() - started,
        )
        if adapter is not None:
            try:
                adapter.writer.metadata.update(result)
                adapter.finalize(status="exception", reason=result["error"])
            except BaseException as finalize_error:
                result["finalize_error"] = f"{type(finalize_error).__name__}:{finalize_error}"
        else:
            raw_dir.mkdir(parents=True, exist_ok=True)
        write_json(raw_dir / "failure.json", result)
        marker_value = read_json(marker)
        marker_value.update(
            completed_at_utc=utc_now(),
            exit_status=2,
            error=result["error"],
            runtime_seconds=result["runtime_seconds"],
        )
        write_json(marker, marker_value)
        return 2
    finally:
        if task_obj is not None:
            try:
                task_obj.close_env()
            except BaseException:
                pass


def execute_child(args: argparse.Namespace) -> int:
    if getattr(args, "boundary_plan_only", False):
        return execute_boundary_plan_only_child(args)
    project_root = args.project_root.resolve()
    robotwin_root = args.robotwin_root.resolve()
    sys.path.insert(0, str(project_root / "src"))
    from bwm_smoke.robotwin_sidecar_adapter import (
        RoboTwinSidecarAdapter,
        actor_source_ids,
        build_actor_id_map,
    )
    import bwm_smoke.stage3_execution as stage3

    task_name = args.task
    branch = args.branch
    task_root = args.artifact_root / "tasks" / task_name
    raw_dir = task_root / "raw" / branch
    recovered_canonical_dir = task_root / "canonical_raw"
    canonical_raw_dir = (
        recovered_canonical_dir
        if recovered_canonical_dir.is_dir()
        else task_root / "raw" / "A"
    )
    bootstrap_canonical_in_A = branch == "A" and not recovered_canonical_dir.is_dir()
    final_dir = args.artifact_root / "references" / task_name / branch
    checkpoint_dir = task_root / "checkpoint"
    checkpoint_path = checkpoint_dir / "physx_boundary.pack"
    boundary_path = checkpoint_dir / "boundary.json"
    marker = args.artifact_root / "executions" / f"{args.execution_index:02d}_{task_name}_{branch}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    if marker.exists() or raw_dir.exists() or final_dir.exists():
        raise RuntimeError("one_shot_output_or_execution_marker_already_exists")
    write_json(
        marker,
        initialise_launch_marker(
            execution_index=args.execution_index,
            task=task_name,
            branch=branch,
        ),
    )
    task_obj = None
    adapter = None
    started = time.monotonic()
    result: dict[str, Any] = {
        "task": task_name,
        "branch": branch,
        "seed": SEED,
        "execution_index": args.execution_index,
        "started_at_utc": utc_now(),
    }
    try:
        config = yaml.safe_load((project_root / "configs/stage3_simulator.yaml").read_text())
        paths = input_paths(project_root, task_name)
        task_obj, _ = stage3._load_robotwin_task(robotwin_root, task_name, SEED, config)
        related = stage3._related_actors(task_obj, task_name)
        active_arm_obj = stage3._arm_tag(task_obj, task_name)
        active_arm = str(active_arm_obj)
        robot_identity = stage3._robot_body_identity(task_obj.robot)
        meta = {
            "task": task_name,
            "branch": branch,
            "seed": SEED,
            "active_arm": active_arm,
            "active_gripper_body_names": active_gripper_names(task_obj, active_arm),
            "related_actor_ids": {
                name: list(actor_source_ids(source)) for name, source in related.items()
            },
            "related_actor_scene_names": {
                name: source.get_name() for name, source in related.items()
            },
            "robot_gripper_body_names": list(task_obj.robot.gripper_name),
            "robot_body_names": robot_identity["names"],
            "robot_body_actor_ids": robot_identity["actor_ids"],
            "protocol": PROTOCOL_V21,
            "intervention": {
                "variable": TASK_INPUTS[task_name]["intervention"],
                "branch_value": None if branch == "A0" else TASK_INPUTS[task_name][branch],
            },
            "input_hashes": verify_inputs(project_root),
        }
        if bootstrap_canonical_in_A:
            raw_dir.parent.mkdir(parents=True, exist_ok=True)
            adapter = RoboTwinSidecarAdapter(
                task_obj,
                raw_dir,
                related_actor_sources=related,
                metadata=meta,
                physics_hz=PHYSICS_HZ,
                sample_hz=SAMPLE_HZ,
                compression_level=int(config["logging"]["hdf5_compression_level"]),
            )
            task_obj.take_dense_action = adapter.take_dense_action
            adapter.replay_command_log(paths["canonical_commands"])
            adapter.replay_command_log(paths["continuation"])
            source_meta = read_json(paths["source_a_metadata"])
            interval = source_meta["post_tb_shared_grasp_and_lift"]
            adapter.replay_command_log(
                paths["source_a_commands"],
                minimum_physics_step=int(interval["first_physics_step"]),
                maximum_physics_step=int(interval["last_physics_step"]),
            )
            stabilisation = prepare_common_inactive_stabilisation(
                task_obj,
                task_name=task_name,
                active_arm_obj=active_arm_obj,
                project_root=project_root,
                output_path=raw_dir / "v2_common_inactive_stabilisation.json",
            )
            history_start = adapter.clock.next_frame_index
            tpg_global = history_start + HISTORY_FRAMES - 1
            held = adapter.freeze_low_level_state()
            adapter.hold_until_frame(held, tpg_global, gripper_hold_mode="preserve_drive_target")
            flush_adapter(adapter)
            boundary_gate = history_boundary_gate(
                raw_dir, meta, TASK_INPUTS[task_name]["target"], history_start, tpg_global, held
            )
            result["boundary_gate"] = boundary_gate
            if not boundary_gate["passed"]:
                result.update(status="boundary_failed", runtime_seconds=time.monotonic() - started)
                adapter.writer.metadata.update(result)
                adapter.finalize(status="boundary_failed", reason=";".join(boundary_gate["reasons"]))
                write_json(raw_dir / "run_result.json", result)
                marker_value = read_json(marker)
                marker_value.update(
                    completed_at_utc=utc_now(), exit_status=20,
                    runtime_seconds=result["runtime_seconds"],
                    stop_classification="shared_postgrasp_boundary_failed",
                )
                write_json(marker, marker_value)
                return 20
            checkpoint_dir.mkdir(parents=True, exist_ok=False)
            checkpoint_bytes = task_obj.scene.get_physx_system().pack()
            checkpoint_path.write_bytes(checkpoint_bytes)
            boundary = {
                **boundary_gate,
                "task": task_name,
                "seed": SEED,
                "active_arm": active_arm,
                "active_gripper_body_names": meta["active_gripper_body_names"],
                "held_low_level_state": held_to_json(held),
                "physx_checkpoint_sha256": sha256_file(checkpoint_path),
                "physx_checkpoint_size_bytes": checkpoint_path.stat().st_size,
                "actor_id_map_sha256": sha256_file(raw_dir / "actor_id_map.json"),
                "canonical_command_prefix_sha256": sha256_file(paths["canonical_commands"]),
                "canonical_continuation_sha256": sha256_file(paths["continuation"]),
                "shared_grasp_command_source_sha256": sha256_file(paths["source_a_commands"]),
                "shared_grasp_command_interval": interval,
                "v2_common_inactive_stabilisation": stabilisation,
                "v2_common_inactive_stabilisation_sha256": sha256_file(
                    raw_dir / "v2_common_inactive_stabilisation.json"
                ),
            }
            write_json(boundary_path, boundary)
            delta_xy = branch_planar_delta(task_obj, task_name, branch)
            conditioning_preflight = exact_history_eef14_preflight(
                raw_dir=raw_dir,
                history_start=history_start,
                tpg=tpg_global,
                checkpoint_sha256=boundary["physx_checkpoint_sha256"],
                project_root=project_root,
                task_name=task_name,
                active_arm=active_arm,
                branch_delta_xy_m=delta_xy,
            )
            write_json(
                raw_dir / "v21_preintervention_conditioning_gate.json",
                conditioning_preflight,
            )
            result["v21_preintervention_conditioning_gate"] = conditioning_preflight
            if not conditioning_preflight["passed"]:
                result.update(
                    status="v21_preintervention_conditioning_failed",
                    runtime_seconds=time.monotonic() - started,
                )
                adapter.writer.metadata.update(result)
                adapter.finalize(
                    status="v21_preintervention_conditioning_failed",
                    reason=";".join(
                        conditioning_preflight["normalisation_margin_gate"]["reasons"]
                    ),
                )
                write_json(raw_dir / "run_result.json", result)
                marker_value = read_json(marker)
                marker_value.update(
                    completed_at_utc=utc_now(),
                    exit_status=22,
                    runtime_seconds=result["runtime_seconds"],
                    stop_classification="v21_preintervention_conditioning_failed",
                )
                write_json(marker, marker_value)
                return 22
            marker_value = read_json(marker)
            marker_value.update(
                boundary_checkpoint_sha256=boundary["physx_checkpoint_sha256"],
            )
            write_json(marker, marker_value)
            waypoint_plan = execute_intervention_v21(
                task_obj,
                task_name,
                active_arm_obj,
                branch,
                plan_path=raw_dir / "v21_fixed_time_cartesian_plan.json",
                requested_delta_xy_m=delta_xy,
                planner_attempt_callback=lambda: record_planner_attempt(
                    marker, branch=branch
                ),
                intervention_command_callback=lambda: record_intervention_command_emitted(
                    marker, branch=branch
                ),
            )
            flush_adapter(adapter)
            last_command = load_lines(raw_dir / "commands.jsonl")[-1]
            end_global = tpg_global + FUTURE_FRAMES
            movement_complete_global = (
                tpg_global
                + V21_MOVEMENT_COMPLETE_LOCAL_FRAME
                - TPG_LOCAL
            )
            if adapter.latest_frame_index != movement_complete_global:
                raise RuntimeError(
                    "v21_movement_completion_frame_mismatch:"
                    f"{adapter.latest_frame_index}!={movement_complete_global}"
                )
            terminal_hold = continue_terminal_hold_without_reanchor(
                adapter,
                last_command,
                active_arm=active_arm,
                target_frame_index=end_global,
            )
            terminal_hold = {**terminal_hold, "protocol": PROTOCOL_V21}
            write_json(raw_dir / "v21_terminal_hold_provenance.json", terminal_hold)
            result.update(
                status="raw_complete",
                t_pg_global=tpg_global,
                t_e_global=end_global,
                v21_fixed_time_cartesian_plan=waypoint_plan,
                v21_terminal_hold_provenance=terminal_hold,
                runtime_seconds=time.monotonic() - started,
            )
            adapter.writer.metadata.update(result)
            adapter.finalize(status="raw_complete", reason="raw_A_and_boundary_complete")
            build_reference(
                final_dir=final_dir,
                task=task_name,
                branch=branch,
                raw_full_dir=raw_dir,
                raw_branch_dir=raw_dir,
                boundary=boundary,
                checkpoint_path=checkpoint_path,
            )
        else:
            if not checkpoint_path.is_file() or not boundary_path.is_file():
                raise RuntimeError("canonical_boundary_checkpoint_missing")
            boundary = read_json(boundary_path)
            if boundary["physx_checkpoint_sha256"] != sha256_file(checkpoint_path):
                raise RuntimeError("canonical_boundary_checkpoint_hash_mismatch")
            canonical_actor_map = read_json(canonical_raw_dir / "actor_id_map.json")
            if build_actor_id_map(task_obj.scene) != canonical_actor_map:
                raise RuntimeError("checkpoint_scene_actor_map_mismatch")
            task_obj.scene.get_physx_system().unpack(checkpoint_path.read_bytes())
            held = held_from_json(boundary["held_low_level_state"])
            zeros_left = np.zeros_like(held.left_arm_position)
            zeros_right = np.zeros_like(held.right_arm_position)
            task_obj.robot.set_arm_joints(held.left_arm_position, zeros_left, "left")
            task_obj.robot.set_arm_joints(held.right_arm_position, zeros_right, "right")
            task_obj.robot.set_gripper(held.left_gripper_drive_target, "left", 0.0)
            task_obj.robot.set_gripper(held.right_gripper_drive_target, "right", 0.0)
            raw_dir.parent.mkdir(parents=True, exist_ok=True)
            adapter = RoboTwinSidecarAdapter(
                task_obj,
                raw_dir,
                related_actor_sources=related,
                metadata=meta,
                physics_hz=PHYSICS_HZ,
                sample_hz=SAMPLE_HZ,
                compression_level=int(config["logging"]["hdf5_compression_level"]),
            )
            task_obj.take_dense_action = adapter.take_dense_action
            flush_adapter(adapter)
            restore = checkpoint_restore_gate(
                canonical_raw_dir, raw_dir, boundary, config
            )
            write_json(raw_dir / "checkpoint_restore_gate.json", restore)
            result["checkpoint_restore_gate"] = restore
            if not restore["passed"]:
                result.update(status="checkpoint_restore_failed", runtime_seconds=time.monotonic() - started)
                adapter.writer.metadata.update(result)
                adapter.finalize(
                    status="checkpoint_restore_failed", reason=";".join(restore["reasons"])
                )
                write_json(raw_dir / "run_result.json", result)
                marker_value = read_json(marker)
                marker_value.update(
                    completed_at_utc=utc_now(), exit_status=21,
                    runtime_seconds=result["runtime_seconds"],
                    stop_classification="checkpoint_restore_failed",
                )
                write_json(marker, marker_value)
                return 21
            delta_xy = branch_planar_delta(task_obj, task_name, branch)
            conditioning_preflight = exact_history_eef14_preflight(
                raw_dir=canonical_raw_dir,
                history_start=int(boundary["history_start_global"]),
                tpg=int(boundary["t_pg_global"]),
                checkpoint_sha256=boundary["physx_checkpoint_sha256"],
                project_root=project_root,
                task_name=task_name,
                active_arm=active_arm,
                branch_delta_xy_m=delta_xy,
            )
            write_json(
                raw_dir / "v21_preintervention_conditioning_gate.json",
                conditioning_preflight,
            )
            result["v21_preintervention_conditioning_gate"] = conditioning_preflight
            if not conditioning_preflight["passed"]:
                result.update(
                    status="v21_preintervention_conditioning_failed",
                    runtime_seconds=time.monotonic() - started,
                )
                adapter.writer.metadata.update(result)
                adapter.finalize(
                    status="v21_preintervention_conditioning_failed",
                    reason=";".join(
                        conditioning_preflight["normalisation_margin_gate"]["reasons"]
                    ),
                )
                write_json(raw_dir / "run_result.json", result)
                marker_value = read_json(marker)
                marker_value.update(
                    completed_at_utc=utc_now(),
                    exit_status=22,
                    runtime_seconds=result["runtime_seconds"],
                    stop_classification="v21_preintervention_conditioning_failed",
                )
                write_json(marker, marker_value)
                return 22
            marker_value = read_json(marker)
            marker_value.update(
                boundary_checkpoint_sha256=boundary["physx_checkpoint_sha256"],
            )
            write_json(marker, marker_value)
            waypoint_plan = execute_intervention_v21(
                task_obj,
                task_name,
                active_arm_obj,
                branch,
                plan_path=raw_dir / "v21_fixed_time_cartesian_plan.json",
                requested_delta_xy_m=delta_xy,
                planner_attempt_callback=lambda: record_planner_attempt(
                    marker, branch=branch
                ),
                intervention_command_callback=lambda: record_intervention_command_emitted(
                    marker, branch=branch
                ),
            )
            flush_adapter(adapter)
            if branch == "A0":
                boundary_step = physics_step_for_frame(int(boundary["t_pg_global"]))
                boundary_commands = [
                    row
                    for row in load_lines(canonical_raw_dir / "commands.jsonl")
                    if int(row["physics_step"]) <= boundary_step
                ]
                if not boundary_commands:
                    raise RuntimeError("A0_boundary_command_target_missing")
                last_command = boundary_commands[-1]
                terminal_active_arm = None
            else:
                suffix_commands = load_lines(raw_dir / "commands.jsonl")
                if not suffix_commands:
                    raise RuntimeError("intervention_command_log_empty")
                last_command = suffix_commands[-1]
                terminal_active_arm = active_arm
            movement_complete_suffix = (
                V21_MOVEMENT_COMPLETE_LOCAL_FRAME - TPG_LOCAL
            )
            if branch == "A0":
                a0_movement_hold = continue_terminal_hold_without_reanchor(
                    adapter,
                    last_command,
                    active_arm=None,
                    target_frame_index=movement_complete_suffix,
                )
                a0_movement_hold = {
                    **a0_movement_hold,
                    "protocol": PROTOCOL_V21,
                    "phase": "shared_clock_movement_interval_A0_hold",
                }
                write_json(
                    raw_dir / "v21_A0_movement_hold_provenance.json",
                    a0_movement_hold,
                )
            if adapter.latest_frame_index != movement_complete_suffix:
                raise RuntimeError(
                    "v21_suffix_movement_completion_frame_mismatch:"
                    f"{adapter.latest_frame_index}!={movement_complete_suffix}"
                )
            terminal_hold = continue_terminal_hold_without_reanchor(
                adapter,
                last_command,
                active_arm=terminal_active_arm,
                target_frame_index=FUTURE_FRAMES,
            )
            terminal_hold = {**terminal_hold, "protocol": PROTOCOL_V21}
            write_json(raw_dir / "v21_terminal_hold_provenance.json", terminal_hold)
            result.update(
                status="raw_complete",
                t_pg_global=0,
                t_e_global=FUTURE_FRAMES,
                v21_fixed_time_cartesian_plan=waypoint_plan,
                v21_terminal_hold_provenance=terminal_hold,
                runtime_seconds=time.monotonic() - started,
            )
            adapter.writer.metadata.update(result)
            adapter.finalize(status="raw_complete", reason="raw_checkpoint_suffix_complete")
            build_reference(
                final_dir=final_dir,
                task=task_name,
                branch=branch,
                raw_full_dir=canonical_raw_dir,
                raw_branch_dir=raw_dir,
                boundary=boundary,
                checkpoint_path=checkpoint_path,
            )
        gate = branch_gate(final_dir, task_name, branch)
        result["branch_gate"] = gate
        result["status"] = "passed" if gate["passed"] else "branch_gate_failed"
        result["completed_at_utc"] = utc_now()
        result["runtime_seconds"] = time.monotonic() - started
        write_json(final_dir / "run_result.json", result)
        marker_value = read_json(marker)
        marker_value.update(
            completed_at_utc=utc_now(), exit_status=(0 if gate["passed"] else 30),
            branch_gate_passed=gate["passed"], runtime_seconds=result["runtime_seconds"]
        )
        write_json(marker, marker_value)
        return 0 if gate["passed"] else 30
    except BaseException as error:
        result.update(
            status="exception",
            error=f"{type(error).__name__}:{error}",
            traceback=traceback.format_exc(),
            completed_at_utc=utc_now(),
            runtime_seconds=time.monotonic() - started,
        )
        if adapter is not None:
            try:
                adapter.writer.metadata.update(result)
                adapter.finalize(status="exception", reason=result["error"])
            except BaseException as finalize_error:
                result["finalize_error"] = f"{type(finalize_error).__name__}:{finalize_error}"
        else:
            raw_dir.mkdir(parents=True, exist_ok=True)
        write_json(raw_dir / "failure.json", result)
        marker_value = read_json(marker)
        marker_value.update(
            completed_at_utc=utc_now(), exit_status=2,
            error=result["error"], runtime_seconds=result["runtime_seconds"]
        )
        write_json(marker, marker_value)
        return 2
    finally:
        if task_obj is not None:
            try:
                task_obj.close_env()
            except BaseException:
                pass


def gpu_sampler(stop: threading.Event, output: list[Mapping[str, Any]]) -> None:
    while not stop.is_set():
        try:
            line = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
            timestamp, used, total, util = [item.strip() for item in line.split(",")]
            output.append(
                {
                    "timestamp": timestamp,
                    "memory_used_mib": int(used),
                    "memory_total_mib": int(total),
                    "gpu_util_percent": int(util),
                }
            )
        except BaseException as error:
            output.append({"timestamp_utc": utc_now(), "error": str(error)})
        stop.wait(1.0)


def run_child_process(args: argparse.Namespace, task: str, branch: str, index: int) -> Mapping[str, Any]:
    process_dir = args.artifact_root / "processes" / f"{index:02d}_{task}_{branch}"
    process_dir.mkdir(parents=True, exist_ok=False)
    command = [
        str(args.python),
        str(Path(__file__).resolve()),
        "child",
        "--project-root", str(args.project_root),
        "--robotwin-root", str(args.robotwin_root),
        "--artifact-root", str(args.artifact_root),
        "--task", task,
        "--branch", branch,
        "--execution-index", str(index),
    ]
    if getattr(args, "boundary_plan_only_stack_move_v21", False):
        command.append("--boundary-plan-only")
    write_json(process_dir / "command.json", command)
    samples: list[Mapping[str, Any]] = []
    stop = threading.Event()
    thread = threading.Thread(target=gpu_sampler, args=(stop, samples), daemon=True)
    started = time.monotonic()
    started_utc = utc_now()
    timed_out = False
    thread.start()
    env = os.environ.copy()
    config = yaml.safe_load((args.project_root / "configs/stage3_simulator.yaml").read_text())
    env.update({str(key): str(value) for key, value in config["runtime_environment"]["child_process"].items()})
    try:
        with (process_dir / "stdout.log").open("w") as stdout, (
            process_dir / "stderr.log"
        ).open("w") as stderr:
            try:
                completed = subprocess.run(
                    command,
                    cwd=args.robotwin_root,
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=600,
                    check=False,
                )
                exit_code = int(completed.returncode)
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_code = 124
    finally:
        stop.set()
        thread.join(timeout=5)
    valid_samples = [item for item in samples if "memory_used_mib" in item]
    result = {
        "task": task,
        "branch": branch,
        "execution_index": index,
        "command": command,
        "started_at_utc": started_utc,
        "completed_at_utc": utc_now(),
        "runtime_seconds": time.monotonic() - started,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "peak_gpu_memory_used_mib": max(
            (item["memory_used_mib"] for item in valid_samples), default=None
        ),
        "peak_gpu_util_percent": max(
            (item["gpu_util_percent"] for item in valid_samples), default=None
        ),
    }
    marker_path = (
        args.artifact_root / "executions" / f"{index:02d}_{task}_{branch}.json"
    )
    marker = read_json(marker_path) if marker_path.is_file() else {}
    result["execution_marker"] = str(marker_path)
    result["execution_marker_sha256"] = (
        sha256_file(marker_path) if marker_path.is_file() else None
    )
    result["planner_attempted"] = list(marker.get("planner_attempted", []))
    result["intervention_command_emitted"] = bool(
        marker.get("intervention_command_emitted", False)
    )
    result["scientific_launch"] = bool(
        marker.get("scientific_launch", False)
        and marker.get("intervention_command_emitted", False)
    )
    # Compatibility field for old readers.  New accounting is grounded in an
    # emitted command, not in entry to the planning function.
    result["intervention_started"] = result["intervention_command_emitted"]
    result["launch_classification"] = (
        "scientific_branch_launch"
        if result["scientific_launch"]
        else (
            "engineering_planner_only_launch"
            if result["planner_attempted"]
            else "engineering_launch_before_planner"
        )
    )
    write_json(process_dir / "gpu_samples.json", samples)
    write_json(process_dir / "process.json", result)
    return result


def final_manifest(args: argparse.Namespace, processes: list[Mapping[str, Any]]) -> Mapping[str, Any]:
    references = []
    task_gates = {}
    for task in TASKS:
        task_gate: dict[str, Any] = {"branches": {}}
        for branch in BRANCHES:
            reference = args.artifact_root / "references" / task / branch
            if not reference.is_dir():
                task_gate["branches"][branch] = {"status": "not_run_or_not_generated"}
                continue
            if not (reference / "gate.json").is_file() or not (
                reference / "metadata.json"
            ).is_file():
                task_gate["branches"][branch] = {
                    "status": "reference_assembly_incomplete",
                    "path": str(reference),
                }
                continue
            gate = read_json(reference / "gate.json")
            task_gate["branches"][branch] = gate
            metadata = read_json(reference / "metadata.json")
            hashes = {
                path.name: sha256_file(path)
                for path in sorted(reference.iterdir())
                if path.is_file()
            }
            references.append(
                {
                    "reference_id": f"{task}_seed_000_postgrasp_{branch}",
                    "task": task,
                    "branch": branch,
                    "seed": SEED,
                    "path": str(reference),
                    "history_rgb_sha256": metadata["history_rgb_sha256"],
                    "checkpoint_sha256": metadata["boundary_checkpoint_sha256"],
                    "gate_passed": gate["passed"],
                    "file_sha256": hashes,
                    "future_stage4_generation_seed": 42,
                }
            )
        pair_path = args.artifact_root / "references" / task / "pair_gate.json"
        if pair_path.is_file():
            task_gate["pair_gate"] = read_json(pair_path)
        task_gate["passed"] = (
            set(task_gate["branches"]) == set(BRANCHES)
            and all(item.get("passed", False) for item in task_gate["branches"].values())
            and task_gate.get("pair_gate", {}).get("passed", False)
        )
        task_gates[task] = task_gate
    completed_refs = len(references)
    passed_refs = sum(bool(item["gate_passed"]) for item in references)
    passed = completed_refs == 9 and passed_refs == 9 and all(
        item["passed"] for item in task_gates.values()
    )
    adjust_a_v21_feasibility_passed = bool(
        args.feasibility_only_adjust_a_v21
        and completed_refs == 1
        and passed_refs == 1
        and references[0]["task"] == "adjust_bottle"
        and references[0]["branch"] == "A"
    )
    engineering_this_artifact = sum(
        not bool(item.get("scientific_launch", False)) for item in processes
    )
    scientific_this_artifact = sum(
        bool(item.get("scientific_launch", False)) for item in processes
    )
    plan_only_task_results = {}
    if getattr(args, "boundary_plan_only_stack_move_v21", False):
        for task in ("stack_blocks_two", "move_can_pot"):
            path = args.artifact_root / "tasks" / task / "raw" / PLAN_ONLY_BRANCH
            result_path = path / "run_result.json"
            failure_path = path / "failure.json"
            plan_only_task_results[task] = (
                read_json(result_path)
                if result_path.is_file()
                else (read_json(failure_path) if failure_path.is_file() else {"status": "not_run"})
            )
    plan_only_completed = bool(
        getattr(args, "boundary_plan_only_stack_move_v21", False)
        and len(processes) == 2
        and not any(item.get("intervention_command_emitted", False) for item in processes)
    )
    manifest = {
        "schema_version": "1.0.0",
        "status": (
            "stack_move_boundary_plan_only_complete_waiting_master_review"
            if plan_only_completed
            else (
                (
                    "adjust_A_v21_feasibility_pass_waiting_master_review"
                    if adjust_a_v21_feasibility_passed
                    else "adjust_A_v21_feasibility_failed_or_incomplete"
                )
                if args.feasibility_only_adjust_a_v21
                else (
                    "stage3_postgrasp_pilot_pass_waiting_stage4_approval"
                    if passed
                    else "stage3_postgrasp_pilot_failed_or_incomplete"
                )
            )
        ),
        "passed": passed,
        "mode": (
            "stack_move_boundary_plan_only_v21"
            if getattr(args, "boundary_plan_only_stack_move_v21", False)
            else (
                "adjust_A_v21_feasibility_only"
                if args.feasibility_only_adjust_a_v21
                else "three_task_pilot"
            )
        ),
        "boundary_plan_only_completed": plan_only_completed,
        "plan_only_task_results": plan_only_task_results,
        "adjust_A_v21_feasibility_passed": adjust_a_v21_feasibility_passed,
        "simulator_execution_count_this_artifact": len(processes),
        "prior_simulator_execution_count": args.prior_execution_count,
        "simulator_execution_count_global": args.prior_execution_count + len(processes),
        "simulator_execution_count": args.prior_execution_count + len(processes),
        "engineering_launch_count_this_artifact": engineering_this_artifact,
        "prior_engineering_launch_count": args.prior_engineering_launch_count,
        "engineering_launch_count_global": (
            args.prior_engineering_launch_count + engineering_this_artifact
        ),
        "scientific_branch_launch_count_this_artifact": scientific_this_artifact,
        "scientific_branch_launch_count_global": (
            args.prior_execution_count
            - args.prior_engineering_launch_count
            + scientific_this_artifact
        ),
        "valid_scientific_reference_count": passed_refs,
        "approved_total_execution_cap": args.approved_total_execution_cap,
        "approved_retry_count": args.approved_retry_count,
        "retry_count": args.approved_retry_count,
        "processes": processes,
        "task_gates": task_gates,
        "reference_count": completed_refs,
        "passed_reference_count": passed_refs,
        "references": references,
        "input_gate": read_json(args.artifact_root / "preflight" / "input_gate.json"),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "created_at_utc": utc_now(),
        "stage4_authorised": False,
    }
    write_json(args.artifact_root / "stage3_postgrasp_manifest.json", manifest)
    return manifest


def execute_orchestrator(args: argparse.Namespace) -> int:
    if not (
        0 <= int(args.prior_execution_count) <= int(args.approved_total_execution_cap)
        and 0 <= int(args.approved_retry_count) <= int(args.prior_execution_count)
        and 0
        <= int(args.prior_engineering_launch_count)
        <= int(args.prior_execution_count)
    ):
        raise ValueError("invalid_approved_execution_budget")
    if any(
        value is not None
        for value in (
            args.recovered_adjust_source,
            args.checkpoint_restore_failure,
            args.recovered_adjust_a_task_source,
        )
    ):
        raise ValueError("v2_forbids_reusing_v1_scientific_branch_artifacts")
    if args.feasibility_only_adjust_a_v21 and (
        int(args.approved_total_execution_cap) - int(args.prior_execution_count) != 1
    ):
        raise ValueError("adjust_A_v21_feasibility_requires_exactly_one_remaining_launch")
    if args.feasibility_only_adjust_a_v21 and args.boundary_plan_only_stack_move_v21:
        raise ValueError("v21_execution_modes_are_mutually_exclusive")
    if args.boundary_plan_only_stack_move_v21 and (
        int(args.approved_total_execution_cap) - int(args.prior_execution_count) != 2
    ):
        raise ValueError("stack_move_plan_only_requires_exactly_two_remaining_launches")
    assert_v2_output_root(args.artifact_root)
    args.artifact_root.mkdir(parents=True, exist_ok=False)
    preflight_dir = args.artifact_root / "preflight"
    preflight_dir.mkdir()
    shutil.copy2(Path(__file__).resolve(), args.artifact_root / "run_stage3_postgrasp_pilot.py")
    gate = verify_inputs(args.project_root)
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    capability = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
    gate["gpu"] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "name": gpu_name,
        "compute_capability": capability,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "passed": bool(
            torch.cuda.is_available()
            and gpu_name == "NVIDIA GeForce RTX 3080 Ti"
            and capability == [8, 6]
        ),
    }
    cpu_env = os.environ.copy()
    cpu_env["CUDA_VISIBLE_DEVICES"] = ""
    cpu_test = subprocess.run(
        [str(args.python), "-m", "pytest", "-p", "no:cacheprovider", "-q"],
        cwd=args.project_root,
        env=cpu_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    (preflight_dir / "cpu_tests.log").write_text(cpu_test.stdout, encoding="utf-8")
    gate["cpu_tests"] = {
        "command": [str(args.python), "-m", "pytest", "-p", "no:cacheprovider", "-q"],
        "cuda_visible_devices": "",
        "exit_code": cpu_test.returncode,
        "log": str(preflight_dir / "cpu_tests.log"),
        "passed": cpu_test.returncode == 0,
    }
    gate["passed"] = bool(
        gate["passed"] and gate["gpu"]["passed"] and gate["cpu_tests"]["passed"]
    )
    write_json(preflight_dir / "input_gate.json", gate)
    write_json(
        preflight_dir / "environment.json",
        {
            "hostname": subprocess.check_output(["hostname"], text=True).strip(),
            "python": sys.version,
            "python_executable": sys.executable,
            "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True),
            "disk_before": shutil.disk_usage(args.artifact_root),
            "started_at_utc": utc_now(),
        },
    )
    if not gate["passed"]:
        write_json(args.artifact_root / "STOPPED.json", {"reason": "input_gate_failed"})
        return 10
    if args.recovered_adjust_source is not None:
        recovery = prepare_recovered_adjust(
            args.artifact_root,
            args.recovered_adjust_source,
            Path(__file__).resolve(),
            args.checkpoint_restore_failure,
            args.recovered_adjust_a_task_source,
        )
        write_json(preflight_dir / "recovered_adjust_checkpoint_gate.json", recovery)
    if args.recovered_adjust_a_task_source is not None:
        recovered_a = recover_completed_adjust_a_reference(args.artifact_root)
        write_json(preflight_dir / "recovered_adjust_a_reference_gate.json", recovered_a)
        if not recovered_a["passed"]:
            write_json(
                args.artifact_root / "STOPPED.json",
                {
                    "reason": "recovered_adjust_a_scientific_gate_failed",
                    "simulator_reexecuted": False,
                    "gate": recovered_a,
                },
            )
            return 30
    processes: list[Mapping[str, Any]] = []
    stop_all = False
    execution_index = int(args.prior_execution_count)
    if args.boundary_plan_only_stack_move_v21:
        scheduled_tasks = ("stack_blocks_two", "move_can_pot")
        scheduled_branches = (PLAN_ONLY_BRANCH,)
    else:
        scheduled_tasks = ("adjust_bottle",) if args.feasibility_only_adjust_a_v21 else TASKS
        scheduled_branches = ("A",) if args.feasibility_only_adjust_a_v21 else BRANCHES
    for task in scheduled_tasks:
        if stop_all:
            break
        task_failed = False
        for branch in scheduled_branches:
            if task_failed or stop_all:
                break
            if (
                task == "adjust_bottle"
                and branch == "A"
                and args.recovered_adjust_a_task_source is not None
            ):
                continue
            execution_index += 1
            if execution_index > int(args.approved_total_execution_cap):
                raise AssertionError("simulator_execution_budget_exceeded")
            process = run_child_process(args, task, branch, execution_index)
            processes.append(process)
            write_json(args.artifact_root / "process_ledger.json", processes)
            code = int(process["exit_code"])
            if args.boundary_plan_only_stack_move_v21:
                if process.get("intervention_command_emitted", False) or code == 24:
                    stop_all = True
                # Every other failure is task-local.  The independent second
                # task still receives its one authorised launch.
                continue
            if code in (20, 21):
                stop_all = True
                break
            if code != 0:
                stop_all = True
                break
            if branch == "A_prime":
                pair = pair_gate(args.artifact_root, task)
                if not pair["passed"]:
                    stop_all = True
                    break
    manifest = final_manifest(args, processes)
    write_json(
        args.artifact_root / "postflight" / "resources.json",
        {
            "completed_at_utc": utc_now(),
            "disk_after": shutil.disk_usage(args.artifact_root),
            "artifact_size_bytes": sum(
                path.stat().st_size for path in args.artifact_root.rglob("*") if path.is_file()
            ),
            "simulator_execution_count_this_artifact": len(processes),
            "prior_simulator_execution_count": args.prior_execution_count,
            "simulator_execution_count_global": args.prior_execution_count + len(processes),
            "simulator_execution_count": args.prior_execution_count + len(processes),
            "engineering_launch_count_this_artifact": sum(
                not bool(item.get("scientific_launch", False))
                for item in processes
            ),
            "prior_engineering_launch_count": args.prior_engineering_launch_count,
            "engineering_launch_count_global": (
                args.prior_engineering_launch_count
                + sum(
                    not bool(item.get("scientific_launch", False))
                    for item in processes
                )
            ),
            "scientific_branch_launch_count_this_artifact": sum(
                bool(item.get("scientific_launch", False))
                for item in processes
            ),
            "approved_total_execution_cap": args.approved_total_execution_cap,
            "retry_count": args.approved_retry_count,
        },
    )
    all_files = [path for path in args.artifact_root.rglob("*") if path.is_file()]
    sums = [
        f"{sha256_file(path)}  {path.relative_to(args.artifact_root)}"
        for path in sorted(all_files)
        if path.name != "SHA256SUMS"
    ]
    (args.artifact_root / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    if args.feasibility_only_adjust_a_v21:
        return 0 if manifest["adjust_A_v21_feasibility_passed"] else 40
    if args.boundary_plan_only_stack_move_v21:
        return 0 if manifest["boundary_plan_only_completed"] else 40
    return 0 if manifest["passed"] else 40


def self_test() -> int:
    assert physics_step_for_frame(0) == 0
    assert physics_step_for_frame(8) == 67
    assert physics_step_for_frame(140) == 1167
    assert nearest_frame(67) == 8
    temporal = v21_temporal_contract()
    assert temporal.movement_physics_steps == 850
    assert temporal.terminal_hold_physics_steps == 250
    assert temporal.movement_complete_local_frame == 110
    q = np.asarray([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(quat_rotate(q, np.asarray([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0])
    assert angle_degrees(np.asarray([1.0, 0.0]), np.asarray([0.0, 1.0])) == 90.0
    assert jsonable({"array": np.asarray([1.0, 2.0])}) == {"array": [1.0, 2.0]}
    canonical = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    below = canonical.copy()
    below[0] = 0.00049
    assert frozen_eef_restore_comparator(
        canonical,
        below,
        position_tolerance_m=0.0005,
        rotation_tolerance_rad=0.005,
    )["passed"]
    above = canonical.copy()
    above[0] = 0.00051
    assert not frozen_eef_restore_comparator(
        canonical,
        above,
        position_tolerance_m=0.0005,
        rotation_tolerance_rad=0.005,
    )["passed"]
    for nonfinite in (np.nan, np.inf):
        invalid = canonical.copy()
        invalid[0] = nonfinite
        assert not frozen_eef_restore_comparator(
            canonical,
            invalid,
            position_tolerance_m=0.0005,
            rotation_tolerance_rad=0.005,
        )["passed"]
    marker = initialise_launch_marker(execution_index=1, task="stack_blocks_two", branch=PLAN_ONLY_BRANCH)
    assert marker["scientific_launch"] is False
    assert marker["intervention_command_emitted"] is False
    assert TASK_SPECIFIC_SETTLING_FRAMES == 109
    print(json.dumps({"passed": True, "tests": 18}, sort_keys=True))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    sub = result.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project-root", type=Path, required=True)
    common.add_argument("--robotwin-root", type=Path, required=True)
    common.add_argument("--artifact-root", type=Path, required=True)
    orchestrate = sub.add_parser("orchestrate", parents=[common])
    orchestrate.add_argument("--python", type=Path, required=True)
    orchestrate.add_argument("--prior-execution-count", type=int, default=0)
    orchestrate.add_argument("--approved-total-execution-cap", type=int, default=9)
    orchestrate.add_argument("--approved-retry-count", type=int, default=0)
    orchestrate.add_argument("--prior-engineering-launch-count", type=int, default=0)
    orchestrate.add_argument("--feasibility-only-adjust-a-v21", action="store_true")
    orchestrate.add_argument("--boundary-plan-only-stack-move-v21", action="store_true")
    orchestrate.add_argument("--recovered-adjust-source", type=Path)
    orchestrate.add_argument("--checkpoint-restore-failure", type=Path)
    orchestrate.add_argument("--recovered-adjust-a-task-source", type=Path)
    child = sub.add_parser("child", parents=[common])
    child.add_argument("--task", choices=TASKS, required=True)
    child.add_argument("--branch", choices=BRANCHES + (PLAN_ONLY_BRANCH,), required=True)
    child.add_argument("--execution-index", type=int, required=True)
    child.add_argument("--boundary-plan-only", action="store_true")
    sub.add_parser("self-test")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.mode == "self-test":
        return self_test()
    args.project_root = args.project_root.resolve()
    args.robotwin_root = args.robotwin_root.resolve()
    args.artifact_root = args.artifact_root.resolve()
    sys.path.insert(0, str(args.project_root / "src"))
    if args.mode == "child":
        return execute_child(args)
    return execute_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
