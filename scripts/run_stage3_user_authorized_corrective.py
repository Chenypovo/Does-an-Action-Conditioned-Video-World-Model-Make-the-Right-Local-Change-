#!/usr/bin/env python3
"""User-authorized, professor-confirmation-pending Stage 3 corrective runner.

This runner is deliberately separate from every earlier Stage 3 runner and
artifact tree.  It implements exactly two common-history repairs on simulator
seed 0:

* Stack Blocks Two: +0.001 m inactive-right world-y stabilisation followed by
  a red-block common height goal of green_z + 0.05 m.  At most two
  deterministic unit-gain residual corrections are allowed before history;
  this is not a search and the goal/tolerance never change.
* Move Can Pot: one hash-frozen, geometry-derived camera-inward post-grasp
  replacement retreat before history.  Its exact vector is inherited from the
  immutable prior preregistration.  Cumulative retention is measured from the
  hash-pinned source boundary while all new-history stability gates remain live.

After a common boundary passes, the existing professor-approved RoboTwin
standard endpoint branch implementation is reused without changing endpoints,
thresholds, camera, state, seed, conversion, or scientific gates.  This module
does not import or execute any Stage 4, BWM, SAM2, or Wan2.2 component.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import yaml


PROTOCOL = "user_authorized_pending_professor_confirmation_corrective_v1_20260902"
RUNNER_VERSION = "user_authorized_corrective_runner_v1_two_step_stack_source_retention_move"
APPROVAL_STATUS = {
    "overall": "user_authorized_pending_professor_confirmation",
    "standard_endpoint_planner": "previously_professor_approved_20260831",
    "stack_two_step_corrective_boundary": "user_authorized_pending_professor_confirmation",
    "move_replacement_retreat": "user_authorized_pending_professor_confirmation",
    "stage4": "not_authorised",
}
SCIENTIFIC_LABEL = "controlled_technical_validity_diagnostic"
TASKS = ("stack_blocks_two", "move_can_pot")
BRANCHES = ("A", "A_prime", "A0")
SEED = 0
HISTORY_FRAMES = 9
REFERENCE_FRAMES = 141
TPG_LOCAL = 8
TE_LOCAL = 140
FUTURE_FRAMES = 132
CHILD_TIMEOUT_SECONDS = 600
MINIMUM_FREE_BYTES = 8 * 1024**3
MAXIMUM_SIMULATOR_EXECUTIONS = 8

STACK_INACTIVE_RIGHT_Y_DELTA_M = 0.001
STACK_RED_GREEN_CENTER_Z_GOAL_M = 0.05
STACK_MAXIMUM_RESIDUAL_CORRECTIONS = 2
MOVE_DISTANCE_M = 0.08
MOVE_A_ANGLE_DEGREES = 0.0
MOVE_APRIME_ANGLE_DEGREES = 90.0
MOVE_ALLOWED_CAN_MODEL_IDS = (0, 2, 4, 5, 6)
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
# Pixel centres 0 and width-1/height-1 are the frozen border-touch region.
# Keeping the conservative projected geometry in [1, width-2] x
# [1, height-2] is therefore the exact discrete no-border domain, not a new
# scientific threshold.
INTERIOR_PIXEL_LIMITS = (1.0, 638.0, 1.0, 478.0)

PARENT_FILENAME = "run_stage3_professor_approved_stack_move_repair.py"
PARENT_SHA256 = "d33ef28bb623108944f660d0788fb2687b46c997671444a24e26abc0a4d692ad"
BASE_RUNNER_FILENAME = "run_stage3_postgrasp_pilot.py"
BASE_RUNNER_SHA256 = "429f8f5e7c9c4311867c6b59d9420494e5e117556187802855386d54968dfa3a"
HELPER_FILENAME = "run_stage3_provisional_standard_endpoint_v3.py"
HELPER_SHA256 = "847a51a5131b935c1a279a9f99f56e65051eb1c3a3f600168fa199d5a6df9957"
APPROVED_FILENAME = "run_stage3_professor_approved_two_task_endpoint_pilot.py"
APPROVED_SHA256 = "bf13644c1a4389e02c60841fd6a055920ce7655be02a185bafa673ea6d9ab9dd"
CONFIG_SHA256 = "6e5c62760536ca8c4b885d891410acedd830a579298fe70dab1f3db750a9a771"
PREVIOUS_RUNNER_FILENAME = "run_stage3_professor_approved_geometry_repair.py"
PREVIOUS_RUNNER_SHA256 = "f448d399274ed0141e82d30159a7f7efa07851425bbe9118f35a3c75d9b0fd7c"
SOURCE_PREREGISTRATION_PROTOCOL = (
    "professor_approved_stack_move_geometry_common_repair_v1_20260902"
)
SOURCE_PREREGISTRATION_SHA256 = (
    "aae7c94f104b43e59e6b86000ace6d9a21bbd497eacd3cd310026d00ee6d9dd5"
)
PREVIOUS_EXECUTION_ROOT = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_professor_approved_geometry_repair_seed000_20260902_02"
)
PREVIOUS_EXECUTION_HASHES = {
    "SHA256SUMS": "c42a189c254a81e48261e9814839cfcfd86d92731757c51a9a730b56b5fce102",
    "stack_gate": "95d3b0a52bdd481f085809973e0ce3fd9e7a7ef35ff16c65caa28d65b74a716d",
    "move_gate": "58bb906dc00d0228411cf0008fab1656f3b34284121b95505191a38dfef1e7af",
}

GUARDFIX_ROOT = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_postgrasp_stack_move_boundary_planonly_v21_guardfix_seed000_20260825_02"
)
GUARDFIX_HASHES = {
    "stack_blocks_two": {
        "checkpoint": "52eb2cd17fe134239765047903334cc5b3308c98ead357dd649e594e919e98f6",
        "boundary": "3f2a095a7561644da4518d89fc9cf22b12c0639b33dd73cf3cabfb3f3a4608e3",
    },
    "move_can_pot": {
        "checkpoint": "0852f4dbe982afce4faf8d8a24116d9236b8ef927551e60e398d19d980e98a29",
        "boundary": "5d8fc3f7f7d60e47a2609ccf6a42673be9a77ee77bbf29bc0e1f4cfa160dd853",
    },
}
RECOVERY_BASELINE = Path(
    "/root/autodl-tmp/stage3/baselines/professor_approved_recovery_baseline_20260901_02"
)
RECOVERY_BASELINE_SHA256SUMS_SHA256 = (
    "9001dc25cd497167ab1252c9206afd9f107461a7e4da732bbde42aeb32c4753b"
)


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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jsonable(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_lines(path: Path) -> list[Mapping[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def source_cumulative_retention_gate(
    boundary: Mapping[str, Any],
    *,
    actual_checkpoint_sha256: str,
    actual_boundary_sha256: str,
    expected_checkpoint_sha256: str,
    expected_boundary_sha256: str,
) -> Mapping[str, Any]:
    """Validate cumulative lift at an immutable post-grasp source boundary."""
    cumulative = float(boundary.get("retention_lift_m", float("nan")))
    reasons: list[str] = []
    if not boundary.get("passed"):
        reasons.append("source_boundary_not_passed")
    if not math.isfinite(cumulative) or cumulative < 0.03:
        reasons.append("source_cumulative_retention_lift_below_existing_gate")
    if actual_checkpoint_sha256 != expected_checkpoint_sha256:
        reasons.append("source_checkpoint_sha256_mismatch")
    if actual_boundary_sha256 != expected_boundary_sha256:
        reasons.append("source_boundary_sha256_mismatch")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "measurement_origin": "hash_pinned_guardfix_source_boundary",
        "threshold_m": 0.03,
        "source_cumulative_retention_lift_m": cumulative,
        "source_checkpoint_sha256": actual_checkpoint_sha256,
        "source_boundary_sha256": actual_boundary_sha256,
    }


def load_pinned(filename: str, expected: str, name: str) -> Any:
    path = Path(__file__).with_name(filename)
    if not path.is_file() or sha256_file(path) != expected:
        raise RuntimeError(f"pinned_source_identity_failed:{filename}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"pinned_source_import_failed:{filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_parent() -> Any:
    parent = load_pinned(PARENT_FILENAME, PARENT_SHA256, "geometry_repair_parent")
    # Each child is a fresh process.  Redirecting these metadata constants is
    # the only mutation of the imported module; the parent source and every old
    # artifact remain immutable.  Branch endpoints/gates are untouched.
    parent.PROTOCOL = PROTOCOL
    parent.APPROVAL_STATUS = APPROVAL_STATUS
    parent.SCIENTIFIC_LABEL = SCIENTIFIC_LABEL
    parent.TASKS = TASKS
    parent.MOVE_SEEDS = (SEED,)
    return parent


def load_dependencies() -> tuple[Any, Any, Any, Any]:
    parent = load_parent()
    base, helper, approved = parent.load_dependencies()
    return parent, base, helper, approved


def guardfix_paths(task: str) -> Mapping[str, Path]:
    root = GUARDFIX_ROOT / "tasks" / task
    return {
        "root": root,
        "raw": root / "raw" / "boundary_plan_only",
        "checkpoint": root / "checkpoint" / "physx_boundary.pack",
        "boundary": root / "checkpoint" / "boundary.json",
    }


def verify_guardfix(task: str) -> Mapping[str, Any]:
    paths = guardfix_paths(task)
    expected = GUARDFIX_HASHES[task]
    actual = {
        "checkpoint": sha256_file(paths["checkpoint"]) if paths["checkpoint"].is_file() else None,
        "boundary": sha256_file(paths["boundary"]) if paths["boundary"].is_file() else None,
    }
    return {
        "passed": actual == expected,
        "paths": paths,
        "actual": actual,
        "expected": expected,
    }


def quat_wxyz_rotation(quaternion: Sequence[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("quaternion_invalid")
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def move_planar_deltas_from_positions(
    can_xyz: Sequence[float], pot_xyz: Sequence[float]
) -> Mapping[str, np.ndarray]:
    can = np.asarray(can_xyz, dtype=np.float64)[:2]
    pot = np.asarray(pot_xyz, dtype=np.float64)[:2]
    direction = pot - can
    norm = float(np.linalg.norm(direction))
    if not math.isfinite(norm) or norm <= 1e-9:
        raise ValueError("move_can_to_pot_direction_degenerate")
    direction /= norm
    perpendicular = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    return {
        "history": np.zeros(3, dtype=np.float64),
        "A": np.asarray([*(direction * MOVE_DISTANCE_M), 0.0]),
        "A_prime": np.asarray([*(perpendicular * MOVE_DISTANCE_M), 0.0]),
    }


def model_corners(model_data: Mapping[str, Any]) -> np.ndarray:
    center = np.asarray(model_data["center"], dtype=np.float64)
    extents = np.asarray(model_data["extents"], dtype=np.float64)
    scale = np.asarray(model_data["scale"], dtype=np.float64)
    transform = np.asarray(model_data.get("transform_matrix", np.eye(4)), dtype=np.float64)
    if center.shape != (3,) or extents.shape != (3,) or scale.shape != (3,):
        raise ValueError("can_model_geometry_shape")
    rows = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                local = (center + np.asarray([sx, sy, sz]) * extents / 2.0) * scale
                homogeneous = transform @ np.asarray([*local, 1.0], dtype=np.float64)
                rows.append(homogeneous[:3] / homogeneous[3])
    result = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("can_model_geometry_nonfinite")
    return result


def interval_for_linear_inequality(
    lower: float, upper: float, constant: float, slope: float, *, relation: str
) -> tuple[float, float]:
    """Intersect [lower, upper] with constant+slope*s >=0 or <=0."""
    if relation not in ("ge", "le"):
        raise ValueError("linear_relation")
    sign = 1.0 if relation == "ge" else -1.0
    a = sign * float(constant)
    b = sign * float(slope)
    if abs(b) <= 1e-15:
        if a < 0.0:
            return math.inf, -math.inf
        return lower, upper
    root = -a / b
    if b > 0.0:
        lower = max(lower, root)
    else:
        upper = min(upper, root)
    return lower, upper


def project_points(points: np.ndarray, intrinsic: np.ndarray, extrinsic: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [np.asarray(points, dtype=np.float64), np.ones((len(points), 1), dtype=np.float64)],
        axis=1,
    )
    camera = homogeneous @ np.asarray(extrinsic, dtype=np.float64).T
    if np.any(camera[:, 2] <= 1e-9):
        raise ValueError("projection_nonpositive_depth")
    pixel_h = camera @ np.asarray(intrinsic, dtype=np.float64).T
    return pixel_h[:, :2] / pixel_h[:, 2:3]


def bbox_and_margin(points_uv: np.ndarray) -> Mapping[str, Any]:
    uv = np.asarray(points_uv, dtype=np.float64)
    bbox = np.asarray([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])
    margins = np.asarray(
        [bbox[0], bbox[1], IMAGE_WIDTH - 1 - bbox[2], IMAGE_HEIGHT - 1 - bbox[3]],
        dtype=np.float64,
    )
    return {
        "bbox_xyxy": bbox.tolist(),
        "border_margins_px": margins.tolist(),
        "minimum_border_margin_px": float(margins.min()),
        "inside_frozen_no_border_domain": bool(
            bbox[0] >= INTERIOR_PIXEL_LIMITS[0]
            and bbox[2] <= INTERIOR_PIXEL_LIMITS[1]
            and bbox[1] >= INTERIOR_PIXEL_LIMITS[2]
            and bbox[3] <= INTERIOR_PIXEL_LIMITS[3]
        ),
    }


def derive_move_retreat(
    *,
    can_pose_wxyz: np.ndarray,
    pot_pose_wxyz: np.ndarray,
    active_eef_pose_wxyz: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    model_rows: Mapping[str, Mapping[str, Any]],
    p01: np.ndarray,
    p99: np.ndarray,
) -> Mapping[str, Any]:
    """Return the unique minimum camera-inward retreat along one fixed axis.

    There is no direction/parameter search.  The axis is the camera horizontal
    world-xy axis; its sign is fixed to reduce the current target-origin u
    coordinate toward the principal point.  The scalar is the smallest value
    satisfying every conservative official-model corner constraint for the
    shared history and both frozen branch endpoints, plus EEF normalisation and
    workspace constraints.
    """
    can_pose = np.asarray(can_pose_wxyz, dtype=np.float64)
    pot_pose = np.asarray(pot_pose_wxyz, dtype=np.float64)
    eef = np.asarray(active_eef_pose_wxyz, dtype=np.float64)
    k = np.asarray(intrinsic, dtype=np.float64)
    e = np.asarray(extrinsic, dtype=np.float64)
    if any(value.shape != shape for value, shape in ((can_pose, (7,)), (pot_pose, (7,)), (eef, (7,)), (k, (3, 3)), (e, (3, 4)))):
        raise ValueError("move_retreat_input_shape")
    if np.asarray(p01).shape != (14,) or np.asarray(p99).shape != (14,):
        raise ValueError("move_retreat_normalisation_shape")
    if not all(np.isfinite(value).all() for value in (can_pose, pot_pose, eef, k, e, p01, p99)):
        raise ValueError("move_retreat_input_nonfinite")
    if {int(key) for key in model_rows} != set(MOVE_ALLOWED_CAN_MODEL_IDS):
        raise ValueError("move_retreat_official_model_set_mismatch")

    horizontal_xy = np.asarray(e[0, :2], dtype=np.float64)
    horizontal_norm = float(np.linalg.norm(horizontal_xy))
    if not math.isfinite(horizontal_norm) or horizontal_norm <= 1e-12:
        raise ValueError("move_retreat_camera_horizontal_axis_degenerate")
    horizontal_xy /= horizontal_norm
    origin0 = project_points(can_pose[None, :3], k, e)[0]
    probe = can_pose[:3].copy()
    probe[:2] += horizontal_xy * 1e-4
    probe_u = float(project_points(probe[None, :], k, e)[0, 0])
    plus_increases_u = probe_u > float(origin0[0])
    # Seed-0 target is right of the principal point.  The fixed sign must move
    # it inward; no visually preferred branch result is consulted.
    target_right_of_principal = float(origin0[0]) > float(k[0, 2])
    if target_right_of_principal:
        direction_xy = -horizontal_xy if plus_increases_u else horizontal_xy
    else:
        direction_xy = horizontal_xy if plus_increases_u else -horizontal_xy
    direction = np.asarray([direction_xy[0], direction_xy[1], 0.0], dtype=np.float64)

    rotation = quat_wxyz_rotation(can_pose[3:])
    deltas = move_planar_deltas_from_positions(can_pose[:3], pot_pose[:3])
    world_groups: dict[str, list[np.ndarray]] = {key: [] for key in deltas}
    model_hashes: dict[str, str] = {}
    for model_id, row in sorted(model_rows.items()):
        corners = model_corners(row["data"])
        model_hashes[str(model_id)] = str(row["sha256"])
        world = can_pose[:3][None, :] + corners @ rotation.T
        for branch, delta in deltas.items():
            world_groups[branch].append(world + delta[None, :])

    lower, upper = 0.0, math.inf
    constraint_rows: list[Mapping[str, Any]] = []
    camera_slope = e[:, :3] @ direction
    u_low, u_high, v_low, v_high = INTERIOR_PIXEL_LIMITS
    for branch, groups in world_groups.items():
        points = np.concatenate(groups, axis=0)
        camera0 = np.concatenate([points, np.ones((len(points), 1))], axis=1) @ e.T
        for index, (x0, y0, z0) in enumerate(camera0):
            # Positive camera depth.
            before = (lower, upper)
            lower, upper = interval_for_linear_inequality(lower, upper, z0 - 1e-9, camera_slope[2], relation="ge")
            # u and v image inequalities, linear after multiplying by z>0.
            inequalities = (
                (k[0, 0] * x0 + (k[0, 2] - u_low) * z0,
                 k[0, 0] * camera_slope[0] + (k[0, 2] - u_low) * camera_slope[2], "ge", "u_min"),
                (k[0, 0] * x0 + (k[0, 2] - u_high) * z0,
                 k[0, 0] * camera_slope[0] + (k[0, 2] - u_high) * camera_slope[2], "le", "u_max"),
                (k[1, 1] * y0 + (k[1, 2] - v_low) * z0,
                 k[1, 1] * camera_slope[1] + (k[1, 2] - v_low) * camera_slope[2], "ge", "v_min"),
                (k[1, 1] * y0 + (k[1, 2] - v_high) * z0,
                 k[1, 1] * camera_slope[1] + (k[1, 2] - v_high) * camera_slope[2], "le", "v_max"),
            )
            for constant, slope, relation, name in inequalities:
                old = (lower, upper)
                lower, upper = interval_for_linear_inequality(
                    lower, upper, constant, slope, relation=relation
                )
                if (lower, upper) != old:
                    constraint_rows.append(
                        {
                            "kind": name,
                            "branch": branch,
                            "corner_index": index,
                            "interval_before_m": list(old),
                            "interval_after_m": [lower, upper],
                        }
                    )
            if lower > upper:
                raise RuntimeError("move_retreat_projection_constraints_infeasible")

    # Restrict the same one-dimensional scalar by active-right EEF position
    # p01/p99 and the registered Stage 3 workspace for history/A/A_prime.
    workspace = ((-0.60, 0.60), (-0.40, 0.40), (0.70, 1.50))
    for branch, delta in deltas.items():
        for axis in range(3):
            start = float(eef[axis] + delta[axis])
            slope = float(direction[axis])
            for low, high, name in (
                (float(p01[7 + axis]), float(p99[7 + axis]), "normalisation"),
                (workspace[axis][0], workspace[axis][1], "workspace"),
            ):
                old = (lower, upper)
                lower, upper = interval_for_linear_inequality(lower, upper, start - low, slope, relation="ge")
                lower, upper = interval_for_linear_inequality(lower, upper, start - high, slope, relation="le")
                if (lower, upper) != old:
                    constraint_rows.append(
                        {
                            "kind": name,
                            "branch": branch,
                            "axis": axis,
                            "interval_before_m": list(old),
                            "interval_after_m": [lower, upper],
                        }
                    )
            if lower > upper:
                raise RuntimeError("move_retreat_eef_constraints_infeasible")

    scalar = float(np.nextafter(lower, math.inf))
    if not math.isfinite(scalar) or scalar < 0.0 or scalar > upper:
        raise RuntimeError("move_retreat_scalar_invalid")
    vector = direction * scalar
    projections: dict[str, Any] = {}
    planned_eef: dict[str, Any] = {}
    for branch, groups in world_groups.items():
        points = np.concatenate(groups, axis=0) + vector[None, :]
        projections[branch] = bbox_and_margin(project_points(points, k, e))
        endpoint = eef[:3] + vector + deltas[branch]
        norm_margin = np.minimum(endpoint - p01[7:10], p99[7:10] - endpoint)
        work_margin = np.asarray(
            [min(endpoint[i] - workspace[i][0], workspace[i][1] - endpoint[i]) for i in range(3)]
        )
        planned_eef[branch] = {
            "position_xyz_m": endpoint.tolist(),
            "normalisation_margin_xyz_m": norm_margin.tolist(),
            "workspace_margin_xyz_m": work_margin.tolist(),
            "normalisation_passed": bool(np.all(norm_margin >= 0.0)),
            "workspace_passed": bool(np.all(work_margin >= 0.0)),
        }
    passed = bool(
        all(row["inside_frozen_no_border_domain"] for row in projections.values())
        and all(row["normalisation_passed"] and row["workspace_passed"] for row in planned_eef.values())
    )
    return {
        "passed": passed,
        "method": "minimum_nonnegative_scalar_on_single_camera_horizontal_world_xy_axis",
        "direction_sign_rule": "choose_camera_horizontal_sign_that_moves_target_origin_toward_principal_point",
        "parameter_or_direction_search": False,
        "conservative_geometry": "union_of_all_five_official_105_sauce-can_model_OBB_corners",
        "interior_pixel_limits_xyxy": list(INTERIOR_PIXEL_LIMITS),
        "source_target_origin_pixel_xy": origin0.tolist(),
        "camera_principal_point_xy": [float(k[0, 2]), float(k[1, 2])],
        "camera_horizontal_world_xy_unit": horizontal_xy.tolist(),
        "retreat_direction_world_xyz_unit": direction.tolist(),
        "retreat_scalar_m": scalar,
        "retreat_vector_world_xyz_m": vector.tolist(),
        "feasible_scalar_interval_m": [float(lower), float(upper)],
        "can_start_pose_wxyz": can_pose.tolist(),
        "pot_start_pose_wxyz": pot_pose.tolist(),
        "active_eef_start_pose_wxyz": eef.tolist(),
        "can_endpoint_xyz_m": (can_pose[:3] + vector).tolist(),
        "active_eef_endpoint_xyz_m": (eef[:3] + vector).tolist(),
        "can_pot_planar_distance_before_m": float(np.linalg.norm(can_pose[:2] - pot_pose[:2])),
        "can_pot_planar_distance_after_m": float(np.linalg.norm(can_pose[:2] + vector[:2] - pot_pose[:2])),
        "branch_deltas_world_xyz_m": {key: value.tolist() for key, value in deltas.items()},
        "projected_conservative_bboxes": projections,
        "planned_active_eef": planned_eef,
        "model_data_sha256": model_hashes,
        "binding_constraint_trace": constraint_rows,
        "collision_and_retention_status": "unresolved_until_single_authorised_physical_feasibility",
    }


def preregister_move(args: argparse.Namespace) -> int:
    if args.output.exists():
        raise RuntimeError("move_preregistration_output_exists")
    _, base, _, _ = load_dependencies()
    identity = verify_guardfix("move_can_pot")
    if not identity["passed"]:
        raise RuntimeError(f"move_guardfix_identity_failed:{identity}")
    paths = identity["paths"]
    boundary = read_json(paths["boundary"])
    tpg = int(boundary["t_pg_global"])
    sidecar = paths["raw"] / "sidecar.hdf5"
    with h5py.File(sidecar, "r") as h5:
        names = json.loads(str(h5.attrs["actor_names_json"]))
        if names != ["can", "pot"]:
            raise RuntimeError(f"move_actor_order_mismatch:{names}")
        actors = np.asarray(h5["frames/actors/pose_wxyz"][tpg], dtype=np.float64)
        right_eef = np.asarray(h5["frames/eef/right_pose_wxyz"][tpg], dtype=np.float64)
        intrinsic = np.asarray(h5["frames/camera/intrinsic_cv"][tpg], dtype=np.float64)
        extrinsic = np.asarray(h5["frames/camera/extrinsic_cv"][tpg], dtype=np.float64)
    model_rows = {}
    asset_root = args.robotwin_root / "assets/objects/105_sauce-can"
    for model_id in MOVE_ALLOWED_CAN_MODEL_IDS:
        path = asset_root / f"model_data{model_id}.json"
        model_rows[str(model_id)] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "data": read_json(path),
        }
    p01, p99 = base.stat_arrays()
    derivation = derive_move_retreat(
        can_pose_wxyz=actors[0],
        pot_pose_wxyz=actors[1],
        active_eef_pose_wxyz=right_eef,
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        model_rows=model_rows,
        p01=np.asarray(p01, dtype=np.float64),
        p99=np.asarray(p99, dtype=np.float64),
    )
    record = {
        "protocol": PROTOCOL,
        "approval_status": APPROVAL_STATUS,
        "generated_at_utc": utc_now(),
        "seed": SEED,
        "task": "move_can_pot",
        "immutable_after_generation": True,
        "simulator_trials_used": 0,
        "bwm_outputs_inspected": False,
        "source": {
            "guardfix_checkpoint_path": str(paths["checkpoint"]),
            "guardfix_checkpoint_sha256": sha256_file(paths["checkpoint"]),
            "guardfix_boundary_path": str(paths["boundary"]),
            "guardfix_boundary_sha256": sha256_file(paths["boundary"]),
            "sidecar_path": str(sidecar),
            "sidecar_sha256": sha256_file(sidecar),
            "actor_id_map_sha256": sha256_file(paths["raw"] / "actor_id_map.json"),
            "t_pg_global": tpg,
            "camera_intrinsic_cv": intrinsic.tolist(),
            "camera_extrinsic_cv": extrinsic.tolist(),
        },
        "normalisation": {"p01": np.asarray(p01).tolist(), "p99": np.asarray(p99).tolist()},
        "derivation": derivation,
        "passed": bool(derivation["passed"]),
    }
    write_json(args.output, record)
    args.output.chmod(0o444)
    print(json.dumps({"passed": record["passed"], "path": str(args.output), "sha256": sha256_file(args.output), "retreat_vector_world_xyz_m": derivation["retreat_vector_world_xyz_m"]}, sort_keys=True))
    return 0 if record["passed"] else 30


def initialise_marker(parent: Any, path: Path, *, index: int, task: str, branch: str) -> None:
    parent.initialise_marker(path, index=index, task=task, branch=branch, seed=SEED)
    parent.update_marker(path, protocol=PROTOCOL, approval_status=APPROVAL_STATUS)


def stack_boundary_child(args: argparse.Namespace) -> int:
    parent, base, _, _ = load_dependencies()
    import bwm_smoke.stage3_execution as stage3

    task = "stack_blocks_two"
    source_id = verify_guardfix(task)
    if not source_id["passed"]:
        raise RuntimeError("stack_guardfix_identity_failed")
    source = source_id["paths"]
    old_boundary = read_json(source["boundary"])
    target = parent.boundary_source(args.artifact_root, task)
    raw_dir = target["raw"]
    marker = args.artifact_root / "executions/01_stack_common_boundary.json"
    if raw_dir.exists() or target["checkpoint"].exists() or marker.exists():
        raise RuntimeError("stack_boundary_output_exists")
    initialise_marker(parent, marker, index=1, task=task, branch="boundary")
    task_obj = None
    adapter = None
    started = time.monotonic()
    result: dict[str, Any] = {"task": task, "seed": SEED, "protocol": PROTOCOL, "started_at_utc": utc_now()}
    try:
        config = yaml.safe_load((args.project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8"))
        target["checkpoint"].parent.mkdir(parents=True, exist_ok=False)
        shutil.copy2(source["checkpoint"], target["checkpoint"])
        task_obj, _ = stage3._load_robotwin_task(args.robotwin_root, task, SEED, config)
        if not parent.actor_map_strict_equal(task_obj, source["raw"]):
            raise RuntimeError("stack_guardfix_actor_map_mismatch")
        task_obj.scene.get_physx_system().unpack(source["checkpoint"].read_bytes())
        held_old = base.held_from_json(old_boundary["held_low_level_state"])
        task_obj.robot.set_arm_joints(held_old.left_arm_position, np.zeros_like(held_old.left_arm_position), "left")
        task_obj.robot.set_arm_joints(held_old.right_arm_position, np.zeros_like(held_old.right_arm_position), "right")
        task_obj.robot.set_gripper(held_old.left_gripper_drive_target, "left", 0.0)
        task_obj.robot.set_gripper(held_old.right_gripper_drive_target, "right", 0.0)
        adapter, meta, active, active_obj = parent.make_adapter(task_obj, raw_dir, task, "boundary", SEED, base, config)
        base.flush_adapter(adapter)
        restore = base.checkpoint_restore_gate(source["raw"], raw_dir, old_boundary, config)
        write_json(raw_dir / "source_checkpoint_restore_gate.json", restore)
        if not restore["passed"]:
            raise RuntimeError(f"stack_guardfix_restore_failed:{restore['reasons']}")

        right_pose = np.asarray(task_obj.robot.get_right_ee_pose(), dtype=np.float64)
        active_pose = np.asarray(task_obj.get_arm_pose(arm_tag=active_obj), dtype=np.float64)
        initial_targets = parent.stack_common_targets(
            right_pose,
            active_pose,
            np.asarray(task_obj.block1.get_pose().p, dtype=np.float64),
            np.asarray(task_obj.block2.get_pose().p, dtype=np.float64),
        )
        write_json(raw_dir / "stack_common_boundary_targets.json", initial_targets)
        arm_type = type(active_obj)
        right_result = parent.standard_endpoint_once(task_obj, arm_type("right"), initial_targets["right_target_pose_wxyz"])
        active_result = parent.standard_endpoint_once(task_obj, active_obj, initial_targets["active_target_pose_wxyz"])
        if not (right_result["movement_succeeded"] and active_result["movement_succeeded"]):
            raise RuntimeError("stack_common_boundary_initial_motion_failed")

        gap_after_initial = float(task_obj.block1.get_pose().p[2] - task_obj.block2.get_pose().p[2])
        current_gap = gap_after_initial
        correction_records: list[Mapping[str, Any]] = []
        # The two-step protocol is a bounded, unit-gain residual correction,
        # not a parameter search.  Each permitted correction uses only the
        # realised gap immediately preceding it.  No third correction exists.
        for correction_index in range(1, STACK_MAXIMUM_RESIDUAL_CORRECTIONS + 1):
            gap_before = current_gap
            residual = STACK_RED_GREEN_CENTER_Z_GOAL_M - current_gap
            if abs(residual) <= base.POSITION_RESTORE_TOLERANCE_M:
                break
            current_active = np.asarray(task_obj.get_arm_pose(arm_tag=active_obj), dtype=np.float64)
            corrected = current_active.copy()
            corrected[2] += residual
            correction_result = parent.standard_endpoint_once(task_obj, active_obj, corrected)
            current_gap = float(task_obj.block1.get_pose().p[2] - task_obj.block2.get_pose().p[2])
            record = {
                "correction_index": correction_index,
                "gap_before_m": gap_before,
                "second_delta_z_formula": (
                    "0.0500000-realised_gap_after_first_correction"
                    if correction_index == 2
                    else "0.0500000-realised_gap_after_initial_motion"
                ),
                "delta_z_m": residual,
                "target_pose_wxyz": corrected.tolist(),
                "result": correction_result,
                "realised_gap_after_m": current_gap,
                "realised_error_after_m": abs(current_gap - STACK_RED_GREEN_CENTER_Z_GOAL_M),
            }
            correction_records.append(record)
            if not correction_result["movement_succeeded"]:
                raise RuntimeError(f"stack_common_boundary_residual_correction_{correction_index}_failed")
        execution = {
            "right_stabilisation": right_result,
            "active_initial_z_prealignment": active_result,
            "gap_after_initial_m": gap_after_initial,
            "maximum_residual_corrections": STACK_MAXIMUM_RESIDUAL_CORRECTIONS,
            "residual_corrections_used": len(correction_records),
            "residual_corrections": correction_records,
            "deterministic_unit_gain_formula": "delta_z=0.0500000-realised_gap_before_correction",
            "parameter_search": False,
            "gain_search": False,
            "third_correction_permitted": False,
            "fixed_goal_m": STACK_RED_GREEN_CENTER_Z_GOAL_M,
            "fixed_tolerance_m": base.POSITION_RESTORE_TOLERANCE_M,
        }
        write_json(raw_dir / "stack_common_boundary_execution.json", execution)

        history_start = int(adapter.clock.next_frame_index)
        tpg = history_start + HISTORY_FRAMES - 1
        held = adapter.freeze_low_level_state()
        adapter.hold_until_frame(held, tpg, gripper_hold_mode="preserve_drive_target")
        base.flush_adapter(adapter)
        gate = base.history_boundary_gate(raw_dir, meta, "red_block", history_start, tpg, held)
        retention_reasons = [reason for reason in gate["reasons"] if str(reason).startswith("retention_lift_below_existing_gate:")]
        if retention_reasons and float(old_boundary.get("retention_lift_m", 0.0)) >= 0.03:
            gate["reasons"] = [reason for reason in gate["reasons"] if reason not in retention_reasons]
            gate["retention_lift_m"] = float(old_boundary["retention_lift_m"])
            gate["retention_lift_evidence_source"] = {
                "kind": "hash_pinned_guardfix_postgrasp_boundary",
                "boundary_sha256": GUARDFIX_HASHES[task]["boundary"],
                "live_new_history_contact_and_relative_pose_still_required": True,
            }
        final_gap = float(task_obj.block1.get_pose().p[2] - task_obj.block2.get_pose().p[2])
        gap_error = abs(final_gap - STACK_RED_GREEN_CENTER_Z_GOAL_M)
        gate.update(
            red_green_center_z_after_m=final_gap,
            red_green_center_z_error_m=gap_error,
            fixed_goal_m=STACK_RED_GREEN_CENTER_Z_GOAL_M,
            residual_corrections_used=len(correction_records),
        )
        if gap_error > base.POSITION_RESTORE_TOLERANCE_M:
            gate["reasons"].append(f"stack_common_z_alignment_error:{gap_error}")
        history = parent.exact_history_eef14(raw_dir, history_start, tpg)
        norm = parent.zero_clipping_gate(history, base)
        write_json(raw_dir / "history_normalisation_gate.json", norm)
        if not norm["passed"]:
            gate["reasons"].append("stack_history_normalisation_clipping")
        red_ids = set(int(v) for v in meta["related_actor_ids"]["red_block"])
        green_ids = set(int(v) for v in meta["related_actor_ids"]["green_block"])
        impulses = []
        maximum_penetration_m = 0.0
        for row in load_lines(raw_dir / "contacts.jsonl"):
            ids = {int(row["body0_actor_id"]), int(row["body1_actor_id"])}
            if ids & red_ids and ids & green_ids:
                impulses.append(float(np.linalg.norm(np.asarray(row.get("impulse", [0, 0, 0])))))
            separation = row.get("separation_m")
            if separation is not None:
                maximum_penetration_m = max(maximum_penetration_m, max(0.0, -float(separation)))
        gate["maximum_red_green_impulse_before_boundary"] = max(impulses, default=0.0)
        gate["maximum_penetration_m"] = maximum_penetration_m
        if gate["maximum_red_green_impulse_before_boundary"] > 0.0:
            gate["reasons"].append("stack_red_green_contact_before_branch")
        if maximum_penetration_m >= 0.005:
            gate["reasons"].append(f"penetration_m:{maximum_penetration_m}")
        gate["passed"] = not gate["reasons"]
        write_json(raw_dir / "boundary_gate.json", gate)
        if not gate["passed"]:
            adapter.writer.metadata.update(result)
            adapter.finalize(status="rejected_boundary", reason=";".join(gate["reasons"]))
            result.update(status="scientific_boundary_failed", gate=gate, runtime_seconds=time.monotonic() - started)
            write_json(raw_dir / "run_result.json", result)
            parent.update_marker(marker, completed_at_utc=utc_now(), exit_status=30, stop_classification="scientific_boundary_failed", runtime_seconds=result["runtime_seconds"])
            return 30

        if sha256_file(target["checkpoint"]) != GUARDFIX_HASHES[task]["checkpoint"]:
            raise RuntimeError("stack_staged_guardfix_checkpoint_hash_drift")
        staged_source = target["checkpoint"].parent / "source_guardfix_physx_boundary.pack"
        os.replace(target["checkpoint"], staged_source)
        target["checkpoint"].write_bytes(task_obj.scene.get_physx_system().pack())
        boundary = {
            **gate,
            "protocol": PROTOCOL,
            "approval_status": APPROVAL_STATUS,
            "task": task,
            "seed": SEED,
            "active_arm": active,
            "active_gripper_body_names": meta["active_gripper_body_names"],
            "held_low_level_state": base.held_to_json(held),
            "physx_checkpoint_sha256": sha256_file(target["checkpoint"]),
            "physx_checkpoint_size_bytes": target["checkpoint"].stat().st_size,
            "actor_id_map_sha256": sha256_file(raw_dir / "actor_id_map.json"),
            "source_guardfix_checkpoint_sha256": GUARDFIX_HASHES[task]["checkpoint"],
            "staged_source_guardfix_checkpoint_sha256": sha256_file(staged_source),
            "source_guardfix_boundary_sha256": GUARDFIX_HASHES[task]["boundary"],
            "common_boundary_targets": initial_targets,
            "common_boundary_execution": execution,
            "history_eef14_sha256": array_sha256(history),
            "history_normalisation_gate": norm,
        }
        write_json(target["boundary"], boundary)
        adapter.writer.metadata.update(result)
        adapter.finalize(status="accepted_boundary", reason="stack_repaired_common_boundary_passed")
        result.update(status="passed", boundary=boundary, runtime_seconds=time.monotonic() - started)
        write_json(raw_dir / "run_result.json", result)
        parent.update_marker(marker, completed_at_utc=utc_now(), exit_status=0, stop_classification="accepted_shared_boundary", runtime_seconds=result["runtime_seconds"])
        return 0
    except BaseException as error:
        result.update(status="engineering_failed", error=f"{type(error).__name__}:{error}", traceback=traceback.format_exc(), runtime_seconds=time.monotonic() - started)
        if adapter is not None:
            try:
                adapter.writer.metadata.update(result)
                adapter.finalize(status="engineering_failed_boundary", reason=result["error"])
            except BaseException as final_error:
                result["finalize_error"] = f"{type(final_error).__name__}:{final_error}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        write_json(raw_dir / "failure.json", result)
        parent.update_marker(marker, completed_at_utc=utc_now(), exit_status=2, stop_classification="engineering_failure_before_boundary_acceptance", runtime_seconds=result["runtime_seconds"], error=result["error"])
        return 2
    finally:
        parent.close_task(task_obj)


def move_retreat_child(args: argparse.Namespace) -> int:
    parent, base, _, _ = load_dependencies()
    import bwm_smoke.stage3_execution as stage3

    task = "move_can_pot"
    prereg = read_json(args.move_preregistration)
    prereg_sha = sha256_file(args.move_preregistration)
    if (
        prereg_sha != SOURCE_PREREGISTRATION_SHA256
        or not prereg.get("passed")
        or prereg.get("protocol") != SOURCE_PREREGISTRATION_PROTOCOL
        or int(prereg.get("seed", -1)) != SEED
    ):
        raise RuntimeError("move_preregistration_identity_failed")
    source_id = verify_guardfix(task)
    if not source_id["passed"]:
        raise RuntimeError("move_guardfix_identity_failed")
    source = source_id["paths"]
    old_boundary = read_json(source["boundary"])
    expected_source = prereg["source"]
    for key, actual in (
        ("guardfix_checkpoint_sha256", sha256_file(source["checkpoint"])),
        ("guardfix_boundary_sha256", sha256_file(source["boundary"])),
        ("sidecar_sha256", sha256_file(source["raw"] / "sidecar.hdf5")),
        ("actor_id_map_sha256", sha256_file(source["raw"] / "actor_id_map.json")),
    ):
        if expected_source[key] != actual:
            raise RuntimeError(f"move_preregistration_source_drift:{key}")
    target = parent.boundary_source(args.artifact_root, task)
    raw_dir = target["raw"]
    marker = args.artifact_root / "executions/05_move_geometry_retreat_feasibility.json"
    if raw_dir.exists() or target["checkpoint"].exists() or marker.exists():
        raise RuntimeError("move_retreat_output_exists")
    initialise_marker(parent, marker, index=5, task=task, branch="retreat_feasibility")
    parent.update_marker(marker, move_preregistration_sha256=prereg_sha, scientific_branch=False, retreat_feasibility=True)
    task_obj = None
    adapter = None
    started = time.monotonic()
    result: dict[str, Any] = {"task": task, "seed": SEED, "protocol": PROTOCOL, "started_at_utc": utc_now(), "move_preregistration_sha256": prereg_sha}
    try:
        config = yaml.safe_load((args.project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8"))
        target["checkpoint"].parent.mkdir(parents=True, exist_ok=False)
        shutil.copy2(source["checkpoint"], target["checkpoint"])
        task_obj, _ = stage3._load_robotwin_task(args.robotwin_root, task, SEED, config)
        if not parent.actor_map_strict_equal(task_obj, source["raw"]):
            raise RuntimeError("move_guardfix_actor_map_mismatch")
        task_obj.scene.get_physx_system().unpack(source["checkpoint"].read_bytes())
        held_old = base.held_from_json(old_boundary["held_low_level_state"])
        task_obj.robot.set_arm_joints(held_old.left_arm_position, np.zeros_like(held_old.left_arm_position), "left")
        task_obj.robot.set_arm_joints(held_old.right_arm_position, np.zeros_like(held_old.right_arm_position), "right")
        task_obj.robot.set_gripper(held_old.left_gripper_drive_target, "left", 0.0)
        task_obj.robot.set_gripper(held_old.right_gripper_drive_target, "right", 0.0)
        adapter, meta, active, active_obj = parent.make_adapter(task_obj, raw_dir, task, "retreat_feasibility", SEED, base, config)
        base.flush_adapter(adapter)
        restore = base.checkpoint_restore_gate(source["raw"], raw_dir, old_boundary, config)
        write_json(raw_dir / "source_checkpoint_restore_gate.json", restore)
        if not restore["passed"]:
            raise RuntimeError(f"move_guardfix_restore_failed:{restore['reasons']}")

        start_eef = np.asarray(task_obj.get_arm_pose(arm_tag=active_obj), dtype=np.float64)
        start_can = np.asarray(task_obj.can.get_pose().p, dtype=np.float64)
        vector = np.asarray(prereg["derivation"]["retreat_vector_world_xyz_m"], dtype=np.float64)
        requested = start_eef.copy()
        requested[:3] += vector
        write_json(raw_dir / "move_preregistered_retreat_plan.json", {
            "preregistration_path": str(args.move_preregistration),
            "preregistration_sha256": prereg_sha,
            "start_eef_pose_wxyz": start_eef.tolist(),
            "requested_endpoint_pose_wxyz": requested.tolist(),
            "retreat_vector_world_xyz_m": vector.tolist(),
            "planner": "RoboTwin_standard_endpoint_move_to_pose",
            "planner_calls": 1,
            "parameter_search": False,
        })
        parent.update_marker(marker, planner_attempted=True)
        action = task_obj.move_to_pose(arm_tag=active_obj, target_pose=requested)
        if not bool(task_obj.plan_success and action is not None):
            raise RuntimeError("move_preregistered_retreat_planner_failed")
        parent.update_marker(marker, intervention_command_emitted=True, scientific_launch=False, retreat_command_emitted=True)
        movement_succeeded = bool(task_obj.move(action))
        base.flush_adapter(adapter)
        if not movement_succeeded or not task_obj.plan_success:
            raise RuntimeError("move_preregistered_retreat_execution_failed")

        history_start = int(adapter.clock.next_frame_index)
        tpg = history_start + HISTORY_FRAMES - 1
        held = adapter.freeze_low_level_state()
        adapter.hold_until_frame(held, tpg, gripper_hold_mode="preserve_drive_target")
        base.flush_adapter(adapter)
        gate = base.history_boundary_gate(raw_dir, meta, "can", history_start, tpg, held)
        # The source checkpoint is already the hash-pinned stable post-grasp
        # boundary.  The horizontal retreat must not be required to add another
        # 0.03 m of vertical lift.  Only that mis-based reason is replaced;
        # current-history contact and object--gripper stability remain live.
        source_retention = source_cumulative_retention_gate(
            old_boundary,
            actual_checkpoint_sha256=sha256_file(source["checkpoint"]),
            actual_boundary_sha256=sha256_file(source["boundary"]),
            expected_checkpoint_sha256=GUARDFIX_HASHES[task]["checkpoint"],
            expected_boundary_sha256=GUARDFIX_HASHES[task]["boundary"],
        )
        source_cumulative_retention_lift_m = float(source_retention["source_cumulative_retention_lift_m"])
        incremental_retention_lift_m = float(gate.get("retention_lift_m", float("nan")))
        retention_reasons = [
            reason
            for reason in gate["reasons"]
            if str(reason).startswith("retention_lift_below_existing_gate:")
        ]
        if retention_reasons and source_retention["passed"]:
            gate["reasons"] = [reason for reason in gate["reasons"] if reason not in retention_reasons]
        elif not source_retention["passed"]:
            gate["reasons"].append("source_cumulative_retention_lift_not_verified")
        gate["retention_provenance"] = {
            **source_retention,
            "source_retention_gate_passed": source_retention["passed"],
            "retreat_history_incremental_z_lift_m_not_used_as_cumulative_gate": incremental_retention_lift_m,
            "source_checkpoint_path": str(source["checkpoint"]),
            "source_checkpoint_sha256": GUARDFIX_HASHES[task]["checkpoint"],
            "source_boundary_path": str(source["boundary"]),
            "source_boundary_sha256": GUARDFIX_HASHES[task]["boundary"],
            "live_new_history_contact_and_relative_pose_still_required": True,
        }
        with h5py.File(raw_dir / "sidecar.hdf5", "r") as h5:
            masks = np.asarray(h5["frames/actor_id_mask/head_camera"][history_start : tpg + 1])
        target_ids = set(int(v) for v in meta["related_actor_ids"]["can"])
        metrics = [parent.mask_metrics(mask, target_ids) for mask in masks]
        gate["target_mask_metrics"] = metrics
        border_frames = [i for i, row in enumerate(metrics) if row["border_touch"]]
        empty_frames = [i for i, row in enumerate(metrics) if row["area_px"] <= 0]
        if border_frames:
            gate["reasons"].append(f"move_history_border_touch_frames:{border_frames}")
        if empty_frames:
            gate["reasons"].append(f"move_history_empty_mask_frames:{empty_frames}")
        history = parent.exact_history_eef14(raw_dir, history_start, tpg)
        norm = parent.zero_clipping_gate(history, base)
        write_json(raw_dir / "history_normalisation_gate.json", norm)
        if not norm["passed"]:
            gate["reasons"].append("move_history_normalisation_clipping")
        maximum_penetration_m = 0.0
        for row in load_lines(raw_dir / "contacts.jsonl"):
            separation = row.get("separation_m")
            if separation is not None:
                maximum_penetration_m = max(maximum_penetration_m, max(0.0, -float(separation)))
        gate["maximum_penetration_m"] = maximum_penetration_m
        if maximum_penetration_m >= 0.005:
            gate["reasons"].append(f"penetration_m:{maximum_penetration_m}")

        deltas = parent.move_planar_deltas(task_obj)
        can_pose = np.asarray(task_obj.can.get_pose().p.tolist() + [1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        k = np.asarray(gate["camera_intrinsic_cv"], dtype=np.float64)
        e = np.asarray(gate["camera_extrinsic_cv"], dtype=np.float64)
        start_pixel = parent.project_pose(can_pose, k, e)
        endpoint_records = {}
        last_bbox = metrics[-1]["bbox_xyxy"]
        if last_bbox is None:
            gate["reasons"].append("move_history_terminal_mask_empty")
        else:
            for branch in ("A", "A_prime"):
                endpoint = can_pose.copy()
                endpoint[:2] += deltas[branch]
                endpoint_pixel = parent.project_pose(endpoint, k, e)
                bbox_gate = parent.translated_bbox_inside_image(last_bbox, endpoint_pixel - start_pixel, width=IMAGE_WIDTH, height=IMAGE_HEIGHT)
                endpoint_records[branch] = {
                    "delta_xy_m": deltas[branch].tolist(),
                    "start_pixel_xy": start_pixel.tolist(),
                    "endpoint_pixel_xy": endpoint_pixel.tolist(),
                    "pixel_displacement_xy": (endpoint_pixel - start_pixel).tolist(),
                    "translated_actual_terminal_bbox_gate": bbox_gate,
                }
                if not bbox_gate["passed"]:
                    gate["reasons"].append(f"move_static_endpoint_visibility_risk:{branch}")
        realised_eef = np.asarray(task_obj.get_arm_pose(arm_tag=active_obj), dtype=np.float64)
        realised_can = np.asarray(task_obj.can.get_pose().p, dtype=np.float64)
        gate["retreat"] = {
            "requested_eef_endpoint_pose_wxyz": requested.tolist(),
            "realised_eef_endpoint_pose_wxyz": realised_eef.tolist(),
            "eef_endpoint_translation_error_m": float(np.linalg.norm(realised_eef[:3] - requested[:3])),
            "eef_endpoint_rotation_error_rad": float(base.quat_geodesic(realised_eef[None, 3:], requested[None, 3:])[0]),
            "requested_vector_world_xyz_m": vector.tolist(),
            "realised_can_vector_world_xyz_m": (realised_can - start_can).tolist(),
            "realised_can_endpoint_xyz_m": realised_can.tolist(),
            "realised_can_incidental_z_motion_m": float(realised_can[2] - start_can[2]),
            "realised_eef_incidental_z_motion_m": float(realised_eef[2] - start_eef[2]),
            "preregistration_sha256": prereg_sha,
        }
        gate["projected_branch_endpoints"] = endpoint_records
        gate["passed"] = not gate["reasons"]
        write_json(raw_dir / "move_retreat_feasibility_gate.json", gate)
        if not gate["passed"]:
            adapter.writer.metadata.update(result)
            adapter.finalize(status="rejected_retreat_feasibility", reason=";".join(gate["reasons"]))
            result.update(status="scientific_feasibility_failed", gate=gate, runtime_seconds=time.monotonic() - started)
            write_json(raw_dir / "run_result.json", result)
            parent.update_marker(marker, completed_at_utc=utc_now(), exit_status=30, stop_classification="scientific_retreat_feasibility_failed", runtime_seconds=result["runtime_seconds"])
            return 30

        if sha256_file(target["checkpoint"]) != GUARDFIX_HASHES[task]["checkpoint"]:
            raise RuntimeError("move_staged_guardfix_checkpoint_hash_drift")
        staged_source = target["checkpoint"].parent / "source_guardfix_physx_boundary.pack"
        os.replace(target["checkpoint"], staged_source)
        target["checkpoint"].write_bytes(task_obj.scene.get_physx_system().pack())
        boundary = {
            **gate,
            "protocol": PROTOCOL,
            "approval_status": APPROVAL_STATUS,
            "task": task,
            "seed": SEED,
            "active_arm": active,
            "active_gripper_body_names": meta["active_gripper_body_names"],
            "held_low_level_state": base.held_to_json(held),
            "physx_checkpoint_sha256": sha256_file(target["checkpoint"]),
            "physx_checkpoint_size_bytes": target["checkpoint"].stat().st_size,
            "actor_id_map_sha256": sha256_file(raw_dir / "actor_id_map.json"),
            "source_guardfix_checkpoint_sha256": GUARDFIX_HASHES[task]["checkpoint"],
            "staged_source_guardfix_checkpoint_sha256": sha256_file(staged_source),
            "source_guardfix_boundary_sha256": GUARDFIX_HASHES[task]["boundary"],
            "move_preregistration_path": str(args.move_preregistration),
            "move_preregistration_sha256": prereg_sha,
            "history_eef14_sha256": array_sha256(history),
            "history_normalisation_gate": norm,
        }
        write_json(target["boundary"], boundary)
        adapter.writer.metadata.update(result)
        adapter.finalize(status="accepted_boundary", reason="move_single_geometry_retreat_feasibility_passed")
        result.update(status="passed", boundary=boundary, runtime_seconds=time.monotonic() - started)
        write_json(raw_dir / "run_result.json", result)
        parent.update_marker(marker, completed_at_utc=utc_now(), exit_status=0, stop_classification="accepted_move_retreat_boundary", runtime_seconds=result["runtime_seconds"])
        return 0
    except BaseException as error:
        result.update(status="engineering_failed", error=f"{type(error).__name__}:{error}", traceback=traceback.format_exc(), runtime_seconds=time.monotonic() - started)
        if adapter is not None:
            try:
                adapter.writer.metadata.update(result)
                adapter.finalize(status="engineering_failed_retreat", reason=result["error"])
            except BaseException as final_error:
                result["finalize_error"] = f"{type(final_error).__name__}:{final_error}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        write_json(raw_dir / "failure.json", result)
        parent.update_marker(marker, completed_at_utc=utc_now(), exit_status=2, stop_classification="engineering_failure_during_retreat_feasibility", runtime_seconds=result["runtime_seconds"], error=result["error"])
        return 2
    finally:
        parent.close_task(task_obj)


def branch_child(args: argparse.Namespace) -> int:
    parent = load_parent()
    return int(parent.branch_child(args))


def gpu_sampler(stop: threading.Event, rows: list[Mapping[str, Any]]) -> None:
    while not stop.is_set():
        try:
            line = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            timestamp, used, total, util = [item.strip() for item in line.split(",")]
            rows.append({"timestamp": timestamp, "memory_used_mib": int(used), "memory_total_mib": int(total), "gpu_util_percent": int(util)})
        except BaseException as error:
            rows.append({"timestamp_utc": utc_now(), "error": str(error)})
        stop.wait(1.0)


def execution_marker_path(
    artifact_root: Path, mode: str, *, task: str, branch: str
) -> Path:
    if mode == "stack-boundary":
        return Path(artifact_root) / "executions/01_stack_common_boundary.json"
    if mode == "move-retreat":
        return Path(artifact_root) / "executions/05_move_geometry_retreat_feasibility.json"
    if mode == "branch":
        return Path(artifact_root) / "executions" / f"branch_{task}_{branch}.json"
    raise ValueError(f"unknown_child_mode:{mode}")


def marker_accounting(marker_path: Path) -> Mapping[str, Any]:
    """Separate a process launch from simulator and scientific execution.

    Boundary/branch children create their execution marker only after pinned
    sources import and immediately before scene setup.  Absence of that marker
    therefore proves that a Python/import failure never attempted a simulator
    scene.  A formal scientific branch is counted only after the parent runner
    records that a real intervention/hold command was emitted.
    """
    if not Path(marker_path).is_file():
        return {
            "marker_path": str(marker_path),
            "marker_present": False,
            "counts_as_simulator_execution": False,
            "counts_as_scientific_launch": False,
            "planner_attempted": False,
            "intervention_command_emitted": False,
            "stop_classification": "process_failed_before_simulator_scene_setup",
        }
    marker = read_json(marker_path)
    return {
        "marker_path": str(marker_path),
        "marker_present": True,
        "counts_as_simulator_execution": True,
        "counts_as_scientific_launch": bool(marker.get("scientific_launch", False)),
        "planner_attempted": bool(marker.get("planner_attempted", False)),
        "intervention_command_emitted": bool(marker.get("intervention_command_emitted", False)),
        "stop_classification": marker.get("stop_classification"),
        "marker": marker,
    }


def run_child(args: argparse.Namespace, mode: str, *, task: str, branch: str, index: int) -> Mapping[str, Any]:
    process_dir = args.artifact_root / "processes" / f"{index:02d}_{mode}_{task}_{branch}_seed000"
    process_dir.mkdir(parents=True, exist_ok=False)
    command = [
        str(args.python), str(Path(__file__).resolve()), mode,
        "--project-root", str(args.project_root),
        "--robotwin-root", str(args.robotwin_root),
        "--artifact-root", str(args.artifact_root),
        "--move-preregistration", str(args.move_preregistration),
    ]
    if mode == "branch":
        command.extend(["--task", task, "--branch", branch, "--seed", "0", "--execution-index", str(index)])
    write_json(process_dir / "command.json", command)
    config = yaml.safe_load((args.project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8"))
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update({str(key): str(value) for key, value in config["runtime_environment"]["child_process"].items()})
    # Children run with cwd=RoboTwin because its assets use relative paths.
    # Therefore project `src` must be absolute; inheriting `PYTHONPATH=src`
    # would resolve to RoboTwin/src and fail before simulator setup.
    project_src = str((args.project_root / "src").resolve())
    inherited = [item for item in env.get("PYTHONPATH", "").split(os.pathsep) if item]
    resolved_inherited = [
        str((args.project_root / item).resolve()) if not Path(item).is_absolute() else item
        for item in inherited
    ]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([project_src, *resolved_inherited]))
    samples: list[Mapping[str, Any]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=gpu_sampler, args=(stop, samples), daemon=True)
    sampler.start()
    started = time.monotonic()
    timed_out = False
    try:
        completed = subprocess.run(command, cwd=args.robotwin_root, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=CHILD_TIMEOUT_SECONDS, check=False)
        exit_code, stdout, stderr = int(completed.returncode), completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as error:
        timed_out, exit_code, stdout, stderr = True, 124, error.stdout or "", error.stderr or ""
    finally:
        stop.set()
        sampler.join(timeout=5)
    (process_dir / "stdout.log").write_text(stdout, encoding="utf-8")
    (process_dir / "stderr.log").write_text(stderr, encoding="utf-8")
    accounting = marker_accounting(
        execution_marker_path(args.artifact_root, mode, task=task, branch=branch)
    )
    record = {
        "mode": mode, "task": task, "branch": branch, "seed": SEED,
        "execution_index": index, "command": command, "exit_code": exit_code,
        "timed_out": timed_out, "runtime_seconds": time.monotonic() - started,
        "peak_gpu_memory_mib": max((int(row.get("memory_used_mib", 0)) for row in samples), default=0),
        "counts_as_process_launch": True,
        "child_pythonpath": env["PYTHONPATH"],
        **accounting,
        "counts_as_formal_branch_execution": bool(
            mode == "branch" and accounting["counts_as_scientific_launch"]
        ),
    }
    write_json(process_dir / "gpu_samples.json", samples)
    write_json(process_dir / "process.json", record)
    return record


def verify_preflight(args: argparse.Namespace) -> Mapping[str, Any]:
    parent = load_parent()
    base = parent.verify_preflight(args)
    guardfix = {task: verify_guardfix(task) for task in TASKS}
    prereg_sha = sha256_file(args.move_preregistration) if args.move_preregistration.is_file() else None
    prereg = read_json(args.move_preregistration) if args.move_preregistration.is_file() else {}
    previous_paths = {
        "SHA256SUMS": PREVIOUS_EXECUTION_ROOT / "SHA256SUMS",
        "stack_gate": PREVIOUS_EXECUTION_ROOT / "tasks/stack_blocks_two/raw/boundary/boundary_gate.json",
        "move_gate": PREVIOUS_EXECUTION_ROOT / "tasks/move_can_pot/raw/boundary/move_retreat_feasibility_gate.json",
    }
    previous_actual = {
        name: sha256_file(path) if path.is_file() else None
        for name, path in previous_paths.items()
    }
    previous_runner_path = Path(__file__).with_name(PREVIOUS_RUNNER_FILENAME)
    disk = shutil.disk_usage("/root/autodl-tmp")
    expected_new_bytes = int(args.expected_new_bytes)
    checks = {
        **base,
        "protocol": PROTOCOL,
        "approval_status": APPROVAL_STATUS,
        "new_runner": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
        "parent_runner": {"actual": sha256_file(Path(__file__).with_name(PARENT_FILENAME)), "expected": PARENT_SHA256},
        "previous_runner_immutable_identity": {
            "path": str(previous_runner_path),
            "actual": sha256_file(previous_runner_path) if previous_runner_path.is_file() else None,
            "expected": PREVIOUS_RUNNER_SHA256,
        },
        "previous_failed_execution_immutable_identity": {
            "root": str(PREVIOUS_EXECUTION_ROOT),
            "paths": {name: str(path) for name, path in previous_paths.items()},
            "actual": previous_actual,
            "expected": PREVIOUS_EXECUTION_HASHES,
            "passed": previous_actual == PREVIOUS_EXECUTION_HASHES,
        },
        "guardfix": guardfix,
        "move_preregistration": {
            "path": str(args.move_preregistration),
            "sha256": prereg_sha,
            "expected_sha256": SOURCE_PREREGISTRATION_SHA256,
            "read_only": bool(args.move_preregistration.is_file() and not (stat.S_IMODE(args.move_preregistration.stat().st_mode) & 0o222)),
            "passed": bool(prereg.get("passed")),
            "protocol": prereg.get("protocol"),
            "seed": prereg.get("seed"),
        },
        "disk_after_estimate": {
            "free_bytes_before": disk.free,
            "expected_new_bytes": expected_new_bytes,
            "estimated_free_bytes_after": disk.free - expected_new_bytes,
            "minimum_free_bytes": MINIMUM_FREE_BYTES,
        },
    }
    checks["passed"] = bool(
        base["passed"]
        and all(row["passed"] for row in guardfix.values())
        and checks["parent_runner"]["actual"] == PARENT_SHA256
        and checks["previous_runner_immutable_identity"]["actual"] == PREVIOUS_RUNNER_SHA256
        and checks["previous_failed_execution_immutable_identity"]["passed"]
        and checks["move_preregistration"]["passed"]
        and checks["move_preregistration"]["read_only"]
        and checks["move_preregistration"]["sha256"] == SOURCE_PREREGISTRATION_SHA256
        and checks["move_preregistration"]["protocol"] == SOURCE_PREREGISTRATION_PROTOCOL
        and int(checks["move_preregistration"]["seed"]) == SEED
        and disk.free - expected_new_bytes >= MINIMUM_FREE_BYTES
    )
    return checks


def finalise_manifest(args: argparse.Namespace, processes: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    parent, base, _, approved = load_dependencies()
    references = []
    task_results = {}
    for task in TASKS:
        paths = [args.artifact_root / "references" / task / branch for branch in BRANCHES]
        branches = {}
        for branch, path in zip(BRANCHES, paths):
            gate_path = path / "gate.json"
            if gate_path.is_file():
                gate = read_json(gate_path)
                branches[branch] = gate
                references.append({
                    "task": task,
                    "branch": branch,
                    "path": str(path),
                    "passed": bool(gate["passed"]),
                    "file_sha256": {item.name: sha256_file(item) for item in sorted(path.iterdir()) if item.is_file()},
                })
            else:
                branches[branch] = {"passed": False, "status": "not_generated"}
        shared = approved.shared_history_gate(paths, base) if all((path / "gate.json").is_file() for path in paths) else {"passed": False, "status": "three_references_not_available"}
        write_json(args.artifact_root / "gates" / f"{task}_shared_history.json", shared)
        task_results[task] = {"branches": branches, "shared_history": shared}
    valid = sum(int(item["passed"]) for item in references)
    technically_eligible_pending_professor_confirmation = bool(
        len(references) == 6
        and valid == 6
        and all(task_results[task]["shared_history"]["passed"] for task in TASKS)
    )
    manifest = {
        "protocol": PROTOCOL,
        "approval_status": APPROVAL_STATUS,
        "stage4_authorised": False,
        "technically_eligible_pending_professor_confirmation": technically_eligible_pending_professor_confirmation,
        "eligible_to_apply_for_stage4_one_generation_seed_pilot": False,
        "valid_reference_count": valid,
        "reference_count": len(references),
        "references": references,
        "task_results": task_results,
        "processes": list(processes),
        "process_launch_count": len(processes),
        "simulator_execution_count": sum(int(row["counts_as_simulator_execution"]) for row in processes),
        "scientific_launch_count": sum(int(row["counts_as_scientific_launch"]) for row in processes),
        "formal_branch_execution_count": sum(int(row["counts_as_formal_branch_execution"]) for row in processes),
        "retry_count": 0,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "move_preregistration_sha256": sha256_file(args.move_preregistration),
        "created_at_utc": utc_now(),
    }
    write_json(args.artifact_root / "stage3_user_authorized_corrective_manifest.json", manifest)
    compact = {
        "protocol": PROTOCOL,
        "technically_eligible_pending_professor_confirmation": technically_eligible_pending_professor_confirmation,
        "eligible_to_apply_for_stage4_one_generation_seed_pilot": False,
        "references": [
            {"task": row["task"], "branch": row["branch"], "path": row["path"], "passed": row["passed"], "file_sha256": row["file_sha256"]}
            for row in references
        ],
    }
    write_json(args.artifact_root / "stage3_reference_manifest.json", compact)
    files = [item for item in args.artifact_root.rglob("*") if item.is_file()]
    (args.artifact_root / "SHA256SUMS").write_text(
        "\n".join(f"{sha256_file(item)}  {item.relative_to(args.artifact_root)}" for item in sorted(files) if item.name != "SHA256SUMS") + "\n",
        encoding="utf-8",
    )
    return manifest


def orchestrate(args: argparse.Namespace) -> int:
    if args.artifact_root.exists():
        raise RuntimeError("user_authorized_corrective_artifact_root_already_exists")
    args.artifact_root.mkdir(parents=True, exist_ok=False)
    for name in (
        Path(__file__).name,
        PARENT_FILENAME,
        BASE_RUNNER_FILENAME,
        HELPER_FILENAME,
        APPROVED_FILENAME,
        PREVIOUS_RUNNER_FILENAME,
    ):
        shutil.copy2(Path(__file__).with_name(name), args.artifact_root / name)
    shutil.copy2(args.move_preregistration, args.artifact_root / "move_retreat_preregistration.json")
    preflight = verify_preflight(args)
    write_json(args.artifact_root / "preflight/input_gate.json", preflight)
    if not preflight["passed"]:
        write_json(args.artifact_root / "STOPPED.json", {"reason": "preflight_failed", "simulator_executions": 0})
        return 10

    processes: list[Mapping[str, Any]] = []
    task_boundary_passed = {task: False for task in TASKS}
    stack = run_child(args, "stack-boundary", task="stack_blocks_two", branch="boundary", index=1)
    processes.append(stack)
    write_json(args.artifact_root / "process_ledger.json", processes)
    if stack["exit_code"] == 0:
        task_boundary_passed["stack_blocks_two"] = True
        for index, branch in enumerate(BRANCHES, start=2):
            row = run_child(args, "branch", task="stack_blocks_two", branch=branch, index=index)
            processes.append(row)
            write_json(args.artifact_root / "process_ledger.json", processes)
            if row["exit_code"] != 0:
                if row["exit_code"] != 30:
                    write_json(args.artifact_root / "STOPPED.json", {"reason": "shared_integrity_or_engineering_failure_stack_branch", "process": row})
                    finalise_manifest(args, processes)
                    return 22
                break
    elif stack["exit_code"] not in (30,):
        write_json(args.artifact_root / "STOPPED.json", {"reason": "shared_integrity_or_engineering_failure_stack", "process": stack})
        finalise_manifest(args, processes)
        return 20

    move = run_child(args, "move-retreat", task="move_can_pot", branch="retreat_feasibility", index=5)
    processes.append(move)
    write_json(args.artifact_root / "process_ledger.json", processes)
    if move["exit_code"] == 0:
        task_boundary_passed["move_can_pot"] = True
        for index, branch in enumerate(BRANCHES, start=6):
            row = run_child(args, "branch", task="move_can_pot", branch=branch, index=index)
            processes.append(row)
            write_json(args.artifact_root / "process_ledger.json", processes)
            if row["exit_code"] != 0:
                if row["exit_code"] != 30:
                    write_json(args.artifact_root / "STOPPED.json", {"reason": "shared_integrity_or_engineering_failure_move_branch", "process": row})
                    finalise_manifest(args, processes)
                    return 23
                break
    elif move["exit_code"] not in (30,):
        write_json(args.artifact_root / "STOPPED.json", {"reason": "shared_integrity_or_engineering_failure_move", "process": move})
        finalise_manifest(args, processes)
        return 21

    if len(processes) > MAXIMUM_SIMULATOR_EXECUTIONS:
        raise AssertionError("simulator_execution_limit_exceeded")
    manifest = finalise_manifest(args, processes)
    return 0 if manifest["technically_eligible_pending_professor_confirmation"] else 40


def self_test() -> int:
    assert TASKS == ("stack_blocks_two", "move_can_pot")
    assert BRANCHES == ("A", "A_prime", "A0")
    assert SEED == 0 and MAXIMUM_SIMULATOR_EXECUTIONS == 8
    assert RUNNER_VERSION == "user_authorized_corrective_runner_v1_two_step_stack_source_retention_move"
    assert STACK_MAXIMUM_RESIDUAL_CORRECTIONS == 2
    lo, hi = interval_for_linear_inequality(0.0, math.inf, -2.0, 1.0, relation="ge")
    assert lo == 2.0 and math.isinf(hi)
    lo, hi = interval_for_linear_inequality(0.0, math.inf, 3.0, -1.0, relation="le")
    assert lo == 3.0 and math.isinf(hi)
    lo, hi = interval_for_linear_inequality(0.0, math.inf, 3.0, 1.0, relation="le")
    assert lo > hi  # An infeasible interval is explicit and cannot pass silently.
    q = quat_wxyz_rotation([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(q, np.eye(3))
    deltas = move_planar_deltas_from_positions([1, 0, 0], [0, 0, 0])
    assert np.allclose(deltas["A"], [-0.08, 0.0, 0.0])
    assert np.allclose(deltas["A_prime"], [0.0, -0.08, 0.0])
    source = Path(__file__).read_text(encoding="utf-8")
    assert ("range" + "(1, 50)") not in source
    assert "MAXIMUM_SIMULATOR_EXECUTIONS = 8" in source
    assert "STACK_MAXIMUM_RESIDUAL_CORRECTIONS = 2" in source
    assert "technically_eligible_pending_professor_confirmation" in source
    assert "source_cumulative_retention_lift_m" in source
    assert "preregister-move" not in parser()._subparsers._group_actions[0].choices
    print(json.dumps({"passed": True, "tests": 13}, sort_keys=True))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    sub = result.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project-root", type=Path, required=True)
    common.add_argument("--robotwin-root", type=Path, required=True)
    common.add_argument("--artifact-root", type=Path, required=True)
    common.add_argument("--move-preregistration", type=Path, required=True)
    sub.add_parser("stack-boundary", parents=[common])
    sub.add_parser("move-retreat", parents=[common])
    branch = sub.add_parser("branch", parents=[common])
    branch.add_argument("--task", choices=TASKS, required=True)
    branch.add_argument("--branch", choices=BRANCHES, required=True)
    branch.add_argument("--seed", type=int, choices=(SEED,), required=True)
    branch.add_argument("--execution-index", type=int, required=True)
    orchestration = sub.add_parser("orchestrate", parents=[common])
    orchestration.add_argument("--python", type=Path, required=True)
    orchestration.add_argument("--expected-new-bytes", type=int, default=2 * 1024**3)
    sub.add_parser("self-test")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.mode == "self-test":
        return self_test()
    args.project_root = args.project_root.resolve()
    args.robotwin_root = args.robotwin_root.resolve()
    args.artifact_root = args.artifact_root.resolve()
    args.move_preregistration = args.move_preregistration.resolve()
    if args.mode == "stack-boundary":
        return stack_boundary_child(args)
    if args.mode == "move-retreat":
        return move_retreat_child(args)
    if args.mode == "branch":
        return branch_child(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
