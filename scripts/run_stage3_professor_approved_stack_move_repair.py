#!/usr/bin/env python3
"""User-authorised Stage 3 Stack/Move state-repair runner.

The professor-approved scientific part remains RoboTwin's standard endpoint
planner for Stack Blocks Two and Move Can Pot.  This independent runner only
implements the separately approved simulator-state repair:

* Stack seed 0: create one new common post-grasp boundary after a fixed
  +0.001 m inactive-right world-y stabilisation and an exact red/green centre-z
  pre-alignment to +0.05 m, then execute A/A_prime/A0 once each.
* Move: screen seeds 1..49 in that fixed order using simulator evidence only;
  freeze the first fully visible stable post-grasp boundary, then execute
  A/A_prime/A0 once each.

It never imports or runs BWM, SAM2, Wan2.2, or Stage 4.  Old artifacts and
frozen runners are hash-pinned inputs and are never modified.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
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


PROTOCOL = "professor_approved_endpoint_user_authorised_state_repair_v1_20260901"
APPROVAL_STATUS = {
    "standard_endpoint_planner": "professor_approved_20260831",
    "state_repair": "user_authorised_20260901_after_cpu_diagnosis",
    "stage4": "not_authorised",
}
SCIENTIFIC_LABEL = "controlled_technical_validity_diagnostic"
TASKS = ("stack_blocks_two", "move_can_pot")
BRANCHES = ("A", "A_prime", "A0")
STACK_SEED = 0
MOVE_SEEDS = tuple(range(1, 50))
HISTORY_FRAMES = 9
REFERENCE_FRAMES = 141
TPG_LOCAL = 8
TE_LOCAL = 140
FUTURE_FRAMES = 132
CHILD_TIMEOUT_SECONDS = 600
MINIMUM_FREE_BYTES = 8 * 1024**3

STACK_INACTIVE_RIGHT_Y_DELTA_M = 0.001
STACK_RED_GREEN_CENTER_Z_GOAL_M = 0.05
STACK_A_OFFSET_M = 0.01
STACK_APRIME_OFFSET_M = 0.07
MOVE_DISTANCE_M = 0.08
MOVE_A_ANGLE_DEGREES = 0.0
MOVE_APRIME_ANGLE_DEGREES = 90.0
STACK_NEAR_MISS_CLEARANCE_M = 0.005

BASE_RUNNER_FILENAME = "run_stage3_postgrasp_pilot.py"
BASE_RUNNER_SHA256 = "429f8f5e7c9c4311867c6b59d9420494e5e117556187802855386d54968dfa3a"
HELPER_FILENAME = "run_stage3_provisional_standard_endpoint_v3.py"
HELPER_SHA256 = "847a51a5131b935c1a279a9f99f56e65051eb1c3a3f600168fa199d5a6df9957"
APPROVED_FILENAME = "run_stage3_professor_approved_two_task_endpoint_pilot.py"
APPROVED_SHA256 = "bf13644c1a4389e02c60841fd6a055920ce7655be02a185bafa673ea6d9ab9dd"
CONFIG_SHA256 = "6e5c62760536ca8c4b885d891410acedd830a579298fe70dab1f3db750a9a771"

GUARDFIX_ROOT = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_postgrasp_stack_move_boundary_planonly_v21_guardfix_seed000_20260825_02"
)
GUARDFIX_STACK_CHECKPOINT_SHA256 = (
    "52eb2cd17fe134239765047903334cc5b3308c98ead357dd649e594e919e98f6"
)
GUARDFIX_STACK_BOUNDARY_SHA256 = (
    "3f2a095a7561644da4518d89fc9cf22b12c0639b33dd73cf3cabfb3f3a4608e3"
)
RECOVERY_BASELINE = Path(
    "/root/autodl-tmp/stage3/baselines/"
    "professor_approved_recovery_baseline_20260901_02"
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


def load_dependencies() -> tuple[Any, Any, Any]:
    return (
        load_pinned(BASE_RUNNER_FILENAME, BASE_RUNNER_SHA256, "repair_base_v21"),
        load_pinned(HELPER_FILENAME, HELPER_SHA256, "repair_helper_v3"),
        load_pinned(APPROVED_FILENAME, APPROVED_SHA256, "repair_approved_endpoint"),
    )


def stack_common_targets(
    right_pose_wxyz: np.ndarray,
    active_pose_wxyz: np.ndarray,
    red_position_xyz: np.ndarray,
    green_position_xyz: np.ndarray,
) -> Mapping[str, Any]:
    right = np.asarray(right_pose_wxyz, dtype=np.float64)
    active = np.asarray(active_pose_wxyz, dtype=np.float64)
    red = np.asarray(red_position_xyz, dtype=np.float64)
    green = np.asarray(green_position_xyz, dtype=np.float64)
    if right.shape != (7,) or active.shape != (7,) or red.shape != (3,) or green.shape != (3,):
        raise ValueError("stack_common_target_shape")
    if not all(np.isfinite(item).all() for item in (right, active, red, green)):
        raise ValueError("stack_common_target_nonfinite")
    right_target = right.copy()
    right_target[1] += STACK_INACTIVE_RIGHT_Y_DELTA_M
    active_target = active.copy()
    current_gap = float(red[2] - green[2])
    active_target[2] += STACK_RED_GREEN_CENTER_Z_GOAL_M - current_gap
    return {
        "right_target_pose_wxyz": right_target,
        "active_target_pose_wxyz": active_target,
        "red_green_center_z_before_m": current_gap,
        "red_green_center_z_goal_m": STACK_RED_GREEN_CENTER_Z_GOAL_M,
        "active_world_z_delta_m": STACK_RED_GREEN_CENTER_Z_GOAL_M - current_gap,
        "inactive_right_world_y_delta_m": STACK_INACTIVE_RIGHT_Y_DELTA_M,
    }


def mask_metrics(mask: np.ndarray, target_ids: set[int]) -> Mapping[str, Any]:
    array = np.asarray(mask)
    ys, xs = np.where(np.isin(array, sorted(target_ids)))
    if not len(xs):
        return {
            "area_px": 0,
            "centroid_xy": None,
            "bbox_xyxy": None,
            "border_touch": False,
            "border_sides": [],
        }
    height, width = array.shape
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    sides = []
    if bbox[0] == 0:
        sides.append("left")
    if bbox[1] == 0:
        sides.append("top")
    if bbox[2] == width - 1:
        sides.append("right")
    if bbox[3] == height - 1:
        sides.append("bottom")
    return {
        "area_px": int(len(xs)),
        "centroid_xy": [float(xs.mean()), float(ys.mean())],
        "bbox_xyxy": bbox,
        "border_touch": bool(sides),
        "border_sides": sides,
    }


def project_pose(pose_wxyz: np.ndarray, intrinsic: np.ndarray, extrinsic: np.ndarray) -> np.ndarray:
    point = np.concatenate([np.asarray(pose_wxyz[:3], dtype=np.float64), [1.0]])
    camera = np.asarray(extrinsic, dtype=np.float64) @ point
    pixel = np.asarray(intrinsic, dtype=np.float64) @ camera
    if not np.isfinite(pixel).all() or abs(float(pixel[2])) <= 1e-12:
        raise ValueError("projection_invalid_depth")
    return pixel[:2] / pixel[2]


def translated_bbox_inside_image(
    bbox_xyxy: Sequence[float], pixel_shift_xy: Sequence[float], *, width: int, height: int
) -> Mapping[str, Any]:
    bbox = np.asarray(bbox_xyxy, dtype=np.float64)
    shift = np.asarray(pixel_shift_xy, dtype=np.float64)
    translated = bbox + np.asarray([shift[0], shift[1], shift[0], shift[1]])
    passed = bool(
        translated[0] > 0.0
        and translated[1] > 0.0
        and translated[2] < width - 1
        and translated[3] < height - 1
    )
    return {"passed": passed, "translated_bbox_xyxy": translated.tolist()}


def move_planar_deltas(task_obj: Any) -> Mapping[str, np.ndarray]:
    can = np.asarray(task_obj.can.get_pose().p[:2], dtype=np.float64)
    pot = np.asarray(task_obj.pot.get_pose().p[:2], dtype=np.float64)
    direction = pot - can
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        raise RuntimeError("move_can_to_pot_direction_degenerate")
    direction /= norm
    perpendicular = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    return {
        "A": direction * MOVE_DISTANCE_M,
        "A_prime": perpendicular * MOVE_DISTANCE_M,
        "A0": np.zeros(2, dtype=np.float64),
    }


def exact_history_eef14(raw_dir: Path, history_start: int, tpg: int) -> np.ndarray:
    from bwm_smoke.conversion import ConversionContract, convert_robotwin_eef14

    with h5py.File(Path(raw_dir) / "sidecar.hdf5", "r") as h5:
        left = np.asarray(h5["frames/eef/left_pose_wxyz"][history_start : tpg + 1])
        right = np.asarray(h5["frames/eef/right_pose_wxyz"][history_start : tpg + 1])
        lg = np.asarray(h5["frames/eef/left_gripper"][history_start : tpg + 1])
        rg = np.asarray(h5["frames/eef/right_gripper"][history_start : tpg + 1])
    values = convert_robotwin_eef14(
        left, lg, right, rg, contract=ConversionContract()
    ).astype(np.float32, copy=False)
    if values.shape != (HISTORY_FRAMES, 14):
        raise RuntimeError("history_eef14_not_9x14")
    return values


def zero_clipping_gate(values: np.ndarray, base: Any) -> Mapping[str, Any]:
    array = np.asarray(values, dtype=np.float32)
    p01, p99 = base.stat_arrays()
    finite = bool(np.isfinite(array).all())
    below = array < p01[None, :]
    above = array > p99[None, :]
    counts = np.sum(below | above, axis=0)
    return {
        "passed": bool(finite and int(counts.sum()) == 0),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "finite": finite,
        "p01": p01.tolist(),
        "p99": p99.tolist(),
        "minimum": np.nanmin(array, axis=0).tolist(),
        "maximum": np.nanmax(array, axis=0).tolist(),
        "minimum_margin": np.minimum(array - p01[None, :], p99[None, :] - array).min(axis=0).tolist(),
        "clipped_count_per_dimension": counts.astype(int).tolist(),
        "clipped_total": int(counts.sum()),
    }


def boundary_source(root: Path, task: str) -> Mapping[str, Path]:
    task_root = Path(root) / "tasks" / task
    return {
        "task_root": task_root,
        "raw": task_root / "raw" / "boundary",
        "checkpoint": task_root / "checkpoint" / "physx_boundary.pack",
        "boundary": task_root / "checkpoint" / "boundary.json",
    }


def source_identity(root: Path, task: str) -> Mapping[str, Any]:
    source = boundary_source(root, task)
    missing = [str(path) for key, path in source.items() if key != "task_root" and not path.exists()]
    if missing:
        return {"passed": False, "missing": missing, "source": source}
    boundary = read_json(source["boundary"])
    checks = {
        "task": boundary.get("task") == task,
        "checkpoint": sha256_file(source["checkpoint"]) == boundary.get("physx_checkpoint_sha256"),
        "actor_map": sha256_file(source["raw"] / "actor_id_map.json") == boundary.get("actor_id_map_sha256"),
        "history_frames": int(boundary.get("t_pg_global", -1)) - int(boundary.get("history_start_global", -1)) + 1 == HISTORY_FRAMES,
        "protocol": boundary.get("protocol") == PROTOCOL,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "source": source,
        "boundary": boundary,
        "hashes": {
            "checkpoint": sha256_file(source["checkpoint"]),
            "boundary": sha256_file(source["boundary"]),
            "actor_id_map": sha256_file(source["raw"] / "actor_id_map.json"),
            "sidecar": sha256_file(source["raw"] / "sidecar.hdf5"),
            "commands": sha256_file(source["raw"] / "commands.jsonl"),
            "contacts": sha256_file(source["raw"] / "contacts.jsonl"),
        },
    }


def actor_map_strict_equal(task_obj: Any, raw_dir: Path) -> bool:
    from bwm_smoke.robotwin_sidecar_adapter import build_actor_id_map

    return build_actor_id_map(task_obj.scene) == read_json(Path(raw_dir) / "actor_id_map.json")


def initialise_marker(path: Path, *, index: int, task: str, branch: str, seed: int) -> None:
    write_json(
        path,
        {
            "execution_index": index,
            "task": task,
            "branch": branch,
            "seed": seed,
            "launched_at_utc": utc_now(),
            "counts_as_simulator_execution": True,
            "planner_attempted": False,
            "intervention_command_emitted": False,
            "scientific_launch": False,
            "protocol": PROTOCOL,
            "approval_status": APPROVAL_STATUS,
        },
    )


def update_marker(path: Path, **values: Any) -> None:
    record = read_json(path)
    record.update(values)
    write_json(path, record)


def make_adapter(task_obj: Any, raw_dir: Path, task: str, branch: str, seed: int, base: Any, config: Mapping[str, Any]) -> tuple[Any, Any, str, Any]:
    from bwm_smoke.robotwin_sidecar_adapter import RoboTwinSidecarAdapter, actor_source_ids
    import bwm_smoke.stage3_execution as stage3

    related = stage3._related_actors(task_obj, task)
    active_obj = stage3._arm_tag(task_obj, task)
    active = str(active_obj)
    identity = stage3._robot_body_identity(task_obj.robot)
    metadata = {
        "task": task,
        "branch": branch,
        "seed": seed,
        "active_arm": active,
        "active_gripper_body_names": base.active_gripper_names(task_obj, active),
        "related_actor_ids": {name: list(actor_source_ids(actor)) for name, actor in related.items()},
        "related_actor_scene_names": {name: actor.get_name() for name, actor in related.items()},
        "robot_gripper_body_names": list(task_obj.robot.gripper_name),
        "robot_body_names": identity["names"],
        "robot_body_actor_ids": identity["actor_ids"],
        "protocol": PROTOCOL,
        "approval_status": APPROVAL_STATUS,
        "scientific_label": SCIENTIFIC_LABEL,
    }
    adapter = RoboTwinSidecarAdapter(
        task_obj,
        raw_dir,
        related_actor_sources=related,
        metadata=metadata,
        physics_hz=base.PHYSICS_HZ,
        sample_hz=base.SAMPLE_HZ,
        compression_level=int(config["logging"]["hdf5_compression_level"]),
    )
    task_obj.take_dense_action = adapter.take_dense_action
    return adapter, metadata, active, active_obj


def standard_endpoint_once(task_obj: Any, arm_obj: Any, target_pose: np.ndarray) -> Mapping[str, Any]:
    action = task_obj.move_to_pose(arm_tag=arm_obj, target_pose=np.asarray(target_pose, dtype=np.float64))
    planned = bool(task_obj.plan_success and action is not None)
    moved = bool(task_obj.move(action)) if planned else False
    return {
        "planner_succeeded": planned,
        "movement_succeeded": moved,
        "plan_success_after_move": bool(task_obj.plan_success),
        "action_python_type": type(action).__name__,
        "move_call_count": 1 if planned else 0,
    }


def close_task(task_obj: Any | None) -> None:
    if task_obj is not None:
        try:
            task_obj.close_env()
        except BaseException:
            pass


def stack_boundary_child(args: argparse.Namespace) -> int:
    base, _, _ = load_dependencies()
    import bwm_smoke.stage3_execution as stage3

    root = args.artifact_root
    task = "stack_blocks_two"
    seed = STACK_SEED
    source_root = GUARDFIX_ROOT / "tasks" / task
    source_raw = source_root / "raw" / "boundary_plan_only"
    source_checkpoint = source_root / "checkpoint" / "physx_boundary.pack"
    source_boundary = source_root / "checkpoint" / "boundary.json"
    if sha256_file(source_checkpoint) != GUARDFIX_STACK_CHECKPOINT_SHA256:
        raise RuntimeError("guardfix_stack_checkpoint_hash_mismatch")
    if sha256_file(source_boundary) != GUARDFIX_STACK_BOUNDARY_SHA256:
        raise RuntimeError("guardfix_stack_boundary_hash_mismatch")
    old_boundary = read_json(source_boundary)
    target = boundary_source(root, task)
    raw_dir = target["raw"]
    marker = root / "executions/01_stack_blocks_two_boundary.json"
    if raw_dir.exists() or target["checkpoint"].exists() or marker.exists():
        raise RuntimeError("stack_boundary_output_exists")
    initialise_marker(marker, index=1, task=task, branch="boundary", seed=seed)
    task_obj = None
    adapter = None
    started = time.monotonic()
    result: dict[str, Any] = {"task": task, "seed": seed, "protocol": PROTOCOL, "started_at_utc": utc_now()}
    try:
        config = yaml.safe_load((args.project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8"))
        # The frozen comparator resolves the restored checkpoint relative to
        # the new raw suffix.  Stage the already hash-verified source bytes at
        # that exact path before invoking it; preserve those bytes separately
        # when the newly stabilised boundary is packed below.
        target["checkpoint"].parent.mkdir(parents=True, exist_ok=False)
        shutil.copy2(source_checkpoint, target["checkpoint"])
        write_json(
            target["checkpoint"].parent / "source_checkpoint_provenance.json",
            {
                "source_path": str(source_checkpoint),
                "source_sha256": GUARDFIX_STACK_CHECKPOINT_SHA256,
                "staged_sha256": sha256_file(target["checkpoint"]),
                "purpose": "frozen_checkpoint_restore_comparator_input",
            },
        )
        task_obj, _ = stage3._load_robotwin_task(args.robotwin_root, task, seed, config)
        if not actor_map_strict_equal(task_obj, source_raw):
            raise RuntimeError("stack_guardfix_actor_map_mismatch")
        task_obj.scene.get_physx_system().unpack(source_checkpoint.read_bytes())
        held_old = base.held_from_json(old_boundary["held_low_level_state"])
        task_obj.robot.set_arm_joints(held_old.left_arm_position, np.zeros_like(held_old.left_arm_position), "left")
        task_obj.robot.set_arm_joints(held_old.right_arm_position, np.zeros_like(held_old.right_arm_position), "right")
        task_obj.robot.set_gripper(held_old.left_gripper_drive_target, "left", 0.0)
        task_obj.robot.set_gripper(held_old.right_gripper_drive_target, "right", 0.0)
        adapter, meta, active, active_obj = make_adapter(task_obj, raw_dir, task, "boundary", seed, base, config)
        base.flush_adapter(adapter)
        restore = base.checkpoint_restore_gate(source_raw, raw_dir, old_boundary, config)
        write_json(raw_dir / "source_checkpoint_restore_gate.json", restore)
        if not restore["passed"]:
            raise RuntimeError(f"stack_guardfix_restore_failed:{restore['reasons']}")
        right_pose = np.asarray(task_obj.robot.get_right_ee_pose(), dtype=np.float64)
        active_pose = np.asarray(task_obj.get_arm_pose(arm_tag=active_obj), dtype=np.float64)
        targets = stack_common_targets(
            right_pose,
            active_pose,
            np.asarray(task_obj.block1.get_pose().p, dtype=np.float64),
            np.asarray(task_obj.block2.get_pose().p, dtype=np.float64),
        )
        write_json(raw_dir / "stack_common_boundary_targets.json", targets)
        arm_type = type(active_obj)
        right_result = standard_endpoint_once(task_obj, arm_type("right"), targets["right_target_pose_wxyz"])
        active_result = standard_endpoint_once(task_obj, active_obj, targets["active_target_pose_wxyz"])
        write_json(raw_dir / "stack_common_boundary_execution.json", {"right_stabilisation": right_result, "active_z_prealignment": active_result})
        if not (right_result["movement_succeeded"] and active_result["movement_succeeded"]):
            raise RuntimeError("stack_common_boundary_motion_failed")
        history_start = int(adapter.clock.next_frame_index)
        tpg = history_start + HISTORY_FRAMES - 1
        held = adapter.freeze_low_level_state()
        adapter.hold_until_frame(held, tpg, gripper_hold_mode="preserve_drive_target")
        base.flush_adapter(adapter)
        gate = base.history_boundary_gate(raw_dir, meta, "red_block", history_start, tpg, held)
        retention_reasons = [
            reason
            for reason in gate["reasons"]
            if str(reason).startswith("retention_lift_below_existing_gate:")
        ]
        if retention_reasons:
            # This adapter starts at the already verified post-grasp guard-fix
            # checkpoint, so frame zero is not the task reset.  Retention lift
            # remains inherited from the hash-pinned source boundary; the new
            # history still has to pass live contact and relative-pose gates.
            if float(old_boundary.get("retention_lift_m", 0.0)) < 0.03:
                raise RuntimeError("guardfix_source_retention_lift_not_verified")
            gate["reasons"] = [
                reason for reason in gate["reasons"] if reason not in retention_reasons
            ]
            gate["retention_lift_m"] = float(old_boundary["retention_lift_m"])
            gate["retention_lift_evidence_source"] = {
                "kind": "hash_pinned_guardfix_postgrasp_boundary",
                "boundary_sha256": GUARDFIX_STACK_BOUNDARY_SHA256,
                "live_new_history_target_gripper_contact_still_required": True,
            }
        current_gap = float(task_obj.block1.get_pose().p[2] - task_obj.block2.get_pose().p[2])
        gate["red_green_center_z_after_m"] = current_gap
        gate["red_green_center_z_error_m"] = abs(current_gap - STACK_RED_GREEN_CENTER_Z_GOAL_M)
        if gate["red_green_center_z_error_m"] > base.POSITION_RESTORE_TOLERANCE_M:
            gate["reasons"].append(f"stack_common_z_alignment_error:{gate['red_green_center_z_error_m']}")
        history = exact_history_eef14(raw_dir, history_start, tpg)
        norm = zero_clipping_gate(history, base)
        write_json(raw_dir / "history_normalisation_gate.json", norm)
        if not norm["passed"]:
            gate["reasons"].append("stack_history_normalisation_clipping")
        # The common boundary must remain free of red-green physical contact.
        actor_map = read_json(raw_dir / "actor_id_map.json")
        red_ids = set(int(v) for v in meta["related_actor_ids"]["red_block"])
        green_ids = set(int(v) for v in meta["related_actor_ids"]["green_block"])
        red_green_impulses = []
        for row in load_lines(raw_dir / "contacts.jsonl"):
            ids = {int(row["body0_actor_id"]), int(row["body1_actor_id"])}
            if ids & red_ids and ids & green_ids:
                red_green_impulses.append(float(np.linalg.norm(np.asarray(row.get("impulse", [0, 0, 0])))))
        max_rg = max(red_green_impulses, default=0.0)
        gate["maximum_red_green_impulse_before_boundary"] = max_rg
        if max_rg > 0.0:
            gate["reasons"].append("stack_red_green_contact_before_branch")
        gate["passed"] = not gate["reasons"]
        write_json(raw_dir / "boundary_gate.json", gate)
        if not gate["passed"]:
            raise RuntimeError(f"stack_new_boundary_failed:{gate['reasons']}")
        staged_source = target["checkpoint"].parent / "source_guardfix_physx_boundary.pack"
        if sha256_file(target["checkpoint"]) != GUARDFIX_STACK_CHECKPOINT_SHA256:
            raise RuntimeError("staged_guardfix_checkpoint_changed_before_new_pack")
        os.replace(target["checkpoint"], staged_source)
        target["checkpoint"].write_bytes(task_obj.scene.get_physx_system().pack())
        boundary = {
            **gate,
            "protocol": PROTOCOL,
            "approval_status": APPROVAL_STATUS,
            "task": task,
            "seed": seed,
            "active_arm": active,
            "active_gripper_body_names": meta["active_gripper_body_names"],
            "held_low_level_state": base.held_to_json(held),
            "physx_checkpoint_sha256": sha256_file(target["checkpoint"]),
            "physx_checkpoint_size_bytes": target["checkpoint"].stat().st_size,
            "actor_id_map_sha256": sha256_file(raw_dir / "actor_id_map.json"),
            "source_guardfix_checkpoint_sha256": GUARDFIX_STACK_CHECKPOINT_SHA256,
            "preserved_source_guardfix_checkpoint_path": str(staged_source),
            "preserved_source_guardfix_checkpoint_sha256": sha256_file(staged_source),
            "source_guardfix_boundary_sha256": GUARDFIX_STACK_BOUNDARY_SHA256,
            "common_boundary_targets": jsonable(targets),
            "common_boundary_execution": {"right_stabilisation": right_result, "active_z_prealignment": active_result},
            "history_eef14_sha256": array_sha256(history),
            "history_normalisation_gate": norm,
            "actor_map_snapshot": actor_map,
        }
        write_json(target["boundary"], boundary)
        adapter.writer.metadata.update(result)
        adapter.finalize(status="accepted_boundary", reason="stack_new_shared_boundary_passed")
        result.update(status="passed", runtime_seconds=time.monotonic() - started, boundary=boundary)
        write_json(raw_dir / "run_result.json", result)
        update_marker(marker, completed_at_utc=utc_now(), exit_status=0, stop_classification="accepted_shared_boundary", runtime_seconds=result["runtime_seconds"])
        return 0
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}:{error}", traceback=traceback.format_exc(), runtime_seconds=time.monotonic() - started)
        if adapter is not None:
            try:
                adapter.writer.metadata.update(result)
                adapter.finalize(status="failed_boundary", reason=result["error"])
            except BaseException as final_error:
                result["finalize_error"] = f"{type(final_error).__name__}:{final_error}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        write_json(raw_dir / "failure.json", result)
        update_marker(marker, completed_at_utc=utc_now(), exit_status=2, stop_classification="shared_boundary_failed", runtime_seconds=result["runtime_seconds"], error=result["error"])
        return 2
    finally:
        close_task(task_obj)


def move_screen_child(args: argparse.Namespace) -> int:
    base, _, _ = load_dependencies()
    import bwm_smoke.stage3_execution as stage3

    task = "move_can_pot"
    seed = int(args.seed)
    if seed not in MOVE_SEEDS:
        raise ValueError("move_screen_seed_outside_registered_range")
    seed_root = args.artifact_root / "screening" / task / f"seed_{seed:03d}"
    raw_dir = seed_root / "raw"
    marker = args.artifact_root / "executions" / f"move_screen_seed_{seed:03d}.json"
    if raw_dir.exists() or marker.exists():
        raise RuntimeError("move_screen_output_exists")
    initialise_marker(marker, index=seed, task=task, branch="screen", seed=seed)
    task_obj = None
    adapter = None
    started = time.monotonic()
    result: dict[str, Any] = {"task": task, "seed": seed, "protocol": PROTOCOL, "started_at_utc": utc_now()}
    try:
        config = yaml.safe_load((args.project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8"))
        task_obj, _ = stage3._load_robotwin_task(args.robotwin_root, task, seed, config)
        adapter, meta, active, active_obj = make_adapter(task_obj, raw_dir, task, "screen", seed, base, config)
        base.flush_adapter(adapter)
        planned_arm, actions = stage3._grasp_action_sequence(task_obj, task, active_obj)
        if not task_obj.move((planned_arm, actions)) or not task_obj.plan_success:
            raise RuntimeError("move_screen_official_grasp_failed")
        lift = task_obj.move_by_displacement(
            arm_tag=active_obj,
            y=float(config["tasks"][task]["shared_initial_retreat_y_m"]),
            z=float(config["tasks"][task]["shared_initial_lift_m"]),
            move_axis="world",
        )
        if not task_obj.move(lift) or not task_obj.plan_success:
            raise RuntimeError("move_screen_retention_motion_failed")
        history_start = int(adapter.clock.next_frame_index)
        tpg = history_start + HISTORY_FRAMES - 1
        held = adapter.freeze_low_level_state()
        adapter.hold_until_frame(held, tpg, gripper_hold_mode="preserve_drive_target")
        base.flush_adapter(adapter)
        gate = base.history_boundary_gate(raw_dir, meta, "can", history_start, tpg, held)
        with h5py.File(raw_dir / "sidecar.hdf5", "r") as h5:
            masks = np.asarray(h5["frames/actor_id_mask/head_camera"][history_start : tpg + 1])
        target_ids = set(int(v) for v in meta["related_actor_ids"]["can"])
        metrics = [mask_metrics(mask, target_ids) for mask in masks]
        gate["target_mask_metrics"] = metrics
        border_frames = [index for index, item in enumerate(metrics) if item["border_touch"]]
        empty_frames = [index for index, item in enumerate(metrics) if item["area_px"] <= 0]
        if border_frames:
            gate["reasons"].append(f"move_history_border_touch_frames:{border_frames}")
        if empty_frames:
            gate["reasons"].append(f"move_history_empty_mask_frames:{empty_frames}")
        history = exact_history_eef14(raw_dir, history_start, tpg)
        norm = zero_clipping_gate(history, base)
        write_json(raw_dir / "history_normalisation_gate.json", norm)
        if not norm["passed"]:
            gate["reasons"].append("move_history_normalisation_clipping")
        deltas = move_planar_deltas(task_obj)
        start_pose = np.asarray(task_obj.can.get_pose().p.tolist() + [1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        k = np.asarray(gate["camera_intrinsic_cv"], dtype=np.float64)
        e = np.asarray(gate["camera_extrinsic_cv"], dtype=np.float64)
        start_pixel = project_pose(start_pose, k, e)
        endpoint_records = {}
        last_bbox = metrics[-1]["bbox_xyxy"]
        for branch in ("A", "A_prime"):
            endpoint = start_pose.copy()
            endpoint[:2] += deltas[branch]
            endpoint_pixel = project_pose(endpoint, k, e)
            bbox_gate = translated_bbox_inside_image(last_bbox, endpoint_pixel - start_pixel, width=640, height=480)
            bounds = ((-0.60, 0.60), (-0.40, 0.40), (0.70, 1.50))
            workspace_passed = all(
                low <= float(endpoint[axis]) <= high
                for axis, (low, high) in enumerate(bounds)
            )
            endpoint_records[branch] = {
                "delta_xy_m": deltas[branch].tolist(),
                "start_pixel_xy": start_pixel.tolist(),
                "endpoint_pixel_xy": endpoint_pixel.tolist(),
                "pixel_displacement_xy": (endpoint_pixel - start_pixel).tolist(),
                "translated_bbox_gate": bbox_gate,
                "target_workspace_passed": workspace_passed,
            }
            if not bbox_gate["passed"]:
                gate["reasons"].append(f"move_static_endpoint_visibility_risk:{branch}")
            if not workspace_passed:
                gate["reasons"].append(f"move_static_endpoint_workspace_failed:{branch}")
        separation = float(np.linalg.norm(np.asarray(endpoint_records["A"]["endpoint_pixel_xy"]) - np.asarray(endpoint_records["A_prime"]["endpoint_pixel_xy"])))
        if separation < 49.594:
            gate["reasons"].append(f"move_projection_separation_below_frozen:{separation}")
        gate["projection"] = {"branches": endpoint_records, "A_A_prime_separation_px": separation, "minimum_px": 49.594}
        gate["passed"] = not gate["reasons"]
        write_json(raw_dir / "screen_gate.json", gate)
        # Always finalise the immutable simulator evidence before accepting or rejecting.
        status = "accepted_screen_boundary" if gate["passed"] else "rejected_screen_boundary"
        reason = "all_registered_simulator_only_gates_passed" if gate["passed"] else ";".join(gate["reasons"])
        if gate["passed"]:
            destination = boundary_source(args.artifact_root, task)
            destination["checkpoint"].parent.mkdir(parents=True, exist_ok=False)
            destination["checkpoint"].write_bytes(task_obj.scene.get_physx_system().pack())
            destination["raw"].parent.mkdir(parents=True, exist_ok=True)
            # The accepted screen raw directory itself is the canonical boundary source.
            os.symlink(raw_dir, destination["raw"], target_is_directory=True)
            boundary = {
                **gate,
                "protocol": PROTOCOL,
                "approval_status": APPROVAL_STATUS,
                "task": task,
                "seed": seed,
                "active_arm": active,
                "active_gripper_body_names": meta["active_gripper_body_names"],
                "held_low_level_state": base.held_to_json(held),
                "physx_checkpoint_sha256": sha256_file(destination["checkpoint"]),
                "physx_checkpoint_size_bytes": destination["checkpoint"].stat().st_size,
                "actor_id_map_sha256": sha256_file(raw_dir / "actor_id_map.json"),
                "history_eef14_sha256": array_sha256(history),
                "history_normalisation_gate": norm,
                "selection_policy": "first_seed_in_registered_1_to_49_order_passing_all_simulator_only_gates",
                "custom_bwm_output_inspected": False,
            }
            write_json(destination["boundary"], boundary)
            write_json(args.artifact_root / "accepted_move_state.json", {"seed": seed, "source": str(seed_root), "boundary": str(destination["boundary"]), "selection_policy": boundary["selection_policy"]})
        adapter.writer.metadata.update(result)
        adapter.finalize(status=status, reason=reason)
        result.update(status=status, accepted=bool(gate["passed"]), gate=gate, runtime_seconds=time.monotonic() - started)
        write_json(raw_dir / "run_result.json", result)
        update_marker(marker, completed_at_utc=utc_now(), exit_status=0 if gate["passed"] else 30, stop_classification=status, runtime_seconds=result["runtime_seconds"])
        return 0 if gate["passed"] else 30
    except BaseException as error:
        result.update(status="engineering_failed", accepted=False, error=f"{type(error).__name__}:{error}", traceback=traceback.format_exc(), runtime_seconds=time.monotonic() - started)
        if adapter is not None:
            try:
                adapter.writer.metadata.update(result)
                adapter.finalize(status="engineering_failed", reason=result["error"])
            except BaseException as final_error:
                result["finalize_error"] = f"{type(final_error).__name__}:{final_error}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        write_json(raw_dir / "failure.json", result)
        update_marker(marker, completed_at_utc=utc_now(), exit_status=2, stop_classification="screen_engineering_failure", runtime_seconds=result["runtime_seconds"], error=result["error"])
        return 2
    finally:
        close_task(task_obj)


def patch_reference(reference_dir: Path, branch: str) -> None:
    provenance = read_json(reference_dir / "phase_provenance.json")
    provenance.update(protocol=PROTOCOL, approval_status=APPROVAL_STATUS, scientific_label=SCIENTIFIC_LABEL, strict_single_variable_causal_comparison=False, branch_specific_realised_path_and_completion_time_allowed=branch != "A0")
    write_json(reference_dir / "phase_provenance.json", provenance)
    metadata = read_json(reference_dir / "metadata.json")
    metadata.update(protocol=PROTOCOL, approval_status=APPROVAL_STATUS, scientific_label=SCIENTIFIC_LABEL, stage4_authorised=False, strict_single_variable_causal_comparison=False, phase_provenance_sha256=sha256_file(reference_dir / "phase_provenance.json"))
    metadata["file_sha256"] = {name: sha256_file(reference_dir / name) for name in ("actor_id_map.json", "commands.jsonl", "contacts.jsonl", "sidecar.hdf5", "phase_provenance.json")}
    write_json(reference_dir / "metadata.json", metadata)


def branch_child(args: argparse.Namespace) -> int:
    base, helper, approved = load_dependencies()
    import bwm_smoke.stage3_execution as stage3

    task, branch, seed = args.task, args.branch, int(args.seed)
    if task not in TASKS or branch not in BRANCHES:
        raise ValueError("branch_identity_outside_registered_scope")
    identity = source_identity(args.artifact_root, task)
    if not identity["passed"]:
        raise RuntimeError(f"new_boundary_identity_failed:{identity}")
    source = identity["source"]
    boundary = identity["boundary"]
    if int(boundary["seed"]) != seed:
        raise RuntimeError("branch_seed_boundary_mismatch")
    raw_dir = args.artifact_root / "tasks" / task / "raw" / branch
    reference_dir = args.artifact_root / "references" / task / branch
    marker = args.artifact_root / "executions" / f"branch_{task}_{branch}.json"
    if raw_dir.exists() or reference_dir.exists() or marker.exists():
        raise RuntimeError("branch_one_shot_output_exists")
    initialise_marker(marker, index=int(args.execution_index), task=task, branch=branch, seed=seed)
    task_obj = None
    adapter = None
    started = time.monotonic()
    result: dict[str, Any] = {"task": task, "branch": branch, "seed": seed, "protocol": PROTOCOL, "started_at_utc": utc_now()}
    try:
        config = yaml.safe_load((args.project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8"))
        task_obj, _ = stage3._load_robotwin_task(args.robotwin_root, task, seed, config)
        if not actor_map_strict_equal(task_obj, source["raw"]):
            raise RuntimeError("branch_checkpoint_actor_map_mismatch")
        task_obj.scene.get_physx_system().unpack(source["checkpoint"].read_bytes())
        held = base.held_from_json(boundary["held_low_level_state"])
        task_obj.robot.set_arm_joints(held.left_arm_position, np.zeros_like(held.left_arm_position), "left")
        task_obj.robot.set_arm_joints(held.right_arm_position, np.zeros_like(held.right_arm_position), "right")
        task_obj.robot.set_gripper(held.left_gripper_drive_target, "left", 0.0)
        task_obj.robot.set_gripper(held.right_gripper_drive_target, "right", 0.0)
        adapter, meta, active, active_obj = make_adapter(task_obj, raw_dir, task, branch, seed, base, config)
        intervention = {
            "variable": base.TASK_INPUTS[task]["intervention"],
            "branch_value": None if branch == "A0" else base.TASK_INPUTS[task][branch],
            "branch_specific_realised_path_and_completion_time_allowed": branch != "A0",
            "strict_single_variable_causal_comparison": False,
        }
        meta["intervention"] = intervention
        adapter.writer.metadata["intervention"] = intervention
        base.flush_adapter(adapter)
        restore = base.checkpoint_restore_gate(source["raw"], raw_dir, boundary, config)
        write_json(raw_dir / "checkpoint_restore_gate.json", restore)
        if not restore["passed"]:
            raise RuntimeError(f"new_boundary_restore_failed:{restore['reasons']}")
        history = exact_history_eef14(source["raw"], int(boundary["history_start_global"]), int(boundary["t_pg_global"]))
        history_gate = zero_clipping_gate(history, base)
        write_json(raw_dir / "history_normalisation_gate.json", history_gate)
        if not history_gate["passed"]:
            raise RuntimeError("new_boundary_history_normalisation_failed")
        start_pose = np.asarray(task_obj.get_arm_pose(arm_tag=active_obj), dtype=np.float64)
        if task == "stack_blocks_two":
            delta = base.branch_planar_delta(task_obj, task, branch)
        else:
            delta = move_planar_deltas(task_obj)[branch]
        requested = approved.endpoint_pose(start_pose, delta)
        write_json(raw_dir / "approved_standard_endpoint_plan.json", {"protocol": PROTOCOL, "task": task, "branch": branch, "seed": seed, "requested_delta_xy_m": delta.tolist(), "start_pose_wxyz": start_pose.tolist(), "requested_endpoint_pose_wxyz": requested.tolist(), "planner": "A0_strict_realised_EEF_gripper_hold" if branch == "A0" else "RoboTwin_standard_endpoint_move_to_pose", "planner_parameter_search": False, "move_call_count_contract": 0 if branch == "A0" else 1})
        if branch == "A0":
            planner_succeeded = True
            movement_succeeded = True
            completion_suffix = 0
            horizon = approved.horizon_gate(0, branch=branch)
            source_commands = load_lines(source["raw"] / "commands.jsonl")
            if not source_commands:
                raise RuntimeError("A0_boundary_command_log_empty")
            base.terminal_hold_command_from_last_applied(source_commands[-1], active_arm=None)
            update_marker(marker, intervention_command_emitted=True, scientific_launch=True)
            terminal = base.continue_terminal_hold_without_reanchor(adapter, source_commands[-1], active_arm=None, target_frame_index=FUTURE_FRAMES)
        else:
            update_marker(marker, planner_attempted=True)
            action = task_obj.move_to_pose(arm_tag=active_obj, target_pose=requested)
            planner_succeeded = bool(task_obj.plan_success and action is not None)
            if not planner_succeeded:
                raise RuntimeError("standard_endpoint_planner_failed")
            update_marker(marker, intervention_command_emitted=True, scientific_launch=True)
            movement_succeeded = bool(task_obj.move(action))
            base.flush_adapter(adapter)
            completion_suffix = int(adapter.latest_frame_index)
            horizon = approved.horizon_gate(completion_suffix, branch=branch)
            if not movement_succeeded:
                raise RuntimeError("standard_endpoint_execution_failed")
            if not horizon["passed"]:
                raise RuntimeError("endpoint_not_completed_before_t_e")
            commands = load_lines(raw_dir / "commands.jsonl")
            terminal = base.continue_terminal_hold_without_reanchor(adapter, commands[-1], active_arm=active, target_frame_index=FUTURE_FRAMES)
        write_json(raw_dir / "approved_horizon_gate.json", horizon)
        terminal.update(protocol=PROTOCOL, movement_complete_suffix_frame=completion_suffix, movement_complete_local_frame=horizon["movement_complete_local_frame"], terminal_hold_start_local_frame=horizon["terminal_hold_start_local_frame"], terminal_hold_end_local_frame=TE_LOCAL)
        write_json(raw_dir / "approved_terminal_hold_provenance.json", terminal)
        result.update(planner_succeeded=planner_succeeded, movement_succeeded=movement_succeeded, movement_complete_suffix_frame=completion_suffix, horizon_gate=horizon, requested_endpoint_pose_wxyz=requested.tolist(), terminal_hold=terminal)
        adapter.writer.metadata.update(result)
        adapter.finalize(status="raw_complete", reason="state_repair_branch_raw_complete")
        base.build_reference(final_dir=reference_dir, task=task, branch=branch, raw_full_dir=source["raw"], raw_branch_dir=raw_dir, boundary=boundary, checkpoint_path=source["checkpoint"])
        patch_reference(reference_dir, branch)
        gate = approved.branch_gate(reference_dir, task=task, branch=branch, requested_endpoint=requested, horizon=horizon, planner_succeeded=planner_succeeded, base=base, helper=helper)
        diagnostics = approved.generate_diagnostics(reference_dir, args.artifact_root / "diagnostics" / task / branch, task=task, branch=branch, completion_local_frame=horizon["movement_complete_local_frame"], base=base, helper=helper)
        result.update(status="passed" if gate["passed"] else "scientific_gate_failed", branch_gate=gate, diagnostics=diagnostics, runtime_seconds=time.monotonic() - started, completed_at_utc=utc_now())
        write_json(reference_dir / "run_result.json", result)
        update_marker(marker, completed_at_utc=utc_now(), exit_status=0 if gate["passed"] else 30, stop_classification="valid_reference" if gate["passed"] else "scientific_gate_failed", runtime_seconds=result["runtime_seconds"], branch_gate_passed=gate["passed"])
        return 0 if gate["passed"] else 30
    except BaseException as error:
        result.update(status="exception", error=f"{type(error).__name__}:{error}", traceback=traceback.format_exc(), runtime_seconds=time.monotonic() - started, completed_at_utc=utc_now())
        if adapter is not None:
            try:
                adapter.writer.metadata.update(result)
                adapter.finalize(status="exception", reason=result["error"])
            except BaseException as final_error:
                result["finalize_error"] = f"{type(final_error).__name__}:{final_error}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        write_json(raw_dir / "failure.json", result)
        marker_record = read_json(marker)
        update_marker(marker, completed_at_utc=utc_now(), exit_status=2, stop_classification="scientific_failure_after_intervention" if marker_record.get("scientific_launch") else "engineering_failure_before_intervention", runtime_seconds=result["runtime_seconds"], error=result["error"])
        return 2
    finally:
        close_task(task_obj)


def gpu_sampler(stop: threading.Event, rows: list[Mapping[str, Any]]) -> None:
    while not stop.is_set():
        try:
            line = subprocess.check_output(["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
            timestamp, used, total, util = [item.strip() for item in line.split(",")]
            rows.append({"timestamp": timestamp, "memory_used_mib": int(used), "memory_total_mib": int(total), "gpu_util_percent": int(util)})
        except BaseException as error:
            rows.append({"timestamp_utc": utc_now(), "error": str(error)})
        stop.wait(1.0)


def run_child(args: argparse.Namespace, mode: str, *, task: str, branch: str, seed: int, index: int) -> Mapping[str, Any]:
    process_dir = args.artifact_root / "processes" / f"{index:02d}_{mode}_{task}_{branch}_seed{seed:03d}"
    process_dir.mkdir(parents=True, exist_ok=False)
    command = [str(args.python), str(Path(__file__).resolve()), mode, "--project-root", str(args.project_root), "--robotwin-root", str(args.robotwin_root), "--artifact-root", str(args.artifact_root)]
    if mode == "move-screen":
        command.extend(["--seed", str(seed)])
    elif mode == "branch":
        command.extend(["--task", task, "--branch", branch, "--seed", str(seed), "--execution-index", str(index)])
    write_json(process_dir / "command.json", command)
    config = yaml.safe_load((args.project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8"))
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update({str(key): str(value) for key, value in config["runtime_environment"]["child_process"].items()})
    started = time.monotonic()
    samples: list[Mapping[str, Any]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=gpu_sampler, args=(stop, samples), daemon=True)
    sampler.start()
    timed_out = False
    try:
        completed = subprocess.run(command, cwd=args.robotwin_root, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=CHILD_TIMEOUT_SECONDS, check=False)
        exit_code, stdout, stderr = int(completed.returncode), completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as error:
        timed_out, exit_code, stdout, stderr = True, 124, error.stdout or "", error.stderr or ""
    finally:
        stop.set(); sampler.join(timeout=5)
    (process_dir / "stdout.log").write_text(stdout, encoding="utf-8")
    (process_dir / "stderr.log").write_text(stderr, encoding="utf-8")
    record = {"mode": mode, "task": task, "branch": branch, "seed": seed, "execution_index": index, "command": command, "exit_code": exit_code, "timed_out": timed_out, "runtime_seconds": time.monotonic() - started, "peak_gpu_memory_mib": max((int(row.get("memory_used_mib", 0)) for row in samples), default=0)}
    write_json(process_dir / "gpu_samples.json", samples)
    write_json(process_dir / "process.json", record)
    return record


def verify_preflight(args: argparse.Namespace) -> Mapping[str, Any]:
    import torch
    import curobo

    config_path = args.project_root / "configs/stage3_simulator.yaml"
    sums = RECOVERY_BASELINE / "SHA256SUMS"
    gpu_processes = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False).stdout.strip()
    disk = shutil.disk_usage("/root/autodl-tmp")
    source_rows = {}
    for filename, expected in ((BASE_RUNNER_FILENAME, BASE_RUNNER_SHA256), (HELPER_FILENAME, HELPER_SHA256), (APPROVED_FILENAME, APPROVED_SHA256)):
        path = Path(__file__).with_name(filename)
        source_rows[filename] = {"actual": sha256_file(path) if path.is_file() else None, "expected": expected}
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    vulkan_env = os.environ.copy()
    vulkan_env.update({
        str(key): str(value)
        for key, value in config["runtime_environment"]["child_process"].items()
    })
    vulkan = subprocess.run(
        ["vulkaninfo", "--summary"],
        env=vulkan_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=30,
    )
    checks = {
        "protocol": PROTOCOL,
        "approval_status": APPROVAL_STATUS,
        "hostname": subprocess.check_output(["hostname"], text=True).strip(),
        "source": source_rows,
        "config": {"actual": sha256_file(config_path), "expected": CONFIG_SHA256},
        "baseline": {"path": str(RECOVERY_BASELINE), "sha256sums_actual": sha256_file(sums) if sums.is_file() else None, "sha256sums_expected": RECOVERY_BASELINE_SHA256SUMS_SHA256, "read_only": bool(RECOVERY_BASELINE.is_dir() and not (stat.S_IMODE(RECOVERY_BASELINE.stat().st_mode) & 0o222))},
        "guardfix_stack": {"checkpoint_actual": sha256_file(GUARDFIX_ROOT / "tasks/stack_blocks_two/checkpoint/physx_boundary.pack"), "checkpoint_expected": GUARDFIX_STACK_CHECKPOINT_SHA256, "boundary_actual": sha256_file(GUARDFIX_ROOT / "tasks/stack_blocks_two/checkpoint/boundary.json"), "boundary_expected": GUARDFIX_STACK_BOUNDARY_SHA256},
        "gpu": {"name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None, "preexisting_compute_processes": gpu_processes, "torch": torch.__version__, "torch_cuda": torch.version.cuda},
        "vulkan": {
            "exit_code": int(vulkan.returncode),
            "nvidia_3080ti_present": "NVIDIA GeForce RTX 3080 Ti" in vulkan.stdout,
            "output": vulkan.stdout,
        },
        "curobo": {"module": str(Path(curobo.__file__).resolve())},
        "disk": {"free_bytes": disk.free, "minimum_free_bytes": MINIMUM_FREE_BYTES},
    }
    checks["passed"] = bool(
        all(row["actual"] == row["expected"] for row in source_rows.values())
        and checks["config"]["actual"] == CONFIG_SHA256
        and checks["baseline"]["sha256sums_actual"] == RECOVERY_BASELINE_SHA256SUMS_SHA256
        and checks["baseline"]["read_only"]
        and checks["guardfix_stack"]["checkpoint_actual"] == GUARDFIX_STACK_CHECKPOINT_SHA256
        and checks["guardfix_stack"]["boundary_actual"] == GUARDFIX_STACK_BOUNDARY_SHA256
        and checks["gpu"]["name"] == "NVIDIA GeForce RTX 3080 Ti"
        and checks["gpu"]["capability"] == [8, 6]
        and not gpu_processes
        and checks["vulkan"]["exit_code"] == 0
        and checks["vulkan"]["nvidia_3080ti_present"]
        and disk.free >= MINIMUM_FREE_BYTES
    )
    return checks


def finalise_manifest(args: argparse.Namespace, processes: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    references = []
    _, _, approved = load_dependencies()
    base, _, _ = load_dependencies()
    task_results = {}
    for task in TASKS:
        paths = [args.artifact_root / "references" / task / branch for branch in BRANCHES]
        branches = {}
        for branch, path in zip(BRANCHES, paths):
            gate_path = path / "gate.json"
            if gate_path.is_file():
                gate = read_json(gate_path)
                branches[branch] = gate
                references.append({"task": task, "branch": branch, "path": str(path), "passed": bool(gate["passed"]), "file_sha256": {item.name: sha256_file(item) for item in sorted(path.iterdir()) if item.is_file()}})
            else:
                branches[branch] = {"passed": False, "status": "not_generated"}
        shared = approved.shared_history_gate(paths, base) if all((path / "gate.json").is_file() for path in paths) else {"passed": False, "status": "three_references_not_available"}
        write_json(args.artifact_root / "gates" / f"{task}_shared_history.json", shared)
        task_results[task] = {"branches": branches, "shared_history": shared}
    manifest = {
        "protocol": PROTOCOL,
        "approval_status": APPROVAL_STATUS,
        "stage4_authorised": False,
        "eligible_to_apply_for_stage4_one_generation_seed_pilot": bool(len(references) == 6 and all(item["passed"] for item in references) and all(task_results[t]["shared_history"]["passed"] for t in TASKS)),
        "valid_reference_count": sum(int(item["passed"]) for item in references),
        "references": references,
        "task_results": task_results,
        "processes": list(processes),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "retry_count": 0,
        "created_at_utc": utc_now(),
    }
    write_json(args.artifact_root / "stage3_stack_move_repair_manifest.json", manifest)
    files = [item for item in args.artifact_root.rglob("*") if item.is_file()]
    (args.artifact_root / "SHA256SUMS").write_text("\n".join(f"{sha256_file(item)}  {item.relative_to(args.artifact_root)}" for item in sorted(files) if item.name != "SHA256SUMS") + "\n", encoding="utf-8")
    return manifest


def orchestrate(args: argparse.Namespace) -> int:
    if args.artifact_root.exists():
        raise RuntimeError("repair_artifact_root_already_exists")
    args.artifact_root.mkdir(parents=True, exist_ok=False)
    for name in (Path(__file__).name, BASE_RUNNER_FILENAME, HELPER_FILENAME, APPROVED_FILENAME):
        shutil.copy2(Path(__file__).with_name(name), args.artifact_root / name)
    preflight = verify_preflight(args)
    write_json(args.artifact_root / "preflight/input_gate.json", preflight)
    if not preflight["passed"]:
        write_json(args.artifact_root / "STOPPED.json", {"reason": "preflight_failed", "scientific_launches": 0})
        return 10
    processes: list[Mapping[str, Any]] = []
    stack_boundary = run_child(args, "stack-boundary", task="stack_blocks_two", branch="boundary", seed=0, index=1)
    processes.append(stack_boundary); write_json(args.artifact_root / "process_ledger.json", processes)
    if stack_boundary["exit_code"] != 0:
        write_json(args.artifact_root / "STOPPED.json", {"reason": "stack_shared_boundary_failed", "process": stack_boundary})
        finalise_manifest(args, processes)
        return 20
    for offset, branch in enumerate(BRANCHES, start=2):
        row = run_child(args, "branch", task="stack_blocks_two", branch=branch, seed=0, index=offset)
        processes.append(row); write_json(args.artifact_root / "process_ledger.json", processes)
    accepted_move_seed = None
    for seed in MOVE_SEEDS:
        disk = shutil.disk_usage("/root/autodl-tmp")
        if disk.free < MINIMUM_FREE_BYTES:
            write_json(args.artifact_root / "STOPPED.json", {"reason": "disk_safety_floor_reached_before_move_screen", "next_seed": seed, "free_bytes": disk.free})
            finalise_manifest(args, processes)
            return 21
        row = run_child(args, "move-screen", task="move_can_pot", branch="screen", seed=seed, index=4 + seed)
        processes.append(row); write_json(args.artifact_root / "process_ledger.json", processes)
        if row["exit_code"] == 0:
            accepted_move_seed = seed
            break
        if row["exit_code"] not in (30,):
            # Engineering failure is not evidence about state feasibility.
            write_json(args.artifact_root / "STOPPED.json", {"reason": "move_screen_engineering_failure_no_retry", "seed": seed, "process": row})
            finalise_manifest(args, processes)
            return 22
    if accepted_move_seed is None:
        write_json(args.artifact_root / "STOPPED.json", {"reason": "no_move_state_passed_registered_seed_range"})
        finalise_manifest(args, processes)
        return 23
    for branch_index, branch in enumerate(BRANCHES, start=1):
        row = run_child(args, "branch", task="move_can_pot", branch=branch, seed=accepted_move_seed, index=100 + branch_index)
        processes.append(row); write_json(args.artifact_root / "process_ledger.json", processes)
    manifest = finalise_manifest(args, processes)
    return 0 if manifest["eligible_to_apply_for_stage4_one_generation_seed_pilot"] else 40


def orchestrate_move_only(args: argparse.Namespace) -> int:
    """Continue the independent Move chain after an immutable Stack stop."""

    if args.artifact_root.exists():
        raise RuntimeError("move_only_artifact_root_already_exists")
    args.artifact_root.mkdir(parents=True, exist_ok=False)
    for name in (Path(__file__).name, BASE_RUNNER_FILENAME, HELPER_FILENAME, APPROVED_FILENAME):
        shutil.copy2(Path(__file__).with_name(name), args.artifact_root / name)
    preflight = verify_preflight(args)
    preflight["scope"] = {
        "mode": "independent_move_only_continuation",
        "stack_not_retried": True,
        "stack_failure_root": (
            "/root/autodl-tmp/stage3/artifacts/"
            "stage3_professor_approved_stack_move_state_repair_20260901_02_checkpoint_path_fix"
        ),
    }
    write_json(args.artifact_root / "preflight/input_gate.json", preflight)
    if not preflight["passed"]:
        write_json(args.artifact_root / "STOPPED.json", {"reason": "preflight_failed", "scientific_launches": 0})
        return 10
    processes: list[Mapping[str, Any]] = []
    accepted_move_seed = None
    for seed in MOVE_SEEDS:
        disk = shutil.disk_usage("/root/autodl-tmp")
        if disk.free < MINIMUM_FREE_BYTES:
            write_json(args.artifact_root / "STOPPED.json", {"reason": "disk_safety_floor_reached_before_move_screen", "next_seed": seed, "free_bytes": disk.free})
            finalise_manifest(args, processes)
            return 21
        row = run_child(args, "move-screen", task="move_can_pot", branch="screen", seed=seed, index=seed)
        processes.append(row)
        write_json(args.artifact_root / "process_ledger.json", processes)
        if row["exit_code"] == 0:
            accepted_move_seed = seed
            break
        if row["exit_code"] != 30:
            write_json(args.artifact_root / "STOPPED.json", {"reason": "move_screen_engineering_failure_no_retry", "seed": seed, "process": row})
            finalise_manifest(args, processes)
            return 22
    if accepted_move_seed is None:
        write_json(args.artifact_root / "STOPPED.json", {"reason": "no_move_state_passed_registered_seed_range"})
        finalise_manifest(args, processes)
        return 23
    for branch_index, branch in enumerate(BRANCHES, start=1):
        row = run_child(args, "branch", task="move_can_pot", branch=branch, seed=accepted_move_seed, index=100 + branch_index)
        processes.append(row)
        write_json(args.artifact_root / "process_ledger.json", processes)
    manifest = finalise_manifest(args, processes)
    move = manifest["task_results"]["move_can_pot"]
    move_complete = bool(
        move["shared_history"]["passed"]
        and all(move["branches"][branch]["passed"] for branch in BRANCHES)
    )
    manifest["move_task_complete"] = move_complete
    manifest["combined_two_task_eligibility_requires_stack_repair"] = True
    write_json(args.artifact_root / "stage3_stack_move_repair_manifest.json", manifest)
    files = [item for item in args.artifact_root.rglob("*") if item.is_file()]
    (args.artifact_root / "SHA256SUMS").write_text(
        "\n".join(
            f"{sha256_file(item)}  {item.relative_to(args.artifact_root)}"
            for item in sorted(files)
            if item.name != "SHA256SUMS"
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if move_complete else 40


def self_test() -> int:
    assert MOVE_SEEDS == tuple(range(1, 50))
    assert BRANCHES == ("A", "A_prime", "A0")
    right = np.asarray([0.4, -0.31, 0.9, 1.0, 0.0, 0.0, 0.0])
    active = np.asarray([-0.2, 0.1, 1.1, 1.0, 0.0, 0.0, 0.0])
    result = stack_common_targets(right, active, np.asarray([0.0, 0.0, 1.12]), np.asarray([0.1, 0.1, 1.05]))
    assert abs(result["right_target_pose_wxyz"][1] - (-0.309)) < 1e-15
    assert abs(result["active_world_z_delta_m"] - (-0.02)) < 1e-15
    assert np.array_equal(result["right_target_pose_wxyz"][[0, 2, 3, 4, 5, 6]], right[[0, 2, 3, 4, 5, 6]])
    assert np.array_equal(result["active_target_pose_wxyz"][[0, 1, 3, 4, 5, 6]], active[[0, 1, 3, 4, 5, 6]])
    metric = mask_metrics(np.pad(np.ones((2, 2), dtype=np.uint32), 1), {1})
    assert metric["area_px"] == 4 and not metric["border_touch"]
    edge = mask_metrics(np.ones((2, 2), dtype=np.uint32), {1})
    assert edge["border_touch"] and set(edge["border_sides"]) == {"left", "right", "top", "bottom"}
    assert translated_bbox_inside_image([10, 10, 20, 20], [5, -2], width=640, height=480)["passed"]
    assert not translated_bbox_inside_image([620, 10, 639, 20], [1, 0], width=640, height=480)["passed"]
    source = Path(__file__).read_text(encoding="utf-8")
    assert "BWM" in source
    assert "task_obj.move(action)" in source
    print(json.dumps({"passed": True, "tests": 12}, sort_keys=True))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    sub = result.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project-root", type=Path, required=True)
    common.add_argument("--robotwin-root", type=Path, required=True)
    common.add_argument("--artifact-root", type=Path, required=True)
    orchestrator = sub.add_parser("orchestrate", parents=[common])
    orchestrator.add_argument("--python", type=Path, required=True)
    move_orchestrator = sub.add_parser("orchestrate-move-only", parents=[common])
    move_orchestrator.add_argument("--python", type=Path, required=True)
    sub.add_parser("stack-boundary", parents=[common])
    move = sub.add_parser("move-screen", parents=[common]); move.add_argument("--seed", type=int, required=True)
    branch = sub.add_parser("branch", parents=[common]); branch.add_argument("--task", choices=TASKS, required=True); branch.add_argument("--branch", choices=BRANCHES, required=True); branch.add_argument("--seed", type=int, required=True); branch.add_argument("--execution-index", type=int, required=True)
    sub.add_parser("self-test")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.mode == "self-test":
        return self_test()
    args.project_root = args.project_root.resolve(); args.robotwin_root = args.robotwin_root.resolve(); args.artifact_root = args.artifact_root.resolve()
    if args.mode == "stack-boundary":
        return stack_boundary_child(args)
    if args.mode == "move-screen":
        return move_screen_child(args)
    if args.mode == "branch":
        return branch_child(args)
    if args.mode == "orchestrate-move-only":
        return orchestrate_move_only(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
