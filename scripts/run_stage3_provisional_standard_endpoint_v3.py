#!/usr/bin/env python3
"""Provisional Stage 3 standard-endpoint A-only feasibility runner.

This protocol is user-authorised while professor confirmation is pending.  It
does not replace the frozen v1/v2/v2.1 evidence and must never be presented as
professor-approved.  Each task restores one already verified stable
post-grasp checkpoint, reuses its exact nine-frame history, asks RoboTwin's
standard endpoint planner for the pre-registered A endpoint once, executes at
most one returned trajectory, and holds the final applied drive target to the
fixed 141-frame horizon.

The module deliberately imports the frozen v2.1 runner for already-audited
sidecar, conversion, checkpoint-comparison and log-splicing helpers.  It does
not modify or monkey-patch that runner.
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

import numpy as np
import yaml


PROTOCOL = "provisional_standard_endpoint_v3"
PROTOCOL_STATUS = "exploratory_not_professor_approved"
DECISION_STATUS = "pending_professor_confirmation"
TASKS = ("adjust_bottle", "stack_blocks_two", "move_can_pot")
BRANCH = "A"
SEED = 0
REFERENCE_FRAMES = 141
HISTORY_FRAMES = 9
TPG_LOCAL = 8
TE_LOCAL = 140
FUTURE_FRAMES = 132
CHILD_TIMEOUT_SECONDS = 600
BASE_RUNNER_SHA256 = (
    "429f8f5e7c9c4311867c6b59d9420494e5e117556187802855386d54968dfa3a"
)
BASELINE_ROOT = Path(
    "/root/autodl-tmp/stage3/baselines/professor_pending_baseline_20260827"
)
BASELINE_SHA256SUMS_SHA256 = (
    "3aeced92a50def66f0e0a46058633ca2ee355e21f9ec7b162cf29fde9d15ee1b"
)

ADJUST_SOURCE = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_postgrasp_adjust_A_v21_feasibility_seed000_20260825_01/"
    "tasks/adjust_bottle"
)
STACK_MOVE_SOURCE = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_postgrasp_stack_move_boundary_planonly_v21_guardfix_seed000_20260825_02/"
    "tasks"
)

SOURCE_INPUTS: Mapping[str, Mapping[str, Any]] = {
    "adjust_bottle": {
        "task_root": ADJUST_SOURCE,
        "raw_relative": "raw/A",
        "boundary_sha256": "a854e4d072a7d167931ee828a96c1e5d057ad4166656b7c6139ac99398f46f27",
        "checkpoint_sha256": "38b2314c5c375ecdd695545b5c75e9480b6dedbb37bfb70bd6f4cdcbde7a80e3",
        "core_sha256": {
            "actor_id_map.json": "ffa1dfde017ca5c952d53125f1eb0e327532c666d173f3dccd530395db856939",
            "commands.jsonl": "1d541c4cf3c9d7a645fbf7695894e15714842565c1f253b3b0a6a53e2ec6b645",
            "contacts.jsonl": "38bbbc1dd4001c771a8270ddff5798c23f0e438cf9fead98658579d52f0d37d7",
            "metadata.json": "beb8c2c83ddc51c926230b50453deb86f1c6e5e8f9df3df663532677e678885e",
            "sidecar.hdf5": "156e47d27507e93e5ea96450500400b76c017511af1f71eaa13c96e760492e52",
        },
    },
    "stack_blocks_two": {
        "task_root": STACK_MOVE_SOURCE / "stack_blocks_two",
        "raw_relative": "raw/boundary_plan_only",
        "boundary_sha256": "3f2a095a7561644da4518d89fc9cf22b12c0639b33dd73cf3cabfb3f3a4608e3",
        "checkpoint_sha256": "52eb2cd17fe134239765047903334cc5b3308c98ead357dd649e594e919e98f6",
        "core_sha256": {
            "actor_id_map.json": "28741886f0475164de98eb19a36e6993b74317a2e47e6c7191e1e580d6cce527",
            "commands.jsonl": "5e4542211310a64f2c6e4d5b89209811b49ef80b6bad6a41df37b8e28c72afd3",
            "contacts.jsonl": "f5813d4acefa6b36ff20cc4b44455bbd16578956a12450f42fae07a7b5173e70",
            "metadata.json": "5ccd438880bb4ba6ac51f89d0cb872664f3ae83a2b66a3c3982102e52f938d14",
            "sidecar.hdf5": "a99f6bcaeee8e34b2494910ccc576ecd8d819ff35c36ae304fa342eaa80eb009",
        },
    },
    "move_can_pot": {
        "task_root": STACK_MOVE_SOURCE / "move_can_pot",
        "raw_relative": "raw/boundary_plan_only",
        "boundary_sha256": "5d8fc3f7f7d60e47a2609ccf6a42673be9a77ee77bbf29bc0e1f4cfa160dd853",
        "checkpoint_sha256": "0852f4dbe982afce4faf8d8a24116d9236b8ef927551e60e398d19d980e98a29",
        "core_sha256": {
            "actor_id_map.json": "c16d1e9a994fe2d8970e77417675cdbee2094c6e5405a11f3ed471a2e8cb64e5",
            "commands.jsonl": "731f82b6c02df30247ec8f9b714f306463855f36036110dee7f854c7affba5c0",
            "contacts.jsonl": "8fb74b6b0219aba0cea943151b8c3ab473a0143eec98c18839e3e720829374bd",
            "metadata.json": "2919e1d3a6df460a8701a7ddf42646e2f07dda9573fab9cd27d26f4e405649e6",
            "sidecar.hdf5": "cbbf51619ad429c05a076497f0b065fe75633fa94da5b8184d93ede5313e6e9c",
        },
    },
}

RELAXED_V3_REASON_PREFIXES = (
    "active_eef_orientation_drift_rad:",
    "target_orientation_drift_rad:",
    "adjust_target_off_axis_z_m:",
    "adjust_eef_off_axis_z_m:",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jsonable(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def load_base_runner() -> Any:
    path = Path(__file__).with_name("run_stage3_postgrasp_pilot.py")
    if not path.is_file() or sha256_file(path) != BASE_RUNNER_SHA256:
        raise RuntimeError("frozen_v21_base_runner_identity_failed")
    spec = importlib.util.spec_from_file_location("stage3_postgrasp_v21_frozen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("frozen_v21_base_runner_import_failed")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_layout(task: str) -> Mapping[str, Path]:
    if task not in TASKS:
        raise ValueError(f"unsupported_task:{task}")
    record = SOURCE_INPUTS[task]
    task_root = Path(record["task_root"])
    return {
        "task_root": task_root,
        "raw": task_root / str(record["raw_relative"]),
        "boundary": task_root / "checkpoint/boundary.json",
        "checkpoint": task_root / "checkpoint/physx_boundary.pack",
    }


def verify_source_identity(task: str) -> Mapping[str, Any]:
    expected = SOURCE_INPUTS[task]
    paths = source_layout(task)
    checks: dict[str, Any] = {}
    fixed = {
        "boundary": (paths["boundary"], expected["boundary_sha256"]),
        "checkpoint": (paths["checkpoint"], expected["checkpoint_sha256"]),
    }
    for name, digest in expected["core_sha256"].items():
        fixed[f"raw/{name}"] = (paths["raw"] / name, digest)
    for name, (path, expected_sha) in fixed.items():
        actual = sha256_file(path) if path.is_file() else None
        checks[name] = {
            "path": str(path),
            "expected_sha256": expected_sha,
            "actual_sha256": actual,
            "passed": actual == expected_sha,
        }
    boundary = read_json(paths["boundary"]) if paths["boundary"].is_file() else {}
    semantic = {
        "task": boundary.get("task") == task,
        "seed": int(boundary.get("seed", -1)) == SEED,
        "history_is_nine_frames": (
            int(boundary.get("t_pg_global", -99))
            - int(boundary.get("history_start_global", 99))
            + 1
            == HISTORY_FRAMES
        ),
        "checkpoint_sha_matches_boundary": (
            boundary.get("physx_checkpoint_sha256")
            == expected["checkpoint_sha256"]
        ),
    }
    return {
        "passed": bool(
            all(item["passed"] for item in checks.values())
            and all(semantic.values())
        ),
        "task": task,
        "files": checks,
        "semantic": semantic,
        "boundary": boundary,
    }


def filter_v3_reasons(reasons: Sequence[str]) -> Mapping[str, Any]:
    hard: list[str] = []
    reported_incidental: list[str] = []
    for reason in reasons:
        if any(str(reason).startswith(prefix) for prefix in RELAXED_V3_REASON_PREFIXES):
            reported_incidental.append(str(reason))
        else:
            hard.append(str(reason))
    return {
        "hard_fail_reasons": hard,
        "reported_incidental_motion": reported_incidental,
    }


def endpoint_pose(start_pose_wxyz: np.ndarray, delta_xy_m: np.ndarray) -> np.ndarray:
    start = np.asarray(start_pose_wxyz, dtype=np.float64)
    delta = np.asarray(delta_xy_m, dtype=np.float64)
    if start.shape != (7,) or delta.shape != (2,):
        raise ValueError("v3_endpoint_shape")
    if not np.isfinite(start).all() or not np.isfinite(delta).all():
        raise ValueError("v3_endpoint_nonfinite")
    endpoint = start.copy()
    endpoint[:2] += delta
    return endpoint


def horizon_gate(movement_complete_suffix_frame: int) -> Mapping[str, Any]:
    complete = int(movement_complete_suffix_frame)
    movement_complete_local = TPG_LOCAL + complete
    terminal_start_local = movement_complete_local + 1
    terminal_frames = TE_LOCAL - movement_complete_local
    passed = bool(complete >= 1 and movement_complete_local < TE_LOCAL)
    return {
        "passed": passed,
        "movement_complete_suffix_frame": complete,
        "movement_complete_local_frame": movement_complete_local,
        "terminal_hold_start_local_frame": terminal_start_local,
        "terminal_hold_end_local_frame": TE_LOCAL,
        "terminal_hold_sampled_frames": max(0, terminal_frames),
        "reason": None if passed else "endpoint_not_completed_before_t_e",
    }


def exact_history_normalisation_gate(
    *, raw_dir: Path, boundary: Mapping[str, Any], base: Any
) -> Mapping[str, Any]:
    import h5py
    from bwm_smoke.conversion import ConversionContract, convert_robotwin_eef14

    start = int(boundary["history_start_global"])
    end = int(boundary["t_pg_global"])
    with h5py.File(Path(raw_dir) / "sidecar.hdf5", "r") as h5:
        eef14 = convert_robotwin_eef14(
            np.asarray(h5["frames/eef/left_pose_wxyz"][start : end + 1]),
            np.asarray(h5["frames/eef/left_gripper"][start : end + 1]),
            np.asarray(h5["frames/eef/right_pose_wxyz"][start : end + 1]),
            np.asarray(h5["frames/eef/right_gripper"][start : end + 1]),
            contract=ConversionContract(),
        ).astype(np.float32)
    if eef14.shape != (HISTORY_FRAMES, 14):
        raise RuntimeError("v3_history_eef14_shape")
    p01, p99 = base.stat_arrays()
    history_sha = base.array_sha256(eef14)
    gate = base.normalisation_margin_gate(
        eef14,
        p01=p01,
        p99=p99,
        required_margin=np.zeros(14, dtype=np.float64),
        source_identity={
            "kind": "current_postgrasp_v3_checkpoint_history",
            "checkpoint_sha256": boundary["physx_checkpoint_sha256"],
            "history_eef14_sha256": history_sha,
        },
        expected_checkpoint_sha256=boundary["physx_checkpoint_sha256"],
        expected_history_sha256=history_sha,
        expected_source_kind="current_postgrasp_v3_checkpoint_history",
        stable_history_eef14=eef14,
    )
    gate.update(
        history_eef14_sha256=history_sha,
        history_eef14=eef14.tolist(),
        actual_clipping_count=int(
            np.count_nonzero((eef14 < p01[None, :]) | (eef14 > p99[None, :]))
        ),
    )
    gate["passed"] = bool(gate["passed"] and gate["actual_clipping_count"] == 0)
    return gate


def patch_reference_protocol(reference_dir: Path, base: Any) -> None:
    provenance_path = reference_dir / "phase_provenance.json"
    provenance = read_json(provenance_path)
    provenance.update(
        protocol=PROTOCOL,
        protocol_status=PROTOCOL_STATUS,
        professor_approved=False,
        pending_professor_confirmation=True,
        branch_specific_realised_path_and_completion_time_allowed=True,
        temporal_warping_applied=False,
    )
    write_json(provenance_path, provenance)
    metadata_path = reference_dir / "metadata.json"
    metadata = read_json(metadata_path)
    metadata.update(
        protocol=PROTOCOL,
        protocol_status=PROTOCOL_STATUS,
        decision_status=DECISION_STATUS,
        professor_approved=False,
        formal_evidence_package_eligible=False,
        stage4_authorised=False,
        phase_provenance_sha256=sha256_file(provenance_path),
    )
    core_names = (
        "actor_id_map.json",
        "commands.jsonl",
        "contacts.jsonl",
        "sidecar.hdf5",
        "phase_provenance.json",
    )
    metadata["file_sha256"] = {
        name: sha256_file(reference_dir / name) for name in core_names
    }
    write_json(metadata_path, metadata)


def v3_branch_gate(
    reference_dir: Path,
    *,
    task: str,
    requested_endpoint: np.ndarray,
    horizon: Mapping[str, Any],
    planner_succeeded: bool,
    base: Any,
) -> Mapping[str, Any]:
    from bwm_smoke.stage3_reference import load_reference_window

    inherited = base.branch_gate(reference_dir, task, BRANCH)
    filtered = filter_v3_reasons(inherited["reasons"])
    window = load_reference_window(
        reference_dir,
        tb_global=TPG_LOCAL,
        te_global=TE_LOCAL,
        history_frames=HISTORY_FRAMES,
        expected_frames=REFERENCE_FRAMES,
    )
    metadata = read_json(reference_dir / "metadata.json")
    active = (
        window.left_eef_pose_wxyz
        if metadata["active_arm"] == "left"
        else window.right_eef_pose_wxyz
    )
    target_index = window.actor_names.index(SOURCE_TARGETS[task])
    target = window.actor_pose_wxyz[:, target_index]
    active_reference = np.repeat(
        active[TPG_LOCAL : TPG_LOCAL + 1, 3:],
        REFERENCE_FRAMES - TPG_LOCAL,
        axis=0,
    )
    target_reference = np.repeat(
        target[TPG_LOCAL : TPG_LOCAL + 1, 3:],
        REFERENCE_FRAMES - TPG_LOCAL,
        axis=0,
    )
    incidental = {
        "active_eef_z_peak_m": float(
            np.abs(active[TPG_LOCAL:, 2] - active[TPG_LOCAL, 2]).max()
        ),
        "active_eef_orientation_peak_rad": float(
            base.quat_geodesic(active[TPG_LOCAL:, 3:], active_reference).max()
        ),
        "target_z_peak_m": float(
            np.abs(target[TPG_LOCAL:, 2] - target[TPG_LOCAL, 2]).max()
        ),
        "target_orientation_peak_rad": float(
            base.quat_geodesic(target[TPG_LOCAL:, 3:], target_reference).max()
        ),
    }
    endpoint_translation_error = float(
        np.linalg.norm(active[-1, :3] - requested_endpoint[:3])
    )
    endpoint_rotation_error = float(
        base.quat_geodesic(
            active[-1:, 3:], requested_endpoint[None, 3:]
        )[0]
    )
    if not planner_succeeded:
        filtered["hard_fail_reasons"].append("standard_endpoint_execution_failed")
    if not horizon["passed"]:
        filtered["hard_fail_reasons"].append("endpoint_not_completed_before_t_e")
    evidence = {
        **inherited,
        "passed": not filtered["hard_fail_reasons"],
        "reasons": filtered["hard_fail_reasons"],
        "v3_reported_incidental_motion_reasons": filtered[
            "reported_incidental_motion"
        ],
        "v3_incidental_motion": incidental,
        "requested_active_eef_endpoint_pose_wxyz": requested_endpoint.tolist(),
        "realised_active_eef_terminal_pose_wxyz": active[-1].tolist(),
        "realised_endpoint_translation_error_m": endpoint_translation_error,
        "realised_endpoint_rotation_error_rad": endpoint_rotation_error,
        "planner_succeeded": bool(planner_succeeded),
        "horizon_gate": dict(horizon),
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "professor_approved": False,
        "pending_professor_confirmation": True,
    }
    write_json(reference_dir / "gate.json", evidence)
    return evidence


SOURCE_TARGETS = {
    "adjust_bottle": "bottle",
    "stack_blocks_two": "red_block",
    "move_can_pot": "can",
}


def action_summary(action: Any) -> Mapping[str, Any]:
    summary: dict[str, Any] = {"python_type": type(action).__name__}
    if isinstance(action, Mapping):
        summary["keys"] = sorted(str(key) for key in action)
        for key, value in action.items():
            if isinstance(value, Mapping):
                summary[str(key)] = {
                    "keys": sorted(str(item) for item in value),
                    "position_shape": (
                        list(np.asarray(value["position"]).shape)
                        if "position" in value
                        else None
                    ),
                }
    return summary


def execute_child(args: argparse.Namespace) -> int:
    base = load_base_runner()
    project_root = args.project_root.resolve()
    robotwin_root = args.robotwin_root.resolve()
    sys.path.insert(0, str(project_root / "src"))
    from bwm_smoke.robotwin_sidecar_adapter import (
        RoboTwinSidecarAdapter,
        actor_source_ids,
        build_actor_id_map,
    )
    import bwm_smoke.stage3_execution as stage3

    task = args.task
    source_gate = verify_source_identity(task)
    if not source_gate["passed"]:
        raise RuntimeError(f"v3_source_identity_failed:{task}")
    source = source_layout(task)
    boundary = source_gate["boundary"]
    task_root = args.artifact_root / "tasks" / task
    raw_dir = task_root / "raw/A"
    checkpoint_dir = task_root / "checkpoint"
    reference_dir = args.artifact_root / "references" / task / "A"
    marker_path = args.artifact_root / "executions" / f"{args.execution_index:02d}_{task}_A.json"
    if raw_dir.exists() or reference_dir.exists() or marker_path.exists():
        raise RuntimeError("v3_one_shot_output_already_exists")
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source["checkpoint"], checkpoint_dir / "physx_boundary.pack")
    shutil.copy2(source["boundary"], checkpoint_dir / "boundary.json")
    write_json(
        marker_path,
        {
            **base.initialise_launch_marker(
                execution_index=args.execution_index, task=task, branch=BRANCH
            ),
            "protocol": PROTOCOL,
            "protocol_status": PROTOCOL_STATUS,
            "professor_approved": False,
        },
    )
    task_obj = None
    adapter = None
    started = time.monotonic()
    result: dict[str, Any] = {
        "task": task,
        "branch": BRANCH,
        "seed": SEED,
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "decision_status": DECISION_STATUS,
        "professor_approved": False,
        "started_at_utc": utc_now(),
        "source_identity": source_gate,
    }
    try:
        config = yaml.safe_load(
            (project_root / "configs/stage3_simulator.yaml").read_text(
                encoding="utf-8"
            )
        )
        task_obj, _ = stage3._load_robotwin_task(robotwin_root, task, SEED, config)
        related = stage3._related_actors(task_obj, task)
        active_arm_obj = stage3._arm_tag(task_obj, task)
        active_arm = str(active_arm_obj)
        robot_identity = stage3._robot_body_identity(task_obj.robot)
        meta = {
            "task": task,
            "branch": BRANCH,
            "seed": SEED,
            "active_arm": active_arm,
            "active_gripper_body_names": base.active_gripper_names(task_obj, active_arm),
            "related_actor_ids": {
                name: list(actor_source_ids(item)) for name, item in related.items()
            },
            "related_actor_scene_names": {
                name: item.get_name() for name, item in related.items()
            },
            "robot_gripper_body_names": list(task_obj.robot.gripper_name),
            "robot_body_names": robot_identity["names"],
            "robot_body_actor_ids": robot_identity["actor_ids"],
            "protocol": PROTOCOL,
            "protocol_status": PROTOCOL_STATUS,
            "decision_status": DECISION_STATUS,
            "professor_approved": False,
            "formal_evidence_package_eligible": False,
            "intervention": {
                "variable": base.TASK_INPUTS[task]["intervention"],
                "branch_value": base.TASK_INPUTS[task][BRANCH],
                "branch_specific_realised_path_and_completion_time_allowed": True,
            },
        }
        if build_actor_id_map(task_obj.scene) != read_json(source["raw"] / "actor_id_map.json"):
            raise RuntimeError("v3_checkpoint_scene_actor_map_mismatch")
        task_obj.scene.get_physx_system().unpack(source["checkpoint"].read_bytes())
        held = base.held_from_json(boundary["held_low_level_state"])
        task_obj.robot.set_arm_joints(
            held.left_arm_position, np.zeros_like(held.left_arm_position), "left"
        )
        task_obj.robot.set_arm_joints(
            held.right_arm_position, np.zeros_like(held.right_arm_position), "right"
        )
        task_obj.robot.set_gripper(held.left_gripper_drive_target, "left", 0.0)
        task_obj.robot.set_gripper(held.right_gripper_drive_target, "right", 0.0)
        raw_dir.parent.mkdir(parents=True, exist_ok=True)
        adapter = RoboTwinSidecarAdapter(
            task_obj,
            raw_dir,
            related_actor_sources=related,
            metadata=meta,
            physics_hz=base.PHYSICS_HZ,
            sample_hz=base.SAMPLE_HZ,
            compression_level=int(config["logging"]["hdf5_compression_level"]),
        )
        task_obj.take_dense_action = adapter.take_dense_action
        base.flush_adapter(adapter)
        restore = base.checkpoint_restore_gate(
            source["raw"], raw_dir, boundary, config
        )
        write_json(raw_dir / "checkpoint_restore_gate.json", restore)
        result["checkpoint_restore_gate"] = restore
        if not restore["passed"]:
            raise RuntimeError(f"v3_checkpoint_restore_failed:{restore['reasons']}")
        history_gate = exact_history_normalisation_gate(
            raw_dir=source["raw"], boundary=boundary, base=base
        )
        write_json(raw_dir / "history_normalisation_gate.json", history_gate)
        result["history_normalisation_gate"] = history_gate
        if not history_gate["passed"]:
            raise RuntimeError(
                f"v3_history_normalisation_failed:{history_gate['reasons']}"
            )
        delta = base.branch_planar_delta(task_obj, task, BRANCH)
        start_pose = np.asarray(
            task_obj.get_arm_pose(arm_tag=active_arm_obj), dtype=np.float64
        )
        requested = endpoint_pose(start_pose, delta)
        endpoint_plan = {
            "protocol": PROTOCOL,
            "task": task,
            "branch": BRANCH,
            "active_arm": active_arm,
            "planner": "RoboTwin_standard_endpoint_move_to_pose",
            "planner_parameter_search": False,
            "requested_delta_xy_m": delta.tolist(),
            "start_pose_wxyz": start_pose.tolist(),
            "requested_endpoint_pose_wxyz": requested.tolist(),
            "requested_endpoint_preserves_start_z_and_quaternion": bool(
                np.array_equal(start_pose[2:], requested[2:])
            ),
            "full_path_constant_z_or_orientation_required": False,
            "incidental_motion_must_be_reported": True,
        }
        write_json(raw_dir / "v3_standard_endpoint_plan.json", endpoint_plan)
        base.record_planner_attempt(marker_path, branch=BRANCH)
        action = task_obj.move_to_pose(
            arm_tag=active_arm_obj, target_pose=requested
        )
        planner_succeeded = bool(task_obj.plan_success and action is not None)
        endpoint_plan["planner_succeeded"] = planner_succeeded
        endpoint_plan["action_summary"] = action_summary(action)
        write_json(raw_dir / "v3_standard_endpoint_plan.json", endpoint_plan)
        if not planner_succeeded:
            raise RuntimeError("v3_standard_endpoint_planner_failed")
        base.record_intervention_command_emitted(marker_path, branch=BRANCH)
        movement_succeeded = bool(task_obj.move(action))
        base.flush_adapter(adapter)
        completion_suffix_frame = int(adapter.latest_frame_index)
        horizon = horizon_gate(completion_suffix_frame)
        write_json(raw_dir / "v3_horizon_gate.json", horizon)
        result.update(
            planner_succeeded=planner_succeeded,
            movement_succeeded=movement_succeeded,
            movement_complete_suffix_frame=completion_suffix_frame,
            horizon_gate=horizon,
            requested_endpoint_pose_wxyz=requested.tolist(),
        )
        if not movement_succeeded:
            raise RuntimeError("v3_standard_endpoint_execution_failed")
        if not horizon["passed"]:
            raise RuntimeError("v3_endpoint_not_completed_before_t_e")
        commands = base.load_lines(raw_dir / "commands.jsonl")
        if not commands:
            raise RuntimeError("v3_intervention_command_log_empty")
        terminal = base.continue_terminal_hold_without_reanchor(
            adapter,
            commands[-1],
            active_arm=active_arm,
            target_frame_index=FUTURE_FRAMES,
        )
        terminal.update(
            protocol=PROTOCOL,
            movement_complete_suffix_frame=completion_suffix_frame,
            terminal_hold_start_local_frame=horizon["terminal_hold_start_local_frame"],
            terminal_hold_end_local_frame=TE_LOCAL,
        )
        write_json(raw_dir / "v3_terminal_hold_provenance.json", terminal)
        result["terminal_hold"] = terminal
        result["runtime_seconds"] = time.monotonic() - started
        adapter.writer.metadata.update(result)
        adapter.finalize(status="raw_complete", reason="v3_A_raw_complete")
        base.build_reference(
            final_dir=reference_dir,
            task=task,
            branch=BRANCH,
            raw_full_dir=source["raw"],
            raw_branch_dir=raw_dir,
            boundary=boundary,
            checkpoint_path=checkpoint_dir / "physx_boundary.pack",
        )
        patch_reference_protocol(reference_dir, base)
        gate = v3_branch_gate(
            reference_dir,
            task=task,
            requested_endpoint=requested,
            horizon=horizon,
            planner_succeeded=planner_succeeded,
            base=base,
        )
        result.update(
            status="passed" if gate["passed"] else "scientific_gate_failed",
            branch_gate=gate,
            completed_at_utc=utc_now(),
            runtime_seconds=time.monotonic() - started,
        )
        write_json(reference_dir / "run_result.json", result)
        marker = read_json(marker_path)
        marker.update(
            completed_at_utc=utc_now(),
            exit_status=0 if gate["passed"] else 30,
            branch_gate_passed=gate["passed"],
            runtime_seconds=result["runtime_seconds"],
            stop_classification=(
                "valid_provisional_reference"
                if gate["passed"]
                else "scientific_gate_failed"
            ),
        )
        write_json(marker_path, marker)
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
            except BaseException as final_error:
                result["finalize_error"] = (
                    f"{type(final_error).__name__}:{final_error}"
                )
        else:
            raw_dir.mkdir(parents=True, exist_ok=True)
        write_json(raw_dir / "failure.json", result)
        marker = read_json(marker_path)
        marker.update(
            completed_at_utc=utc_now(),
            exit_status=2,
            error=result["error"],
            runtime_seconds=result["runtime_seconds"],
            stop_classification=(
                "scientific_failure_after_intervention"
                if marker.get("intervention_command_emitted")
                else "engineering_failure_before_intervention"
            ),
        )
        write_json(marker_path, marker)
        return 2
    finally:
        if task_obj is not None:
            try:
                task_obj.close_env()
            except BaseException:
                pass


def gpu_sampler(stop: threading.Event, rows: list[Mapping[str, Any]]) -> None:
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
            rows.append(
                {
                    "timestamp": timestamp,
                    "memory_used_mib": int(used),
                    "memory_total_mib": int(total),
                    "gpu_util_percent": int(util),
                }
            )
        except BaseException as error:
            rows.append({"timestamp_utc": utc_now(), "error": str(error)})
        stop.wait(1.0)


def run_child(args: argparse.Namespace, task: str, index: int) -> Mapping[str, Any]:
    process_dir = args.artifact_root / "processes" / f"{index:02d}_{task}_A"
    process_dir.mkdir(parents=True, exist_ok=False)
    command = [
        str(args.python),
        str(Path(__file__).resolve()),
        "child",
        "--project-root",
        str(args.project_root),
        "--robotwin-root",
        str(args.robotwin_root),
        "--artifact-root",
        str(args.artifact_root),
        "--task",
        task,
        "--execution-index",
        str(index),
    ]
    write_json(process_dir / "command.json", command)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    started = time.monotonic()
    samples: list[Mapping[str, Any]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=gpu_sampler, args=(stop, samples), daemon=True)
    sampler.start()
    timed_out = False
    try:
        completed = subprocess.run(
            command,
            cwd=args.project_root,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=CHILD_TIMEOUT_SECONDS,
            check=False,
        )
        exit_code = int(completed.returncode)
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as error:
        timed_out = True
        exit_code = 124
        stdout = error.stdout or ""
        stderr = error.stderr or ""
    finally:
        stop.set()
        sampler.join(timeout=5)
    (process_dir / "stdout.log").write_text(stdout, encoding="utf-8")
    (process_dir / "stderr.log").write_text(stderr, encoding="utf-8")
    marker_path = args.artifact_root / "executions" / f"{index:02d}_{task}_A.json"
    marker = read_json(marker_path) if marker_path.is_file() else {}
    result = {
        "execution_index": index,
        "task": task,
        "branch": BRANCH,
        "command": command,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "runtime_seconds": time.monotonic() - started,
        "planner_attempted": bool(marker.get("planner_attempted")),
        "intervention_command_emitted": bool(
            marker.get("intervention_command_emitted", False)
        ),
        "scientific_launch": bool(marker.get("scientific_launch", False)),
        "marker": marker,
        "peak_gpu_memory_mib": max(
            (int(row.get("memory_used_mib", 0)) for row in samples), default=0
        ),
    }
    write_json(process_dir / "gpu_samples.json", samples)
    write_json(process_dir / "process.json", result)
    return result


def verify_preflight(args: argparse.Namespace) -> Mapping[str, Any]:
    import torch

    base_path = Path(__file__).with_name("run_stage3_postgrasp_pilot.py")
    baseline_sums = BASELINE_ROOT / "SHA256SUMS"
    source = {task: verify_source_identity(task) for task in TASKS}
    gpu_processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    ).stdout.strip()
    disk = shutil.disk_usage("/root/autodl-tmp")
    checks = {
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "professor_approved": False,
        "baseline": {
            "path": str(BASELINE_ROOT),
            "sha256sums_sha256": (
                sha256_file(baseline_sums) if baseline_sums.is_file() else None
            ),
            "expected_sha256sums_sha256": BASELINE_SHA256SUMS_SHA256,
            "read_only": bool(
                BASELINE_ROOT.is_dir()
                and not (
                    stat.S_IMODE(BASELINE_ROOT.stat().st_mode) & 0o222
                )
                and not (
                    stat.S_IMODE(
                        (BASELINE_ROOT / "source_snapshot").stat().st_mode
                    )
                    & 0o222
                )
            ),
        },
        "base_runner": {
            "path": str(base_path),
            "actual_sha256": sha256_file(base_path) if base_path.is_file() else None,
            "expected_sha256": BASE_RUNNER_SHA256,
        },
        "gpu": {
            "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": (
                list(torch.cuda.get_device_capability(0))
                if torch.cuda.is_available()
                else None
            ),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "preexisting_compute_processes": gpu_processes,
        },
        "disk": {
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
            "minimum_free_bytes": 8 * 1024**3,
        },
        "source_inputs": source,
    }
    checks["baseline"]["passed"] = bool(
        checks["baseline"]["sha256sums_sha256"]
        == BASELINE_SHA256SUMS_SHA256
        and checks["baseline"]["read_only"]
    )
    checks["base_runner"]["passed"] = bool(
        checks["base_runner"]["actual_sha256"] == BASE_RUNNER_SHA256
    )
    checks["gpu"]["passed"] = bool(
        checks["gpu"]["name"] == "NVIDIA GeForce RTX 3080 Ti"
        and checks["gpu"]["capability"] == [8, 6]
        and not gpu_processes
    )
    checks["disk"]["passed"] = disk.free >= 8 * 1024**3
    checks["passed"] = bool(
        checks["baseline"]["passed"]
        and checks["base_runner"]["passed"]
        and checks["gpu"]["passed"]
        and checks["disk"]["passed"]
        and all(item["passed"] for item in source.values())
    )
    return checks


def orchestrate(args: argparse.Namespace) -> int:
    if args.artifact_root.exists():
        raise RuntimeError("v3_artifact_root_already_exists")
    args.artifact_root.mkdir(parents=True, exist_ok=False)
    preflight_dir = args.artifact_root / "preflight"
    preflight_dir.mkdir()
    shutil.copy2(Path(__file__).resolve(), args.artifact_root / Path(__file__).name)
    shutil.copy2(
        Path(__file__).with_name("run_stage3_postgrasp_pilot.py"),
        args.artifact_root / "run_stage3_postgrasp_pilot.py",
    )
    preflight = verify_preflight(args)
    write_json(preflight_dir / "input_gate.json", preflight)
    write_json(
        preflight_dir / "environment.json",
        {
            "hostname": subprocess.check_output(["hostname"], text=True).strip(),
            "python": sys.version,
            "python_executable": sys.executable,
            "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True),
            "started_at_utc": utc_now(),
            "protocol": PROTOCOL,
            "protocol_status": PROTOCOL_STATUS,
        },
    )
    if not preflight["passed"]:
        write_json(
            args.artifact_root / "STOPPED.json",
            {
                "reason": "v3_preflight_failed",
                "scientific_launches": 0,
                "pending_professor_confirmation": True,
            },
        )
        return 10
    processes = []
    for index, task in enumerate(TASKS, start=1):
        process = run_child(args, task, index)
        processes.append(process)
        write_json(args.artifact_root / "process_ledger.json", processes)
    references = []
    tasks: dict[str, Any] = {}
    for task in TASKS:
        reference = args.artifact_root / "references" / task / "A"
        if (reference / "gate.json").is_file():
            gate = read_json(reference / "gate.json")
            files = {
                item.name: sha256_file(item)
                for item in sorted(reference.iterdir())
                if item.is_file()
            }
            references.append(
                {
                    "task": task,
                    "branch": BRANCH,
                    "path": str(reference),
                    "passed": bool(gate["passed"]),
                    "file_sha256": files,
                }
            )
            tasks[task] = gate
        else:
            tasks[task] = {"passed": False, "status": "reference_not_generated"}
    manifest = {
        "schema_version": "1.0.0",
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "decision_status": DECISION_STATUS,
        "professor_approved": False,
        "formal_evidence_package_eligible": False,
        "stage4_authorised": False,
        "simulator_launch_count": len(processes),
        "planner_attempt_count": sum(item["planner_attempted"] for item in processes),
        "scientific_launch_count": sum(item["scientific_launch"] for item in processes),
        "retry_count": 0,
        "task_results": tasks,
        "references": references,
        "valid_reference_count": sum(item["passed"] for item in references),
        "processes": processes,
        "baseline_path": str(BASELINE_ROOT),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "base_runner_sha256": BASE_RUNNER_SHA256,
        "created_at_utc": utc_now(),
        "rollback_rule": (
            "If the professor rejects this protocol, stop v3, retain all v3 "
            "artifacts, restore code from the read-only baseline, and exclude v3 "
            "from the formal evidence package and Stage 4."
        ),
    }
    write_json(args.artifact_root / "stage3_provisional_v3_manifest.json", manifest)
    resources = {
        "completed_at_utc": utc_now(),
        "disk_after": dict(
            zip(
                ("total", "used", "free"),
                shutil.disk_usage("/root/autodl-tmp"),
            )
        ),
        "artifact_size_bytes": sum(
            item.stat().st_size
            for item in args.artifact_root.rglob("*")
            if item.is_file()
        ),
        "peak_gpu_memory_mib": max(
            (item["peak_gpu_memory_mib"] for item in processes), default=0
        ),
        "runtime_seconds_sum": sum(item["runtime_seconds"] for item in processes),
    }
    write_json(args.artifact_root / "postflight/resources.json", resources)
    files = [item for item in args.artifact_root.rglob("*") if item.is_file()]
    sums = [
        f"{sha256_file(item)}  {item.relative_to(args.artifact_root)}"
        for item in sorted(files)
        if item.name != "SHA256SUMS"
    ]
    (args.artifact_root / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return 0 if len(references) == 3 and all(item["passed"] for item in references) else 40


def self_test() -> int:
    start = np.asarray([0.1, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0])
    endpoint = endpoint_pose(start, np.asarray([-0.1, 0.02]))
    assert np.allclose(endpoint[:2], [0.0, -0.18], rtol=0.0, atol=1e-15)
    assert np.array_equal(endpoint[2:], start[2:])
    assert horizon_gate(131)["passed"]
    assert not horizon_gate(132)["passed"]
    filtered = filter_v3_reasons(
        [
            "active_eef_orientation_drift_rad:0.01",
            "normalisation_clipped_values:1",
            "move_can_pot_target_mask_border_touch_frames:[9]",
        ]
    )
    assert filtered["reported_incidental_motion"] == [
        "active_eef_orientation_drift_rad:0.01"
    ]
    assert filtered["hard_fail_reasons"] == [
        "normalisation_clipped_values:1",
        "move_can_pot_target_mask_border_touch_frames:[9]",
    ]
    assert set(SOURCE_INPUTS) == set(TASKS)
    assert PROTOCOL_STATUS == "exploratory_not_professor_approved"
    print(json.dumps({"passed": True, "tests": 8}, sort_keys=True))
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
    child = sub.add_parser("child", parents=[common])
    child.add_argument("--task", choices=TASKS, required=True)
    child.add_argument("--execution-index", type=int, required=True)
    sub.add_parser("self-test")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.mode == "self-test":
        return self_test()
    args.project_root = args.project_root.resolve()
    args.robotwin_root = args.robotwin_root.resolve()
    args.artifact_root = args.artifact_root.resolve()
    if args.mode == "child":
        return execute_child(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
