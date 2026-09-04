#!/usr/bin/env python3
"""Professor-approved Stage 3 two-task standard-endpoint pilot.

This runner is deliberately independent from the frozen v1/v2/v2.1 runners.
It hash-pins and reuses their audited checkpoint, sidecar, conversion, and log
splicing helpers, but it never mutates those sources or their artifacts.

The scientific scope is exactly six seed-0 branch executions:

* Stack Blocks Two: A (+0.01 m contact), A_prime (+0.07 m near miss), A0 hold.
* Move Can Pot: A (0 degrees, 0.08 m), A_prime (90 degrees, 0.08 m), A0 hold.

A and A_prime call RoboTwin's standard endpoint planner once.  Their realised
path and completion time may differ and incidental z/orientation/off-axis
motion is reported, not hidden.  This is a controlled technical-validity
diagnostic, not a strict single-variable causal comparison.  All frozen
normalisation, alignment, physical, visibility, contact, and A0-hold gates
remain hard gates.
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


PROTOCOL = "professor_approved_standard_endpoint_two_task_pilot_20260831"
PROTOCOL_STATUS = "professor_approved"
SCIENTIFIC_LABEL = "controlled_technical_validity_diagnostic"
TASKS = ("stack_blocks_two", "move_can_pot")
BRANCHES = ("A", "A_prime", "A0")
SEED = 0
REFERENCE_FRAMES = 141
HISTORY_FRAMES = 9
TPG_LOCAL = 8
TE_LOCAL = 140
FUTURE_FRAMES = 132
CHILD_TIMEOUT_SECONDS = 600
MINIMUM_FREE_BYTES = 8 * 1024**3

BASE_RUNNER_SHA256 = (
    "429f8f5e7c9c4311867c6b59d9420494e5e117556187802855386d54968dfa3a"
)
PROVISIONAL_HELPER_SHA256 = (
    "847a51a5131b935c1a279a9f99f56e65051eb1c3a3f600168fa199d5a6df9957"
)
CONFIG_SHA256 = (
    "6e5c62760536ca8c4b885d891410acedd830a579298fe70dab1f3db750a9a771"
)
BASELINE_ROOT = Path(
    "/root/autodl-tmp/stage3/baselines/professor_pending_baseline_20260827"
)
BASELINE_SHA256SUMS_SHA256 = (
    "3aeced92a50def66f0e0a46058633ca2ee355e21f9ec7b162cf29fde9d15ee1b"
)

# The professor permits incidental active-path motion for A/A_prime only.
# Everything else emitted by the frozen gate remains a hard failure.
REPORT_ONLY_A_APRIME_PREFIXES = (
    "active_eef_orientation_drift_rad:",
    "target_orientation_drift_rad:",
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


def load_hash_pinned_module(filename: str, expected_sha256: str, module_name: str) -> Any:
    path = Path(__file__).with_name(filename)
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise RuntimeError(f"hash_pinned_module_identity_failed:{filename}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"hash_pinned_module_import_failed:{filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_dependencies() -> tuple[Any, Any]:
    base = load_hash_pinned_module(
        "run_stage3_postgrasp_pilot.py",
        BASE_RUNNER_SHA256,
        "stage3_postgrasp_v21_frozen_approved",
    )
    helper = load_hash_pinned_module(
        "run_stage3_provisional_standard_endpoint_v3.py",
        PROVISIONAL_HELPER_SHA256,
        "stage3_provisional_v3_frozen_helper",
    )
    return base, helper


def source_layout(task: str, helper: Any) -> Mapping[str, Path]:
    if task not in TASKS:
        raise ValueError(f"unsupported_task:{task}")
    return helper.source_layout(task)


def verify_source_identity(task: str, helper: Any) -> Mapping[str, Any]:
    if task not in TASKS:
        raise ValueError(f"unsupported_task:{task}")
    return helper.verify_source_identity(task)


def filter_approved_reasons(reasons: Sequence[str], *, branch: str) -> Mapping[str, Any]:
    hard: list[str] = []
    reported: list[str] = []
    for raw in reasons:
        reason = str(raw)
        if branch != "A0" and any(
            reason.startswith(prefix) for prefix in REPORT_ONLY_A_APRIME_PREFIXES
        ):
            reported.append(reason)
        else:
            hard.append(reason)
    return {"hard_fail_reasons": hard, "reported_incidental_reasons": reported}


def endpoint_pose(start_pose_wxyz: np.ndarray, delta_xy_m: np.ndarray) -> np.ndarray:
    start = np.asarray(start_pose_wxyz, dtype=np.float64)
    delta = np.asarray(delta_xy_m, dtype=np.float64)
    if start.shape != (7,) or delta.shape != (2,):
        raise ValueError("approved_endpoint_shape")
    if not np.isfinite(start).all() or not np.isfinite(delta).all():
        raise ValueError("approved_endpoint_nonfinite")
    endpoint = start.copy()
    endpoint[:2] += delta
    return endpoint


def horizon_gate(completion_suffix_frame: int, *, branch: str) -> Mapping[str, Any]:
    complete = int(completion_suffix_frame)
    local = TPG_LOCAL + complete
    terminal_start = local + 1
    terminal_frames = TE_LOCAL - local
    if branch == "A0":
        passed = complete == 0 and local == TPG_LOCAL
    else:
        passed = complete >= 1 and local < TE_LOCAL
    return {
        "passed": bool(passed),
        "movement_complete_suffix_frame": complete,
        "movement_complete_local_frame": local,
        "terminal_hold_start_local_frame": terminal_start,
        "terminal_hold_end_local_frame": TE_LOCAL,
        "terminal_hold_sampled_frames": max(0, terminal_frames),
        "reason": None if passed else "endpoint_not_completed_before_t_e",
    }


def patch_reference_protocol(reference_dir: Path, *, branch: str) -> None:
    provenance_path = reference_dir / "phase_provenance.json"
    provenance = read_json(provenance_path)
    provenance.update(
        protocol=PROTOCOL,
        protocol_status=PROTOCOL_STATUS,
        professor_approved=True,
        scientific_label=SCIENTIFIC_LABEL,
        branch_specific_realised_path_and_completion_time_allowed=(branch != "A0"),
        strict_single_variable_causal_comparison=False,
        temporal_warping_applied=False,
    )
    write_json(provenance_path, provenance)
    metadata_path = reference_dir / "metadata.json"
    metadata = read_json(metadata_path)
    metadata.update(
        protocol=PROTOCOL,
        protocol_status=PROTOCOL_STATUS,
        professor_approved=True,
        scientific_label=SCIENTIFIC_LABEL,
        strict_single_variable_causal_comparison=False,
        stage4_authorised=False,
        phase_provenance_sha256=sha256_file(provenance_path),
    )
    core = (
        "actor_id_map.json",
        "commands.jsonl",
        "contacts.jsonl",
        "sidecar.hdf5",
        "phase_provenance.json",
    )
    metadata["file_sha256"] = {
        name: sha256_file(reference_dir / name) for name in core
    }
    write_json(metadata_path, metadata)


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


def shared_history_gate(reference_dirs: Sequence[Path], base: Any) -> Mapping[str, Any]:
    import h5py

    if len(reference_dirs) != 3:
        raise ValueError("approved_shared_history_requires_three_branches")
    branch_rows: list[Mapping[str, Any]] = []
    for path in reference_dirs:
        metadata = read_json(path / "metadata.json")
        with h5py.File(path / "sidecar.hdf5", "r") as h5:
            datasets = {
                "rgb": base.array_sha256(np.asarray(h5["frames/rgb"][:HISTORY_FRAMES])),
                "actor_id_mask": base.array_sha256(
                    np.asarray(h5["frames/actor_id_mask"][:HISTORY_FRAMES])
                ),
                "actor_pose": base.array_sha256(
                    np.asarray(h5["frames/actors/pose_wxyz"][:HISTORY_FRAMES])
                ),
                "left_eef": base.array_sha256(
                    np.asarray(h5["frames/eef/left_pose_wxyz"][:HISTORY_FRAMES])
                ),
                "right_eef": base.array_sha256(
                    np.asarray(h5["frames/eef/right_pose_wxyz"][:HISTORY_FRAMES])
                ),
                "left_gripper": base.array_sha256(
                    np.asarray(h5["frames/eef/left_gripper"][:HISTORY_FRAMES])
                ),
                "right_gripper": base.array_sha256(
                    np.asarray(h5["frames/eef/right_gripper"][:HISTORY_FRAMES])
                ),
                "camera_intrinsic": base.array_sha256(
                    np.asarray(h5["frames/camera/intrinsic_cv"][:HISTORY_FRAMES])
                ),
                "camera_extrinsic": base.array_sha256(
                    np.asarray(h5["frames/camera/extrinsic_cv"][:HISTORY_FRAMES])
                ),
            }
        branch_rows.append(
            {
                "branch": metadata["branch"],
                "path": str(path),
                "boundary_checkpoint_sha256": metadata["boundary_checkpoint_sha256"],
                "history_rgb_sha256": metadata["history_rgb_sha256"],
                "history_dataset_sha256": datasets,
            }
        )
    first = branch_rows[0]
    passed = all(
        row["boundary_checkpoint_sha256"] == first["boundary_checkpoint_sha256"]
        and row["history_rgb_sha256"] == first["history_rgb_sha256"]
        and row["history_dataset_sha256"] == first["history_dataset_sha256"]
        for row in branch_rows[1:]
    )
    return {
        "passed": bool(passed),
        "byte_identical_shared_history_and_checkpoint": bool(passed),
        "branches": branch_rows,
    }


def branch_gate(
    reference_dir: Path,
    *,
    task: str,
    branch: str,
    requested_endpoint: np.ndarray,
    horizon: Mapping[str, Any],
    planner_succeeded: bool,
    base: Any,
    helper: Any,
) -> Mapping[str, Any]:
    from bwm_smoke.stage3_reference import load_reference_window

    inherited = base.branch_gate(reference_dir, task, branch)
    filtered = filter_approved_reasons(inherited["reasons"], branch=branch)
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
    inactive = (
        window.right_eef_pose_wxyz
        if metadata["active_arm"] == "left"
        else window.left_eef_pose_wxyz
    )
    active_gripper = (
        window.left_gripper
        if metadata["active_arm"] == "left"
        else window.right_gripper
    )
    inactive_gripper = (
        window.right_gripper
        if metadata["active_arm"] == "left"
        else window.left_gripper
    )
    target_name = helper.SOURCE_TARGETS[task]
    target = window.actor_pose_wxyz[:, window.actor_names.index(target_name)]
    active_q0 = np.repeat(
        active[TPG_LOCAL : TPG_LOCAL + 1, 3:],
        REFERENCE_FRAMES - TPG_LOCAL,
        axis=0,
    )
    target_q0 = np.repeat(
        target[TPG_LOCAL : TPG_LOCAL + 1, 3:],
        REFERENCE_FRAMES - TPG_LOCAL,
        axis=0,
    )
    active_delta = active[TPG_LOCAL:, :3] - active[TPG_LOCAL, :3]
    target_delta = target[TPG_LOCAL:, :3] - target[TPG_LOCAL, :3]
    requested_xy = requested_endpoint[:2] - active[TPG_LOCAL, :2]
    requested_norm = float(np.linalg.norm(requested_xy))
    if requested_norm > 0.0:
        perpendicular_xy = np.asarray(
            [-requested_xy[1], requested_xy[0]], dtype=np.float64
        ) / requested_norm
        active_off_axis = float(
            np.abs(active_delta[:, :2] @ perpendicular_xy).max()
        )
        target_off_axis = float(
            np.abs(target_delta[:, :2] @ perpendicular_xy).max()
        )
    else:
        active_off_axis = 0.0
        target_off_axis = 0.0
    incidental = {
        "active_eef_off_axis_xy_peak_m": active_off_axis,
        "target_off_axis_xy_peak_m": target_off_axis,
        "active_eef_z_peak_m": float(np.abs(active_delta[:, 2]).max()),
        "active_eef_orientation_peak_rad": float(
            base.quat_geodesic(active[TPG_LOCAL:, 3:], active_q0).max()
        ),
        "target_z_peak_m": float(np.abs(target_delta[:, 2]).max()),
        "target_orientation_peak_rad": float(
            base.quat_geodesic(target[TPG_LOCAL:, 3:], target_q0).max()
        ),
    }
    endpoint_error = float(np.linalg.norm(active[-1, :3] - requested_endpoint[:3]))
    endpoint_rotation_error = float(
        base.quat_geodesic(active[-1:, 3:], requested_endpoint[None, 3:])[0]
    )
    if branch != "A0" and not planner_succeeded:
        filtered["hard_fail_reasons"].append("standard_endpoint_execution_failed")
    if not horizon["passed"]:
        filtered["hard_fail_reasons"].append("endpoint_not_completed_before_t_e")
    evidence = {
        **inherited,
        "passed": not filtered["hard_fail_reasons"],
        "reasons": filtered["hard_fail_reasons"],
        "reported_incidental_motion_reasons": filtered["reported_incidental_reasons"],
        "incidental_motion": incidental,
        "requested_active_eef_endpoint_pose_wxyz": requested_endpoint.tolist(),
        "realised_active_eef_terminal_pose_wxyz": active[-1].tolist(),
        "realised_endpoint_translation_error_m": endpoint_error,
        "realised_endpoint_rotation_error_rad": endpoint_rotation_error,
        "active_eef_pose_wxyz": active.tolist(),
        "inactive_eef_pose_wxyz": inactive.tolist(),
        "active_gripper": active_gripper.tolist(),
        "inactive_gripper": inactive_gripper.tolist(),
        "target_pose_wxyz": target.tolist(),
        "planner_succeeded": bool(planner_succeeded),
        "horizon_gate": dict(horizon),
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "professor_approved": True,
        "scientific_label": SCIENTIFIC_LABEL,
        "strict_single_variable_causal_comparison": False,
    }
    write_json(reference_dir / "gate.json", evidence)
    return evidence


def generate_diagnostics(
    reference_dir: Path,
    diagnostics_dir: Path,
    *,
    task: str,
    branch: str,
    completion_local_frame: int,
    base: Any,
    helper: Any,
) -> Mapping[str, Any]:
    """Generate JSON, a trajectory plot, and raw-mask overlays without SAM2."""
    from bwm_smoke.stage3_reference import load_reference_window

    diagnostics_dir.mkdir(parents=True, exist_ok=False)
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
    inactive = (
        window.right_eef_pose_wxyz
        if metadata["active_arm"] == "left"
        else window.left_eef_pose_wxyz
    )
    ag = window.left_gripper if metadata["active_arm"] == "left" else window.right_gripper
    ig = window.right_gripper if metadata["active_arm"] == "left" else window.left_gripper
    target_name = helper.SOURCE_TARGETS[task]
    target = window.actor_pose_wxyz[:, window.actor_names.index(target_name)]
    target_ids = set(int(value) for value in metadata["related_actor_ids"][target_name])
    masks = [helper.mask_metrics(mask, target_ids) for mask in window.actor_id_mask]
    summary = {
        "task": task,
        "branch": branch,
        "frame_index": list(range(REFERENCE_FRAMES)),
        "t_pg_local": TPG_LOCAL,
        "completion_local_frame": int(completion_local_frame),
        "terminal_hold_range_inclusive": [int(completion_local_frame + 1), TE_LOCAL],
        "active_eef_pose_wxyz": active.tolist(),
        "inactive_eef_pose_wxyz": inactive.tolist(),
        "active_gripper": ag.tolist(),
        "inactive_gripper": ig.tolist(),
        "target_pose_wxyz": target.tolist(),
        "target_raw_mask_metrics": masks,
    }
    write_json(diagnostics_dir / "per_frame_trajectories.json", summary)
    produced: dict[str, Any] = {
        "per_frame_json": str(diagnostics_dir / "per_frame_trajectories.json")
    }
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        frames = np.arange(REFERENCE_FRAMES)
        figure, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
        for axis, label in enumerate(("x", "y", "z")):
            axes[0].plot(frames, active[:, axis], label=f"active EEF {label}")
            axes[0].plot(frames, target[:, axis], linestyle="--", label=f"target {label}")
        axes[0].set_ylabel("world position (m)")
        axes[0].legend(ncol=3, fontsize=7)
        axes[1].plot(frames, ag, label="active gripper")
        axes[1].plot(frames, ig, label="inactive gripper")
        axes[1].set_ylabel("gripper")
        axes[1].legend()
        active_q0 = np.repeat(active[TPG_LOCAL:TPG_LOCAL + 1, 3:], REFERENCE_FRAMES, axis=0)
        target_q0 = np.repeat(target[TPG_LOCAL:TPG_LOCAL + 1, 3:], REFERENCE_FRAMES, axis=0)
        axes[2].plot(frames, base.quat_geodesic(active[:, 3:], active_q0), label="EEF")
        axes[2].plot(frames, base.quat_geodesic(target[:, 3:], target_q0), label="target")
        axes[2].set_ylabel("orientation drift (rad)")
        axes[2].legend()
        centroid = np.asarray([
            item["centroid_xy"] if item["centroid_xy"] is not None else [np.nan, np.nan]
            for item in masks
        ])
        axes[3].plot(frames, centroid[:, 0], label="mask x")
        axes[3].plot(frames, centroid[:, 1], label="mask y")
        axes[3].set_ylabel("raw-mask centroid (px)")
        axes[3].set_xlabel("local frame")
        axes[3].legend()
        for axis in axes:
            axis.axvline(TPG_LOCAL, color="black", linestyle=":", linewidth=1)
            axis.axvline(completion_local_frame, color="red", linestyle=":", linewidth=1)
        figure.suptitle(f"{task} {branch}: active motion then terminal hold")
        figure.tight_layout()
        plot_path = diagnostics_dir / "trajectory_plot.png"
        figure.savefig(plot_path, dpi=130)
        plt.close(figure)
        produced["trajectory_plot"] = str(plot_path)

        key_frames = sorted(set([0, TPG_LOCAL, int(completion_local_frame), TE_LOCAL]))
        figure, axes = plt.subplots(1, len(key_frames), figsize=(4 * len(key_frames), 4))
        axes = np.atleast_1d(axes)
        for axis, frame in zip(axes, key_frames):
            image = np.asarray(window.rgb[frame]).copy()
            target_mask = np.isin(window.actor_id_mask[frame], list(target_ids))
            overlay = image.astype(np.float32)
            overlay[target_mask] = 0.55 * overlay[target_mask] + 0.45 * np.asarray([255, 30, 30])
            axis.imshow(np.clip(overlay, 0, 255).astype(np.uint8))
            axis.set_title(f"frame {frame}")
            axis.axis("off")
        figure.suptitle(f"{task} {branch}: simulator actor-ID mask overlay")
        figure.tight_layout()
        overlay_path = diagnostics_dir / "raw_mask_overlays.png"
        figure.savefig(overlay_path, dpi=130)
        plt.close(figure)
        produced["raw_mask_overlays"] = str(overlay_path)
    except BaseException as error:
        produced["plot_status"] = "unavailable"
        produced["plot_error"] = f"{type(error).__name__}:{error}"
    write_json(diagnostics_dir / "diagnostics_manifest.json", produced)
    return produced


def copy_or_verify_checkpoint(source: Mapping[str, Path], checkpoint_dir: Path) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for name, source_path in (
        ("physx_boundary.pack", source["checkpoint"]),
        ("boundary.json", source["boundary"]),
    ):
        destination = checkpoint_dir / name
        if destination.exists():
            if sha256_file(destination) != sha256_file(source_path):
                raise RuntimeError(f"approved_shared_checkpoint_conflict:{name}")
        else:
            shutil.copy2(source_path, destination)


def execute_child(args: argparse.Namespace) -> int:
    base, helper = load_dependencies()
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
    branch = args.branch
    source_gate = verify_source_identity(task, helper)
    if not source_gate["passed"]:
        raise RuntimeError(f"approved_source_identity_failed:{task}")
    source = source_layout(task, helper)
    boundary = source_gate["boundary"]
    task_root = args.artifact_root / "tasks" / task
    raw_dir = task_root / "raw" / branch
    checkpoint_dir = task_root / "checkpoint"
    reference_dir = args.artifact_root / "references" / task / branch
    marker_path = (
        args.artifact_root / "executions" /
        f"{args.execution_index:02d}_{task}_{branch}.json"
    )
    if raw_dir.exists() or reference_dir.exists() or marker_path.exists():
        raise RuntimeError("approved_one_shot_output_already_exists")
    copy_or_verify_checkpoint(source, checkpoint_dir)
    write_json(
        marker_path,
        {
            **base.initialise_launch_marker(
                execution_index=args.execution_index, task=task, branch=branch
            ),
            "protocol": PROTOCOL,
            "protocol_status": PROTOCOL_STATUS,
            "professor_approved": True,
        },
    )
    task_obj = None
    adapter = None
    started = time.monotonic()
    result: dict[str, Any] = {
        "task": task,
        "branch": branch,
        "seed": SEED,
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "professor_approved": True,
        "scientific_label": SCIENTIFIC_LABEL,
        "started_at_utc": utc_now(),
        "source_identity": source_gate,
    }
    try:
        config = yaml.safe_load(
            (project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8")
        )
        task_obj, _ = stage3._load_robotwin_task(robotwin_root, task, SEED, config)
        related = stage3._related_actors(task_obj, task)
        active_arm_obj = stage3._arm_tag(task_obj, task)
        active_arm = str(active_arm_obj)
        robot_identity = stage3._robot_body_identity(task_obj.robot)
        meta = {
            "task": task,
            "branch": branch,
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
            "professor_approved": True,
            "scientific_label": SCIENTIFIC_LABEL,
            "intervention": {
                "variable": base.TASK_INPUTS[task]["intervention"],
                "branch_value": None if branch == "A0" else base.TASK_INPUTS[task][branch],
                "branch_specific_realised_path_and_completion_time_allowed": branch != "A0",
                "strict_single_variable_causal_comparison": False,
            },
        }
        if build_actor_id_map(task_obj.scene) != read_json(source["raw"] / "actor_id_map.json"):
            raise RuntimeError("approved_checkpoint_scene_actor_map_mismatch")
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
        restore = base.checkpoint_restore_gate(source["raw"], raw_dir, boundary, config)
        write_json(raw_dir / "checkpoint_restore_gate.json", restore)
        result["checkpoint_restore_gate"] = restore
        if not restore["passed"]:
            raise RuntimeError(f"approved_checkpoint_restore_failed:{restore['reasons']}")
        history_gate = helper.exact_history_normalisation_gate(
            raw_dir=source["raw"], boundary=boundary, base=base
        )
        write_json(raw_dir / "history_normalisation_gate.json", history_gate)
        result["history_normalisation_gate"] = history_gate
        if not history_gate["passed"]:
            raise RuntimeError(
                f"approved_history_normalisation_failed:{history_gate['reasons']}"
            )

        start_pose = np.asarray(
            task_obj.get_arm_pose(arm_tag=active_arm_obj), dtype=np.float64
        )
        delta = base.branch_planar_delta(task_obj, task, branch)
        requested = endpoint_pose(start_pose, delta)
        endpoint_plan = {
            "protocol": PROTOCOL,
            "task": task,
            "branch": branch,
            "active_arm": active_arm,
            "planner": (
                "A0_strict_realised_EEF_gripper_hold"
                if branch == "A0"
                else "RoboTwin_standard_endpoint_move_to_pose"
            ),
            "planner_parameter_search": False,
            "requested_delta_xy_m": delta.tolist(),
            "start_pose_wxyz": start_pose.tolist(),
            "requested_endpoint_pose_wxyz": requested.tolist(),
            "requested_endpoint_preserves_start_z_and_quaternion": bool(
                np.array_equal(start_pose[2:], requested[2:])
            ),
            "full_realised_path_constant_z_or_orientation_required": False,
            "incidental_motion_must_be_reported": True,
            "scientific_label": SCIENTIFIC_LABEL,
        }
        write_json(raw_dir / "approved_standard_endpoint_plan.json", endpoint_plan)

        if branch == "A0":
            planner_succeeded = True
            movement_succeeded = True
            completion_suffix_frame = 0
            horizon = horizon_gate(completion_suffix_frame, branch=branch)
            source_commands = base.load_lines(source["raw"] / "commands.jsonl")
            if not source_commands:
                raise RuntimeError("approved_A0_source_command_log_empty")
            # Validate the hold command before accounting a scientific launch.
            # The marker is written only immediately before the function that
            # applies its first real simulator command.
            base.terminal_hold_command_from_last_applied(
                source_commands[-1], active_arm=None
            )
            base.record_intervention_command_emitted(marker_path, branch=branch)
            terminal = base.continue_terminal_hold_without_reanchor(
                adapter,
                source_commands[-1],
                active_arm=None,
                target_frame_index=FUTURE_FRAMES,
            )
        else:
            base.record_planner_attempt(marker_path, branch=branch)
            action = task_obj.move_to_pose(
                arm_tag=active_arm_obj, target_pose=requested
            )
            planner_succeeded = bool(task_obj.plan_success and action is not None)
            endpoint_plan["planner_succeeded"] = planner_succeeded
            endpoint_plan["action_summary"] = action_summary(action)
            write_json(raw_dir / "approved_standard_endpoint_plan.json", endpoint_plan)
            if not planner_succeeded:
                raise RuntimeError("approved_standard_endpoint_planner_failed")
            base.record_intervention_command_emitted(marker_path, branch=branch)
            movement_succeeded = bool(task_obj.move(action))
            base.flush_adapter(adapter)
            completion_suffix_frame = int(adapter.latest_frame_index)
            horizon = horizon_gate(completion_suffix_frame, branch=branch)
            if not movement_succeeded:
                raise RuntimeError("approved_standard_endpoint_execution_failed")
            if not horizon["passed"]:
                raise RuntimeError("approved_endpoint_not_completed_before_t_e")
            commands = base.load_lines(raw_dir / "commands.jsonl")
            if not commands:
                raise RuntimeError("approved_intervention_command_log_empty")
            terminal = base.continue_terminal_hold_without_reanchor(
                adapter,
                commands[-1],
                active_arm=active_arm,
                target_frame_index=FUTURE_FRAMES,
            )
        write_json(raw_dir / "approved_horizon_gate.json", horizon)
        terminal.update(
            protocol=PROTOCOL,
            movement_complete_suffix_frame=completion_suffix_frame,
            movement_complete_local_frame=horizon["movement_complete_local_frame"],
            terminal_hold_start_local_frame=horizon["terminal_hold_start_local_frame"],
            terminal_hold_end_local_frame=TE_LOCAL,
        )
        write_json(raw_dir / "approved_terminal_hold_provenance.json", terminal)
        result.update(
            planner_succeeded=planner_succeeded,
            movement_succeeded=movement_succeeded,
            movement_complete_suffix_frame=completion_suffix_frame,
            horizon_gate=horizon,
            requested_endpoint_pose_wxyz=requested.tolist(),
            terminal_hold=terminal,
            runtime_seconds=time.monotonic() - started,
        )
        adapter.writer.metadata.update(result)
        adapter.finalize(status="raw_complete", reason="approved_branch_raw_complete")
        base.build_reference(
            final_dir=reference_dir,
            task=task,
            branch=branch,
            raw_full_dir=source["raw"],
            raw_branch_dir=raw_dir,
            boundary=boundary,
            checkpoint_path=checkpoint_dir / "physx_boundary.pack",
        )
        patch_reference_protocol(reference_dir, branch=branch)
        gate = branch_gate(
            reference_dir,
            task=task,
            branch=branch,
            requested_endpoint=requested,
            horizon=horizon,
            planner_succeeded=planner_succeeded,
            base=base,
            helper=helper,
        )
        diagnostics = generate_diagnostics(
            reference_dir,
            args.artifact_root / "diagnostics" / task / branch,
            task=task,
            branch=branch,
            completion_local_frame=horizon["movement_complete_local_frame"],
            base=base,
            helper=helper,
        )
        result.update(
            status="passed" if gate["passed"] else "scientific_gate_failed",
            branch_gate=gate,
            diagnostics=diagnostics,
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
                "valid_professor_approved_reference"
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
                result["finalize_error"] = f"{type(final_error).__name__}:{final_error}"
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


def run_child(
    args: argparse.Namespace, task: str, branch: str, index: int
) -> Mapping[str, Any]:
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
    write_json(process_dir / "command.json", command)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    config = yaml.safe_load(
        (args.project_root / "configs/stage3_simulator.yaml").read_text(
            encoding="utf-8"
        )
    )
    env.update(
        {
            str(key): str(value)
            for key, value in config["runtime_environment"]["child_process"].items()
        }
    )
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
    marker_path = (
        args.artifact_root / "executions" / f"{index:02d}_{task}_{branch}.json"
    )
    marker = read_json(marker_path) if marker_path.is_file() else {}
    result = {
        "execution_index": index,
        "task": task,
        "branch": branch,
        "command": command,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "runtime_seconds": time.monotonic() - started,
        "planner_attempted": bool(marker.get("planner_attempted")),
        "intervention_command_emitted": bool(marker.get("intervention_command_emitted", False)),
        "scientific_launch": bool(marker.get("scientific_launch", False)),
        "marker": marker,
        "peak_gpu_memory_mib": max(
            (int(row.get("memory_used_mib", 0)) for row in samples), default=0
        ),
    }
    write_json(process_dir / "gpu_samples.json", samples)
    write_json(process_dir / "process.json", result)
    return result


def shared_protocol_failure(process: Mapping[str, Any]) -> bool:
    if process["exit_code"] in (0, 30):
        return False
    error = str(process.get("marker", {}).get("error", ""))
    prefixes = (
        "approved_source_identity_failed",
        "approved_checkpoint_scene_actor_map_mismatch",
        "approved_checkpoint_restore_failed",
        "approved_history_normalisation_failed",
        "hash_pinned_module_identity_failed",
        "frozen_v21_base_runner_identity_failed",
    )
    return process["timed_out"] or any(value in error for value in prefixes)


def verify_preflight(args: argparse.Namespace) -> Mapping[str, Any]:
    import torch
    import curobo

    base_path = Path(__file__).with_name("run_stage3_postgrasp_pilot.py")
    helper_path = Path(__file__).with_name("run_stage3_provisional_standard_endpoint_v3.py")
    config_path = args.project_root / "configs/stage3_simulator.yaml"
    baseline_sums = BASELINE_ROOT / "SHA256SUMS"
    _, helper = load_dependencies()
    source = {task: verify_source_identity(task, helper) for task in TASKS}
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
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    vulkan_env = os.environ.copy()
    vulkan_env.update(
        {
            str(key): str(value)
            for key, value in config["runtime_environment"]["child_process"].items()
        }
    )
    vulkan = subprocess.run(
        ["vulkaninfo", "--summary"],
        env=vulkan_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=30,
    )
    checks: dict[str, Any] = {
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "professor_approved": True,
        "baseline": {
            "path": str(BASELINE_ROOT),
            "sha256sums_sha256": sha256_file(baseline_sums) if baseline_sums.is_file() else None,
            "expected_sha256sums_sha256": BASELINE_SHA256SUMS_SHA256,
            "read_only": bool(
                BASELINE_ROOT.is_dir()
                and not (stat.S_IMODE(BASELINE_ROOT.stat().st_mode) & 0o222)
                and (BASELINE_ROOT / "source_snapshot").is_dir()
                and not (
                    stat.S_IMODE((BASELINE_ROOT / "source_snapshot").stat().st_mode)
                    & 0o222
                )
            ),
        },
        "source": {
            "base_runner": {
                "actual_sha256": sha256_file(base_path) if base_path.is_file() else None,
                "expected_sha256": BASE_RUNNER_SHA256,
            },
            "provisional_helper": {
                "actual_sha256": sha256_file(helper_path) if helper_path.is_file() else None,
                "expected_sha256": PROVISIONAL_HELPER_SHA256,
            },
            "config": {
                "actual_sha256": sha256_file(config_path) if config_path.is_file() else None,
                "expected_sha256": CONFIG_SHA256,
            },
        },
        "gpu": {
            "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "preexisting_compute_processes": gpu_processes,
        },
        "vulkan": {
            "exit_code": int(vulkan.returncode),
            "nvidia_device_present": "deviceName         = NVIDIA GeForce RTX 3080 Ti" in vulkan.stdout,
            "output": vulkan.stdout,
        },
        "curobo": {
            "module_path": str(Path(curobo.__file__).resolve()),
            "import_passed": True,
        },
        "disk": {
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
            "minimum_free_bytes": MINIMUM_FREE_BYTES,
        },
        "source_inputs": source,
    }
    checks["baseline"]["passed"] = bool(
        checks["baseline"]["sha256sums_sha256"] == BASELINE_SHA256SUMS_SHA256
        and checks["baseline"]["read_only"]
    )
    checks["source"]["passed"] = all(
        item["actual_sha256"] == item["expected_sha256"]
        for item in checks["source"].values()
        if isinstance(item, Mapping) and "expected_sha256" in item
    )
    checks["gpu"]["passed"] = bool(
        checks["gpu"]["name"] == "NVIDIA GeForce RTX 3080 Ti"
        and checks["gpu"]["capability"] == [8, 6]
        and not gpu_processes
    )
    checks["vulkan"]["passed"] = bool(
        checks["vulkan"]["exit_code"] == 0
        and checks["vulkan"]["nvidia_device_present"]
    )
    checks["curobo"]["passed"] = bool(checks["curobo"]["import_passed"])
    checks["disk"]["passed"] = disk.free >= MINIMUM_FREE_BYTES
    checks["passed"] = bool(
        checks["baseline"]["passed"]
        and checks["source"]["passed"]
        and checks["gpu"]["passed"]
        and checks["vulkan"]["passed"]
        and checks["curobo"]["passed"]
        and checks["disk"]["passed"]
        and all(item["passed"] for item in source.values())
    )
    return checks


def collect_reference_manifest(args: argparse.Namespace, processes: Sequence[Mapping[str, Any]], base: Any) -> Mapping[str, Any]:
    references: list[Mapping[str, Any]] = []
    task_results: dict[str, Any] = {}
    for task in TASKS:
        branch_paths = [args.artifact_root / "references" / task / branch for branch in BRANCHES]
        branch_results: dict[str, Any] = {}
        for branch, path in zip(BRANCHES, branch_paths):
            if (path / "gate.json").is_file():
                gate = read_json(path / "gate.json")
                files = {
                    item.name: sha256_file(item)
                    for item in sorted(path.iterdir())
                    if item.is_file()
                }
                references.append(
                    {
                        "task": task,
                        "branch": branch,
                        "path": str(path),
                        "passed": bool(gate["passed"]),
                        "file_sha256": files,
                    }
                )
                branch_results[branch] = gate
            else:
                branch_results[branch] = {"passed": False, "status": "reference_not_generated"}
        if all((path / "gate.json").is_file() for path in branch_paths):
            shared = shared_history_gate(branch_paths, base)
        else:
            shared = {"passed": False, "status": "three_references_not_available"}
        write_json(args.artifact_root / "gates" / f"{task}_shared_history.json", shared)
        task_results[task] = {"branches": branch_results, "shared_history": shared}
    all_six = len(references) == 6 and all(item["passed"] for item in references)
    all_shared = all(task_results[task]["shared_history"]["passed"] for task in TASKS)
    return {
        "schema_version": "1.0.0",
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "professor_approved": True,
        "scientific_label": SCIENTIFIC_LABEL,
        "strict_single_variable_causal_comparison": False,
        "stage4_authorised": False,
        "eligible_to_apply_for_stage4_one_generation_seed_pilot": bool(all_six and all_shared),
        "simulator_branch_execution_count": len(processes),
        "planner_attempt_count": sum(item["planner_attempted"] for item in processes),
        "scientific_launch_count": sum(item["scientific_launch"] for item in processes),
        "retry_count": 0,
        "valid_reference_count": sum(item["passed"] for item in references),
        "task_results": task_results,
        "references": references,
        "processes": list(processes),
        "baseline_path": str(BASELINE_ROOT),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "base_runner_sha256": BASE_RUNNER_SHA256,
        "provisional_helper_sha256": PROVISIONAL_HELPER_SHA256,
        "created_at_utc": utc_now(),
    }


def orchestrate(args: argparse.Namespace) -> int:
    if args.artifact_root.exists():
        raise RuntimeError("approved_artifact_root_already_exists")
    args.artifact_root.mkdir(parents=True, exist_ok=False)
    (args.artifact_root / "preflight").mkdir()
    for name in (
        Path(__file__).name,
        "run_stage3_postgrasp_pilot.py",
        "run_stage3_provisional_standard_endpoint_v3.py",
    ):
        shutil.copy2(Path(__file__).with_name(name), args.artifact_root / name)
    preflight = verify_preflight(args)
    write_json(args.artifact_root / "preflight/input_gate.json", preflight)
    write_json(
        args.artifact_root / "preflight/environment.json",
        {
            "hostname": subprocess.check_output(["hostname"], text=True).strip(),
            "python": sys.version,
            "python_executable": sys.executable,
            "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True),
            "started_at_utc": utc_now(),
            "protocol": PROTOCOL,
        },
    )
    if not preflight["passed"]:
        write_json(
            args.artifact_root / "STOPPED.json",
            {"reason": "approved_preflight_failed", "scientific_launches": 0},
        )
        return 10

    schedule = [(task, branch) for task in TASKS for branch in BRANCHES]
    processes: list[Mapping[str, Any]] = []
    for index, (task, branch) in enumerate(schedule, start=1):
        process = run_child(args, task, branch, index)
        processes.append(process)
        write_json(args.artifact_root / "process_ledger.json", processes)
        if shared_protocol_failure(process):
            write_json(
                args.artifact_root / "STOPPED.json",
                {
                    "reason": "shared_protocol_or_environment_failure",
                    "failed_execution": process,
                    "remaining_branches_not_run": schedule[index:],
                },
            )
            break

    base, _ = load_dependencies()
    manifest = collect_reference_manifest(args, processes, base)
    write_json(args.artifact_root / "stage3_professor_approved_manifest.json", manifest)
    disk = shutil.disk_usage("/root/autodl-tmp")
    resources = {
        "completed_at_utc": utc_now(),
        "disk_after": {"total": disk.total, "used": disk.used, "free": disk.free},
        "artifact_size_bytes": sum(
            item.stat().st_size for item in args.artifact_root.rglob("*") if item.is_file()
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
    (args.artifact_root / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    eligible = manifest["eligible_to_apply_for_stage4_one_generation_seed_pilot"]
    return 0 if eligible else 40


def self_test() -> int:
    start = np.asarray([0.1, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0])
    endpoint = endpoint_pose(start, np.asarray([-0.1, 0.02]))
    assert np.allclose(endpoint[:2], [0.0, -0.18], rtol=0.0, atol=1e-15)
    assert np.array_equal(endpoint[2:], start[2:])
    assert horizon_gate(131, branch="A")["passed"]
    assert not horizon_gate(132, branch="A_prime")["passed"]
    assert horizon_gate(0, branch="A0")["passed"]
    filtered = filter_approved_reasons(
        [
            "active_eef_orientation_drift_rad:0.01",
            "target_orientation_drift_rad:0.02",
            "normalisation_clipped_values:1",
        ],
        branch="A",
    )
    assert len(filtered["reported_incidental_reasons"]) == 2
    assert filtered["hard_fail_reasons"] == ["normalisation_clipped_values:1"]
    assert set(TASKS) == {"stack_blocks_two", "move_can_pot"}
    assert len([(task, branch) for task in TASKS for branch in BRANCHES]) == 6
    print(json.dumps({"passed": True, "tests": 9}, sort_keys=True))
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
    child.add_argument("--branch", choices=BRANCHES, required=True)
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
