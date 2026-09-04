#!/usr/bin/env python3
"""Bounded Stage 3 continuation reported professor-approved on 2026-09-03.

This independent wrapper never reruns immutable Stack A.  It stages the exact
saved Stack common checkpoint/history, runs only A_prime and A0, then performs
one corrected Move retreat feasibility and (only on PASS) Move A/A_prime/A0.
All endpoint implementations and scientific thresholds are inherited from
hash-pinned frozen runners.  The only repaired scientific bookkeeping is the
origin of cumulative Move retention lift; mask_metrics is a diagnostics-only
alias to the frozen implementation.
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
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import yaml


PROTOCOL = "professor_approved_bounded_continuation_v1_20260903"
PROTOCOL_STATUS = "professor_approved_as_reported_by_user_20260903"
APPROVAL_STATUS = {
    "overall": PROTOCOL_STATUS,
    "stack_A": "immutable_scientific_fail_not_rerun",
    "stack_A_prime_A0": "diagnostic_completion_approved",
    "move_retreat_and_conditional_branches": "approved",
    "stage4": "not_authorised",
}
SCIENTIFIC_LABEL = "controlled_technical_validity_diagnostic"
TASKS = ("stack_blocks_two", "move_can_pot")
STACK_BRANCHES = ("A_prime", "A0")
MOVE_BRANCHES = ("A", "A_prime", "A0")
SEED = 0
MAXIMUM_SIMULATOR_EXECUTIONS = 6
CHILD_TIMEOUT_SECONDS = 600
MINIMUM_FREE_BYTES = 8 * 1024**3
EXPECTED_NEW_BYTES = 1200 * 1024**2
HISTORY_FRAMES = 9
REFERENCE_FRAMES = 141
ENGINEERING_FIX_HISTORY = (
    {
        "classification": "cpu_self_test_only_before_any_simulator_launch",
        "failure": "self-referential literal made the no-clamp source assertion fail",
        "scientific_logic_changed": False,
        "runner_sha256_before": "47ddec754e7a5e987f637d4b846c69e6f6b31684bae1e1651bd982a59938e0c8",
        "diff": "assert 'clamp' not in source.lower() -> concatenated equivalent test literal",
    },
    {
        "classification": "cpu_finalise_only_after_all_six_saved_executions",
        "failure": "frozen shared_history_gate addressed frames/rgb as a dataset although it is a camera group",
        "scientific_logic_changed": False,
        "simulator_rerun": False,
        "runner_sha256_before": "df24cdb490d3011f0f87553f24baf937398f226bd70232c048b53282336ffa42",
        "diff": "replace final manifest shared-history helper with direct raw-dataset byte hashing",
    },
)

PROTOCOL_PATH = Path(
    "docs/stage3_professor_approved_bounded_continuation_20260903_protocol.md"
)
PROTOCOL_SHA256 = "f71f4b877e39d6f5fd38479beb5f9fc0872eb30a6809f2889e95d430ef5bb3ce"

CONFIRMED_RUNNER_FILENAME = "run_stage3_professor_confirmed_stack_active_compliance.py"
CONFIRMED_RUNNER_SHA256 = "2f68bf021a912e0fcbe8c9741bc72f65cc98df2897511fb2c49820256985515c"
CORRECTIVE_RUNNER_FILENAME = "run_stage3_user_authorized_corrective.py"
CORRECTIVE_RUNNER_SHA256 = "85eacf17e17081eeaf0f3f7a231e4c058eb15c9c77d758976a8a2087bb1ad980"
DEPENDENCY_HASHES = {
    "run_stage3_postgrasp_pilot.py": "429f8f5e7c9c4311867c6b59d9420494e5e117556187802855386d54968dfa3a",
    "run_stage3_professor_approved_stack_move_repair.py": "d33ef28bb623108944f660d0788fb2687b46c997671444a24e26abc0a4d692ad",
    "run_stage3_provisional_standard_endpoint_v3.py": "847a51a5131b935c1a279a9f99f56e65051eb1c3a3f600168fa199d5a6df9957",
    "run_stage3_professor_approved_two_task_endpoint_pilot.py": "bf13644c1a4389e02c60841fd6a055920ce7655be02a185bafa673ea6d9ab9dd",
    "run_stage3_professor_approved_geometry_repair.py": "f448d399274ed0141e82d30159a7f7efa07851425bbe9118f35a3c75d9b0fd7c",
}
CONFIG_SHA256 = "6e5c62760536ca8c4b885d891410acedd830a579298fe70dab1f3db750a9a771"

STACK_SOURCE_ROOT = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_professor_confirmed_stack_active_compliance_seed000_20260902_01"
)
STACK_SOURCE_SHA256SUMS_SHA256 = (
    "2e4666aad8061d11258040cec763dbe1dd9f2cea710556a855137f072ea93017"
)
STACK_SOURCE_CHECKPOINT_SHA256 = (
    "049ac597e1ac65a75431a48d191bf1b82e6e91811f4b225ef73de34d8b70b214"
)
STACK_SOURCE_BOUNDARY_SHA256 = (
    "6c6cfd0af16dd54d3c9f3c213fa4ff6121bed3b7e3070e961e8a79f190c34812"
)
STACK_SOURCE_SIDECAR_SHA256 = (
    "5e466240f3ee2a047cabab656b178a658d5fa032d6d2c30e48177f2596e0a1fd"
)
STACK_IMMUTABLE_A_GATE_SHA256 = (
    "0e1f0fd2427190ecb824ef217b2d7bd140daaea4902c52b03dfe59fcf62255e0"
)
STACK_IMMUTABLE_A_SIDECAR_SHA256 = (
    "fdb43f9087f0464f782ca0414916c9be665981088f725125b886a64a4cf87e63"
)

MOVE_GUARDFIX_ROOT = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_postgrasp_stack_move_boundary_planonly_v21_guardfix_seed000_20260825_02"
)
MOVE_SOURCE_CHECKPOINT_SHA256 = (
    "0852f4dbe982afce4faf8d8a24116d9236b8ef927551e60e398d19d980e98a29"
)
MOVE_SOURCE_BOUNDARY_SHA256 = (
    "5d8fc3f7f7d60e47a2609ccf6a42673be9a77ee77bbf29bc0e1f4cfa160dd853"
)
MOVE_SOURCE_SIDECAR_SHA256 = (
    "cbbf51619ad429c05a076497f0b065fe75633fa94da5b8184d93ede5313e6e9c"
)
MOVE_RETENTION_THRESHOLD_M = 0.03
MOVE_SOURCE_CUMULATIVE_RETENTION_LIFT_M = 0.09987962245941162
MOVE_RETREAT_VECTOR_WORLD_XYZ_M = (-0.14435981543051055, 0.0, 0.0)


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


def verify_checksum_manifest(root: Path, manifest_name: str = "SHA256SUMS") -> Mapping[str, Any]:
    manifest = Path(root) / manifest_name
    mismatches: list[Mapping[str, Any]] = []
    checked = 0
    if not manifest.is_file():
        return {"passed": False, "checked": 0, "mismatches": ["manifest_missing"]}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = Path(root) / relative
        actual = sha256_file(path) if path.is_file() else None
        checked += 1
        if actual != expected:
            mismatches.append({"path": relative, "expected": expected, "actual": actual})
    return {"passed": not mismatches, "checked": checked, "mismatches": mismatches}


def source_cumulative_retention_gate(
    boundary: Mapping[str, Any],
    *,
    actual_checkpoint_sha256: str,
    actual_boundary_sha256: str,
    expected_checkpoint_sha256: str,
    expected_boundary_sha256: str,
    source_sidecar: Path | None = None,
    expected_sidecar_sha256: str = MOVE_SOURCE_SIDECAR_SHA256,
) -> Mapping[str, Any]:
    """Recompute cumulative lift from the true source episode frame zero."""

    sidecar = source_sidecar or (
        MOVE_GUARDFIX_ROOT
        / "tasks/move_can_pot/raw/boundary_plan_only/sidecar.hdf5"
    )
    reasons: list[str] = []
    actual_sidecar_sha256 = sha256_file(sidecar) if sidecar.is_file() else None
    stored = float(boundary.get("retention_lift_m", float("nan")))
    tpg = int(boundary.get("t_pg_global", -1))
    measurement: dict[str, Any] = {}
    recomputed = float("nan")
    if actual_sidecar_sha256 != expected_sidecar_sha256:
        reasons.append("source_sidecar_sha256_mismatch")
    else:
        with h5py.File(sidecar, "r") as h5:
            names = tuple(json.loads(h5.attrs["actor_names_json"]))
            if "can" not in names or tpg < 0 or tpg >= len(h5["frames/frame_index"]):
                reasons.append("source_retention_frame_or_actor_invalid")
            else:
                actor_index = names.index("can")
                pose = h5["frames/actors/pose_wxyz"]
                physics = h5["frames/physics_step"]
                start_pose = np.asarray(pose[0, actor_index], dtype=np.float64)
                end_pose = np.asarray(pose[tpg, actor_index], dtype=np.float64)
                recomputed = float(end_pose[2] - start_pose[2])
                measurement = {
                    "source_sidecar_path": str(sidecar),
                    "source_sidecar_sha256": actual_sidecar_sha256,
                    "source_actor_name": "can",
                    "source_actor_index": actor_index,
                    "start_frame_index": 0,
                    "end_frame_index": tpg,
                    "start_physics_step": int(physics[0]),
                    "end_physics_step": int(physics[tpg]),
                    "start_pose_wxyz": start_pose.tolist(),
                    "end_pose_wxyz": end_pose.tolist(),
                    "displacement_world_xyz_m": (end_pose[:3] - start_pose[:3]).tolist(),
                }
    if not boundary.get("passed"):
        reasons.append("source_boundary_not_passed")
    if actual_checkpoint_sha256 != expected_checkpoint_sha256:
        reasons.append("source_checkpoint_sha256_mismatch")
    if actual_boundary_sha256 != expected_boundary_sha256:
        reasons.append("source_boundary_sha256_mismatch")
    if not math.isfinite(recomputed) or recomputed < MOVE_RETENTION_THRESHOLD_M:
        reasons.append("source_cumulative_retention_lift_below_existing_gate")
    if not math.isfinite(stored) or stored != recomputed:
        reasons.append("source_stored_retention_does_not_exactly_match_sidecar")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "measurement_origin": "hash_pinned_guardfix_source_episode_frame_0",
        "threshold_m": MOVE_RETENTION_THRESHOLD_M,
        "source_cumulative_retention_lift_m": recomputed,
        "source_boundary_stored_retention_lift_m": stored,
        "stored_minus_recomputed_m": stored - recomputed,
        "source_checkpoint_sha256": actual_checkpoint_sha256,
        "source_boundary_sha256": actual_boundary_sha256,
        **measurement,
    }


def configure_stack_runtime() -> Any:
    confirmed = load_pinned(
        CONFIRMED_RUNNER_FILENAME,
        CONFIRMED_RUNNER_SHA256,
        "bounded_confirmed_stack_runner",
    )
    confirmed.PROTOCOL = PROTOCOL
    confirmed.PROTOCOL_STATUS = PROTOCOL_STATUS
    confirmed.APPROVAL_STATUS = APPROVAL_STATUS
    confirmed.TASKS = ("stack_blocks_two",)
    confirmed.BRANCHES = STACK_BRANCHES
    confirmed.MAXIMUM_SIMULATOR_EXECUTIONS = len(STACK_BRANCHES)
    original_prepare_runtime = confirmed.prepare_runtime

    def prepare_runtime_with_mask_metrics() -> tuple[Any, Any, Any, Any, Any]:
        current, parent, base, helper, approved = original_prepare_runtime()
        if not hasattr(base, "mask_metrics"):
            raise RuntimeError("frozen_base_mask_metrics_unavailable")
        helper.mask_metrics = base.mask_metrics
        approved.MASK_METRICS_SOURCE = "frozen_base_mask_metrics_alias_for_cpu_diagnostics"
        parent.load_dependencies = lambda: (base, helper, approved)
        current.load_parent = lambda: parent
        return current, parent, base, helper, approved

    confirmed.prepare_runtime = prepare_runtime_with_mask_metrics
    return confirmed


def configure_move_runtime() -> tuple[Any, Any, Any, Any, Any]:
    current = load_pinned(
        CORRECTIVE_RUNNER_FILENAME,
        CORRECTIVE_RUNNER_SHA256,
        "bounded_corrective_move_runner",
    )
    current.PROTOCOL = PROTOCOL
    current.RUNNER_VERSION = "bounded_continuation_move_wrapper_v1"
    current.APPROVAL_STATUS = APPROVAL_STATUS
    current.TASKS = TASKS
    current.BRANCHES = MOVE_BRANCHES
    current.MAXIMUM_SIMULATOR_EXECUTIONS = MAXIMUM_SIMULATOR_EXECUTIONS
    parent = current.load_parent()
    parent.PROTOCOL = PROTOCOL
    parent.APPROVAL_STATUS = APPROVAL_STATUS
    parent.TASKS = TASKS
    base, helper, approved = parent.load_dependencies()
    if not hasattr(base, "mask_metrics"):
        raise RuntimeError("frozen_base_mask_metrics_unavailable")
    helper.mask_metrics = base.mask_metrics
    approved.PROTOCOL = PROTOCOL
    approved.PROTOCOL_STATUS = PROTOCOL_STATUS
    parent.load_dependencies = lambda: (base, helper, approved)
    current.load_parent = lambda: parent
    current.source_cumulative_retention_gate = source_cumulative_retention_gate
    return current, parent, base, helper, approved


def stack_branch_child(args: argparse.Namespace) -> int:
    if args.task != "stack_blocks_two" or args.branch not in STACK_BRANCHES:
        raise ValueError("stack_branch_outside_bounded_scope")
    confirmed = configure_stack_runtime()
    return int(confirmed.branch_child(args))


def enrich_move_retention_provenance(artifact_root: Path) -> Mapping[str, Any]:
    raw = Path(artifact_root) / "tasks/move_can_pot/raw/boundary"
    gate_path = raw / "move_retreat_feasibility_gate.json"
    if not gate_path.is_file():
        return {"available": False, "reason": "move_retreat_gate_missing"}
    gate = read_json(gate_path)
    sidecar = raw / "sidecar.hdf5"
    tpg = int(gate["t_pg_global"])
    with h5py.File(sidecar, "r") as h5:
        names = tuple(json.loads(h5.attrs["actor_names_json"]))
        actor_index = names.index("can")
        pose = h5["frames/actors/pose_wxyz"]
        physics = h5["frames/physics_step"]
        start = np.asarray(pose[0, actor_index], dtype=np.float64)
        end = np.asarray(pose[tpg, actor_index], dtype=np.float64)
        incremental = {
            "measurement_origin": "new_retreat_sidecar_restored_checkpoint_frame_0",
            "source_sidecar_path": str(sidecar),
            "source_sidecar_sha256": sha256_file(sidecar),
            "start_frame_index": 0,
            "end_frame_index": tpg,
            "start_physics_step": int(physics[0]),
            "end_physics_step": int(physics[tpg]),
            "start_pose_wxyz": start.tolist(),
            "end_pose_wxyz": end.tolist(),
            "displacement_world_xyz_m": (end[:3] - start[:3]).tolist(),
            "incremental_z_displacement_m": float(end[2] - start[2]),
            "not_used_as_cumulative_retention_gate": True,
        }
    gate.setdefault("retention_provenance", {})[
        "incremental_retreat_measurement"
    ] = incremental
    gate["retention_provenance"]["quantities_are_separate"] = True
    write_json(gate_path, gate)
    boundary_path = Path(artifact_root) / "tasks/move_can_pot/checkpoint/boundary.json"
    if boundary_path.is_file():
        boundary = read_json(boundary_path)
        boundary.setdefault("retention_provenance", {})[
            "incremental_retreat_measurement"
        ] = incremental
        boundary["retention_provenance"]["quantities_are_separate"] = True
        write_json(boundary_path, boundary)
    result_path = raw / "run_result.json"
    if result_path.is_file():
        result = read_json(result_path)
        result["corrected_retention_provenance"] = gate["retention_provenance"]
        if boundary_path.is_file():
            result["boundary"] = read_json(boundary_path)
        result["gate"] = gate
        write_json(result_path, result)
    return {"available": True, "incremental_retreat_measurement": incremental}


def move_retreat_child(args: argparse.Namespace) -> int:
    current, _, _, _, _ = configure_move_runtime()
    status = int(current.move_retreat_child(args))
    enrich_move_retention_provenance(args.artifact_root)
    return status


def move_branch_child(args: argparse.Namespace) -> int:
    if args.task != "move_can_pot" or args.branch not in MOVE_BRANCHES:
        raise ValueError("move_branch_outside_bounded_scope")
    current, _, _, _, _ = configure_move_runtime()
    return int(current.branch_child(args))


def recursive_hashes(root: Path) -> Mapping[str, str]:
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(Path(root).rglob("*"))
        if path.is_file()
    }


def stage_stack_source(artifact_root: Path) -> Mapping[str, Any]:
    source_task = STACK_SOURCE_ROOT / "tasks/stack_blocks_two"
    destination_task = Path(artifact_root) / "tasks/stack_blocks_two"
    if destination_task.exists():
        raise RuntimeError("stack_staging_destination_exists")
    source_raw = source_task / "raw/boundary"
    source_checkpoint_dir = source_task / "checkpoint"
    source_raw_hashes = recursive_hashes(source_raw)
    shutil.copytree(source_raw, destination_task / "raw/boundary", copy_function=shutil.copy2)
    shutil.copytree(
        source_checkpoint_dir,
        destination_task / "checkpoint",
        copy_function=shutil.copy2,
    )
    copied_raw_hashes = recursive_hashes(destination_task / "raw/boundary")
    if copied_raw_hashes != source_raw_hashes:
        raise RuntimeError("stack_staged_boundary_raw_hash_mismatch")
    boundary_path = destination_task / "checkpoint/boundary.json"
    original_boundary = read_json(boundary_path)
    original_boundary_sha = sha256_file(boundary_path)
    write_json(destination_task / "checkpoint/source_boundary_immutable.json", original_boundary)
    boundary = dict(original_boundary)
    boundary.update(
        protocol=PROTOCOL,
        protocol_status=PROTOCOL_STATUS,
        approval_status=APPROVAL_STATUS,
        source_boundary_path=str(source_checkpoint_dir / "boundary.json"),
        source_boundary_sha256=original_boundary_sha,
        source_checkpoint_path=str(source_checkpoint_dir / "physx_boundary.pack"),
        source_checkpoint_sha256=sha256_file(
            source_checkpoint_dir / "physx_boundary.pack"
        ),
        immutable_stack_A_not_rerun=True,
    )
    write_json(boundary_path, boundary)
    if sha256_file(destination_task / "checkpoint/physx_boundary.pack") != STACK_SOURCE_CHECKPOINT_SHA256:
        raise RuntimeError("stack_staged_checkpoint_hash_mismatch")
    return {
        "passed": True,
        "source_root": str(STACK_SOURCE_ROOT),
        "source_boundary_sha256": original_boundary_sha,
        "staged_boundary_sha256": sha256_file(boundary_path),
        "source_checkpoint_sha256": STACK_SOURCE_CHECKPOINT_SHA256,
        "raw_file_count": len(source_raw_hashes),
        "raw_hashes_byte_identical": True,
        "history_start_global": int(boundary["history_start_global"]),
        "t_pg_global": int(boundary["t_pg_global"]),
        "history_rgb_sha256": boundary["history_rgb_sha256"],
        "history_eef14_sha256": boundary["history_eef14_sha256"],
    }


def history_identity_gate(paths: Mapping[str, Path]) -> Mapping[str, Any]:
    missing = [str(path) for path in paths.values() if not (path / "sidecar.hdf5").is_file()]
    if missing:
        return {"passed": False, "missing": missing}
    rows: dict[str, Any] = {}
    for name, path in paths.items():
        with h5py.File(path / "sidecar.hdf5", "r") as h5:
            datasets = {
                "rgb": "frames/rgb/head_camera",
                "actor_id_mask": "frames/actor_id_mask/head_camera",
                "actor_pose": "frames/actors/pose_wxyz",
                "left_eef": "frames/eef/left_pose_wxyz",
                "right_eef": "frames/eef/right_pose_wxyz",
                "left_gripper": "frames/eef/left_gripper",
                "right_gripper": "frames/eef/right_gripper",
                "camera_intrinsic": "frames/camera/intrinsic_cv",
                "camera_extrinsic": "frames/camera/extrinsic_cv",
                "physics_step": "frames/physics_step",
            }
            hashes = {
                f"{key}_sha256": array_sha256(
                    np.asarray(h5[dataset][:HISTORY_FRAMES])
                )
                for key, dataset in datasets.items()
            }
        rows[name] = {
            "path": str(path),
            "sidecar_sha256": sha256_file(path / "sidecar.hdf5"),
            **hashes,
        }
    comparable = [key for key in next(iter(rows.values())) if key.endswith("_sha256") and key != "sidecar_sha256"]
    identical = {
        key: len({rows[name][key] for name in rows}) == 1 for key in comparable
    }
    return {
        "passed": all(identical.values()),
        "byte_identity": identical,
        "branches": rows,
    }


def stack_history_identity_gate(artifact_root: Path) -> Mapping[str, Any]:
    source_a = STACK_SOURCE_ROOT / "references/stack_blocks_two/A"
    result = dict(
        history_identity_gate(
            {
                "immutable_A": source_a,
                "A_prime": Path(artifact_root) / "references/stack_blocks_two/A_prime",
                "A0": Path(artifact_root) / "references/stack_blocks_two/A0",
            }
        )
    )
    result.update(
        immutable_A_gate_sha256=sha256_file(source_a / "gate.json"),
        immutable_A_gate_passed=bool(read_json(source_a / "gate.json")["passed"]),
        immutable_A_classification="Scientific FAIL under the executed frozen protocol",
    )
    return result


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
            timestamp, used, total, utilisation = [item.strip() for item in line.split(",")]
            rows.append(
                {
                    "timestamp": timestamp,
                    "memory_used_mib": int(used),
                    "memory_total_mib": int(total),
                    "gpu_util_percent": int(utilisation),
                }
            )
        except BaseException as error:
            rows.append({"timestamp_utc": utc_now(), "error": str(error)})
        stop.wait(1.0)


def marker_path(root: Path, mode: str, task: str, branch: str) -> Path:
    if mode == "move-retreat":
        return Path(root) / "executions/05_move_geometry_retreat_feasibility.json"
    return Path(root) / "executions" / f"branch_{task}_{branch}.json"


def run_child(
    args: argparse.Namespace,
    mode: str,
    *,
    task: str,
    branch: str,
    index: int,
) -> Mapping[str, Any]:
    process_dir = (
        args.artifact_root
        / "processes"
        / f"{index:02d}_{mode}_{task}_{branch}_seed000"
    )
    process_dir.mkdir(parents=True, exist_ok=False)
    command = [
        str(args.python),
        str(Path(__file__).resolve()),
        mode,
        "--project-root",
        str(args.project_root),
        "--robotwin-root",
        str(args.robotwin_root),
        "--artifact-root",
        str(args.artifact_root),
        "--move-preregistration",
        str(args.move_preregistration),
    ]
    if mode in ("stack-branch", "move-branch"):
        command.extend(
            [
                "--task",
                task,
                "--branch",
                branch,
                "--seed",
                "0",
                "--execution-index",
                str(index),
            ]
        )
    write_json(process_dir / "command.json", command)
    config = yaml.safe_load(
        (args.project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8")
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(
        {
            str(key): str(value)
            for key, value in config["runtime_environment"]["child_process"].items()
        }
    )
    project_src = str((args.project_root / "src").resolve())
    inherited = [item for item in env.get("PYTHONPATH", "").split(os.pathsep) if item]
    resolved = [
        str((args.project_root / item).resolve()) if not Path(item).is_absolute() else item
        for item in inherited
    ]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([project_src, *resolved]))
    samples: list[Mapping[str, Any]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=gpu_sampler, args=(stop, samples), daemon=True)
    sampler.start()
    started = time.monotonic()
    timed_out = False
    try:
        completed = subprocess.run(
            command,
            cwd=args.robotwin_root,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=CHILD_TIMEOUT_SECONDS,
            check=False,
        )
        exit_code, stdout, stderr = (
            int(completed.returncode),
            completed.stdout,
            completed.stderr,
        )
    except subprocess.TimeoutExpired as error:
        timed_out, exit_code = True, 124
        stdout, stderr = error.stdout or "", error.stderr or ""
    finally:
        stop.set()
        sampler.join(timeout=5)
    (process_dir / "stdout.log").write_text(stdout, encoding="utf-8")
    (process_dir / "stderr.log").write_text(stderr, encoding="utf-8")
    marker_file = marker_path(args.artifact_root, mode, task, branch)
    marker = read_json(marker_file) if marker_file.is_file() else {}
    record = {
        "mode": mode,
        "task": task,
        "branch": branch,
        "seed": SEED,
        "execution_index": index,
        "command": command,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "runtime_seconds": time.monotonic() - started,
        "peak_gpu_memory_mib": max(
            (int(row.get("memory_used_mib", 0)) for row in samples), default=0
        ),
        "counts_as_process_launch": True,
        "counts_as_simulator_execution": bool(marker),
        "planner_attempted": bool(marker.get("planner_attempted", False)),
        "intervention_command_emitted": bool(
            marker.get("intervention_command_emitted", False)
        ),
        "counts_as_scientific_launch": bool(marker.get("scientific_launch", False)),
        "stop_classification": marker.get("stop_classification"),
        "marker": marker,
    }
    write_json(process_dir / "gpu_samples.json", samples)
    write_json(process_dir / "process.json", record)
    return record


def verify_preflight(args: argparse.Namespace) -> Mapping[str, Any]:
    current, _, base, helper, _ = configure_move_runtime()
    inherited = current.verify_preflight(args)
    stack_manifest = verify_checksum_manifest(STACK_SOURCE_ROOT)
    source_stack = STACK_SOURCE_ROOT / "tasks/stack_blocks_two"
    immutable_a = STACK_SOURCE_ROOT / "references/stack_blocks_two/A"
    source_rows = {
        CONFIRMED_RUNNER_FILENAME: CONFIRMED_RUNNER_SHA256,
        CORRECTIVE_RUNNER_FILENAME: CORRECTIVE_RUNNER_SHA256,
        **DEPENDENCY_HASHES,
    }
    source_identity = {
        name: {
            "expected": expected,
            "actual": sha256_file(Path(__file__).with_name(name))
            if Path(__file__).with_name(name).is_file()
            else None,
        }
        for name, expected in source_rows.items()
    }
    disk = shutil.disk_usage("/root/autodl-tmp")
    checks = {
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "inherited_environment_and_frozen_inputs": inherited,
        "protocol_document": {
            "path": str(args.project_root / PROTOCOL_PATH),
            "expected": PROTOCOL_SHA256,
            "actual": sha256_file(args.project_root / PROTOCOL_PATH)
            if (args.project_root / PROTOCOL_PATH).is_file()
            else None,
        },
        "source_identity": source_identity,
        "mask_metrics_postprocessing_repair": {
            "passed": hasattr(base, "mask_metrics") and helper.mask_metrics is base.mask_metrics,
            "source": "hash_pinned_base.mask_metrics_alias",
        },
        "stack_source_manifest": {
            **stack_manifest,
            "manifest_sha256": sha256_file(STACK_SOURCE_ROOT / "SHA256SUMS")
            if (STACK_SOURCE_ROOT / "SHA256SUMS").is_file()
            else None,
            "expected_manifest_sha256": STACK_SOURCE_SHA256SUMS_SHA256,
        },
        "stack_source_files": {
            "checkpoint": sha256_file(source_stack / "checkpoint/physx_boundary.pack"),
            "boundary": sha256_file(source_stack / "checkpoint/boundary.json"),
            "boundary_sidecar": sha256_file(source_stack / "raw/boundary/sidecar.hdf5"),
            "immutable_A_gate": sha256_file(immutable_a / "gate.json"),
            "immutable_A_sidecar": sha256_file(immutable_a / "sidecar.hdf5"),
        },
        "move_retention_recomputation": source_cumulative_retention_gate(
            read_json(MOVE_GUARDFIX_ROOT / "tasks/move_can_pot/checkpoint/boundary.json"),
            actual_checkpoint_sha256=sha256_file(
                MOVE_GUARDFIX_ROOT
                / "tasks/move_can_pot/checkpoint/physx_boundary.pack"
            ),
            actual_boundary_sha256=sha256_file(
                MOVE_GUARDFIX_ROOT / "tasks/move_can_pot/checkpoint/boundary.json"
            ),
            expected_checkpoint_sha256=MOVE_SOURCE_CHECKPOINT_SHA256,
            expected_boundary_sha256=MOVE_SOURCE_BOUNDARY_SHA256,
        ),
        "scope": {
            "seed": SEED,
            "stack_branches": list(STACK_BRANCHES),
            "move_retreat_feasibility": 1,
            "move_branches_conditional": list(MOVE_BRANCHES),
            "maximum_simulator_executions": MAXIMUM_SIMULATOR_EXECUTIONS,
            "scientific_retry_count": 0,
            "stack_A_rerun": False,
        },
        "engineering_fix_history": list(ENGINEERING_FIX_HISTORY),
        "disk": {
            "free_bytes_before": disk.free,
            "expected_new_bytes": int(args.expected_new_bytes),
            "estimated_free_bytes_after": disk.free - int(args.expected_new_bytes),
            "minimum_free_bytes": MINIMUM_FREE_BYTES,
        },
    }
    expected_stack = {
        "checkpoint": STACK_SOURCE_CHECKPOINT_SHA256,
        "boundary": STACK_SOURCE_BOUNDARY_SHA256,
        "boundary_sidecar": STACK_SOURCE_SIDECAR_SHA256,
        "immutable_A_gate": STACK_IMMUTABLE_A_GATE_SHA256,
        "immutable_A_sidecar": STACK_IMMUTABLE_A_SIDECAR_SHA256,
    }
    checks["passed"] = bool(
        inherited["passed"]
        and checks["protocol_document"]["actual"] == PROTOCOL_SHA256
        and all(row["actual"] == row["expected"] for row in source_identity.values())
        and checks["mask_metrics_postprocessing_repair"]["passed"]
        and stack_manifest["passed"]
        and checks["stack_source_manifest"]["manifest_sha256"]
        == STACK_SOURCE_SHA256SUMS_SHA256
        and checks["stack_source_files"] == expected_stack
        and checks["move_retention_recomputation"]["passed"]
        and checks["move_retention_recomputation"][
            "source_cumulative_retention_lift_m"
        ]
        == MOVE_SOURCE_CUMULATIVE_RETENTION_LIFT_M
        and checks["move_retention_recomputation"]["start_frame_index"] == 0
        and checks["move_retention_recomputation"]["end_frame_index"] == 281
        and disk.free - int(args.expected_new_bytes) >= MINIMUM_FREE_BYTES
    )
    return checks


def reference_record(task: str, branch: str, path: Path, *, origin: str) -> Mapping[str, Any]:
    gate_path = path / "gate.json"
    if not gate_path.is_file():
        return {
            "task": task,
            "branch": branch,
            "path": str(path),
            "origin": origin,
            "generated": False,
            "passed": False,
            "status": "not_generated",
        }
    gate = read_json(gate_path)
    return {
        "task": task,
        "branch": branch,
        "path": str(path),
        "origin": origin,
        "generated": True,
        "passed": bool(gate.get("passed")),
        "reasons": gate.get("reasons", []),
        "file_sha256": {
            item.name: sha256_file(item)
            for item in sorted(path.iterdir())
            if item.is_file()
        },
    }


def finalise(artifact_root: Path, processes: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    artifact_root = Path(artifact_root)
    stack_history = stack_history_identity_gate(artifact_root)
    write_json(artifact_root / "gates/stack_shared_with_immutable_A.json", stack_history)
    stack_records = [
        reference_record(
            "stack_blocks_two",
            "A",
            STACK_SOURCE_ROOT / "references/stack_blocks_two/A",
            origin="immutable_prior_scientific_fail",
        ),
        *[
            reference_record(
                "stack_blocks_two",
                branch,
                artifact_root / "references/stack_blocks_two" / branch,
                origin="new_bounded_continuation",
            )
            for branch in STACK_BRANCHES
        ],
    ]
    move_records = [
        reference_record(
            "move_can_pot",
            branch,
            artifact_root / "references/move_can_pot" / branch,
            origin="new_bounded_continuation",
        )
        for branch in MOVE_BRANCHES
    ]
    move_shared: Mapping[str, Any] = {
        "passed": False,
        "status": "three_references_not_available",
    }
    if all(row["generated"] for row in move_records):
        move_shared = history_identity_gate(
            {
                branch: artifact_root / "references/move_can_pot" / branch
                for branch in MOVE_BRANCHES
            }
        )
    write_json(artifact_root / "gates/move_shared_history.json", move_shared)
    all_records = [*stack_records, *move_records]
    new_records = [row for row in all_records if row["origin"] == "new_bounded_continuation"]
    manifest = {
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "approval_status": APPROVAL_STATUS,
        "immutable_stack_A": {
            "classification": "Scientific FAIL under the executed frozen protocol",
            "rerun": False,
            "reclassified": False,
            "persistent_rotation_failure_rad": 0.047362990118469166,
        },
        "references": all_records,
        "new_valid_reference_count": sum(int(row["passed"]) for row in new_records),
        "new_generated_reference_count": sum(int(row["generated"]) for row in new_records),
        "logical_valid_reference_count_in_six_branch_set": sum(
            int(row["passed"]) for row in all_records
        ),
        "stack_shared_history_with_immutable_A": stack_history,
        "move_shared_history": move_shared,
        "move_retreat_gate": read_json(
            artifact_root
            / "tasks/move_can_pot/raw/boundary/move_retreat_feasibility_gate.json"
        )
        if (
            artifact_root
            / "tasks/move_can_pot/raw/boundary/move_retreat_feasibility_gate.json"
        ).is_file()
        else {"passed": False, "status": "not_executed"},
        "processes": list(processes),
        "process_launch_count": len(processes),
        "simulator_execution_count": sum(
            int(row["counts_as_simulator_execution"]) for row in processes
        ),
        "scientific_launch_count": sum(
            int(row["counts_as_scientific_launch"]) for row in processes
        ),
        "scientific_retry_count": 0,
        "maximum_simulator_executions": MAXIMUM_SIMULATOR_EXECUTIONS,
        "stage3_satisfied": False,
        "stage3_not_satisfied_reason": "immutable_stack_A_persistent_rotation_scientific_FAIL",
        "stage4_authorised": False,
        "created_at_utc": utc_now(),
        "execution_runner": {
            "path": str(
                artifact_root
                / "run_stage3_professor_approved_bounded_continuation_20260903.py"
            ),
            "sha256": sha256_file(
                artifact_root
                / "run_stage3_professor_approved_bounded_continuation_20260903.py"
            ),
        },
        "finalise_only_runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "engineering_fix_history": list(ENGINEERING_FIX_HISTORY),
    }
    write_json(artifact_root / "stage3_bounded_continuation_gate.json", manifest)
    write_json(
        artifact_root / "stage3_reference_manifest.json",
        {
            "protocol": PROTOCOL,
            "stage4_authorised": False,
            "references": all_records,
            "stack_A_immutable_scientific_fail": True,
            "valid_reference_count": manifest["logical_valid_reference_count_in_six_branch_set"],
        },
    )
    write_json(artifact_root / "execution_manifest.json", {"processes": list(processes)})
    files = [
        item
        for item in artifact_root.rglob("*")
        if item.is_file() and item.name != "SHA256SUMS"
    ]
    (artifact_root / "SHA256SUMS").write_text(
        "\n".join(
            f"{sha256_file(item)}  {item.relative_to(artifact_root)}"
            for item in sorted(files)
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def orchestrate(args: argparse.Namespace) -> int:
    if args.artifact_root.exists():
        raise RuntimeError("bounded_continuation_artifact_root_exists")
    args.artifact_root.mkdir(parents=True, exist_ok=False)
    for name in (
        Path(__file__).name,
        CONFIRMED_RUNNER_FILENAME,
        CORRECTIVE_RUNNER_FILENAME,
        *DEPENDENCY_HASHES,
    ):
        shutil.copy2(Path(__file__).with_name(name), args.artifact_root / name)
    shutil.copy2(args.project_root / PROTOCOL_PATH, args.artifact_root / PROTOCOL_PATH.name)
    shutil.copy2(args.move_preregistration, args.artifact_root / "move_retreat_preregistration.json")
    preflight = verify_preflight(args)
    write_json(args.artifact_root / "preflight/input_gate.json", preflight)
    if not preflight["passed"]:
        write_json(
            args.artifact_root / "STOPPED.json",
            {"reason": "preflight_failed", "simulator_executions": 0},
        )
        finalise(args.artifact_root, [])
        return 10
    staging = stage_stack_source(args.artifact_root)
    write_json(args.artifact_root / "preflight/stack_source_staging_gate.json", staging)
    processes: list[Mapping[str, Any]] = []

    for index, branch in enumerate(STACK_BRANCHES, start=1):
        row = run_child(
            args,
            "stack-branch",
            task="stack_blocks_two",
            branch=branch,
            index=index,
        )
        processes.append(row)
        write_json(args.artifact_root / "process_ledger.json", processes)
        if row["exit_code"] not in (0, 30):
            write_json(
                args.artifact_root / "STOPPED.json",
                {"reason": "stack_shared_integrity_or_engineering_failure", "process": row},
            )
            finalise(args.artifact_root, processes)
            return 20

    retreat = run_child(
        args,
        "move-retreat",
        task="move_can_pot",
        branch="retreat_feasibility",
        index=3,
    )
    processes.append(retreat)
    write_json(args.artifact_root / "process_ledger.json", processes)
    if retreat["exit_code"] == 0:
        for index, branch in enumerate(MOVE_BRANCHES, start=4):
            row = run_child(
                args,
                "move-branch",
                task="move_can_pot",
                branch=branch,
                index=index,
            )
            processes.append(row)
            write_json(args.artifact_root / "process_ledger.json", processes)
            if row["exit_code"] not in (0, 30):
                write_json(
                    args.artifact_root / "STOPPED.json",
                    {"reason": "move_shared_integrity_or_engineering_failure", "process": row},
                )
                finalise(args.artifact_root, processes)
                return 21
    elif retreat["exit_code"] not in (30,):
        write_json(
            args.artifact_root / "STOPPED.json",
            {"reason": "move_retreat_integrity_or_engineering_failure", "process": retreat},
        )
        finalise(args.artifact_root, processes)
        return 22

    if len(processes) > MAXIMUM_SIMULATOR_EXECUTIONS:
        raise AssertionError("simulator_execution_limit_exceeded")
    manifest = finalise(args.artifact_root, processes)
    return 0 if manifest["new_generated_reference_count"] else 40


def self_test() -> int:
    assert STACK_BRANCHES == ("A_prime", "A0")
    assert MOVE_BRANCHES == ("A", "A_prime", "A0")
    assert MAXIMUM_SIMULATOR_EXECUTIONS == 6 and SEED == 0
    assert APPROVAL_STATUS["stage4"] == "not_authorised"
    assert MOVE_RETREAT_VECTOR_WORLD_XYZ_M == (-0.14435981543051055, 0.0, 0.0)
    source = Path(__file__).read_text(encoding="utf-8")
    assert "stack-branch" in source and "move-retreat" in source and "move-branch" in source
    assert "stack-boundary" not in parser()._subparsers._group_actions[0].choices
    assert "finalise-only" in parser()._subparsers._group_actions[0].choices
    assert ("range" + "(1, 50)") not in source
    assert ("np." + "clip") not in source.lower()
    print(json.dumps({"passed": True, "tests": 8}, sort_keys=True))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    sub = result.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project-root", type=Path, required=True)
    common.add_argument("--robotwin-root", type=Path, required=True)
    common.add_argument("--artifact-root", type=Path, required=True)
    common.add_argument("--move-preregistration", type=Path, required=True)
    stack = sub.add_parser("stack-branch", parents=[common])
    stack.add_argument("--task", choices=("stack_blocks_two",), required=True)
    stack.add_argument("--branch", choices=STACK_BRANCHES, required=True)
    stack.add_argument("--seed", type=int, choices=(SEED,), required=True)
    stack.add_argument("--execution-index", type=int, required=True)
    sub.add_parser("move-retreat", parents=[common])
    move = sub.add_parser("move-branch", parents=[common])
    move.add_argument("--task", choices=("move_can_pot",), required=True)
    move.add_argument("--branch", choices=MOVE_BRANCHES, required=True)
    move.add_argument("--seed", type=int, choices=(SEED,), required=True)
    move.add_argument("--execution-index", type=int, required=True)
    orchestration = sub.add_parser("orchestrate", parents=[common])
    orchestration.add_argument("--python", type=Path, required=True)
    orchestration.add_argument("--expected-new-bytes", type=int, default=EXPECTED_NEW_BYTES)
    sub.add_parser("finalise-only", parents=[common])
    sub.add_parser("self-test")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.mode == "self-test":
        return self_test()
    for name in ("project_root", "robotwin_root", "artifact_root", "move_preregistration"):
        setattr(args, name, getattr(args, name).resolve())
    if args.mode == "stack-branch":
        return stack_branch_child(args)
    if args.mode == "move-retreat":
        return move_retreat_child(args)
    if args.mode == "move-branch":
        return move_branch_child(args)
    if args.mode == "finalise-only":
        processes = read_json(args.artifact_root / "process_ledger.json")
        finalise(args.artifact_root, processes)
        return 0
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
