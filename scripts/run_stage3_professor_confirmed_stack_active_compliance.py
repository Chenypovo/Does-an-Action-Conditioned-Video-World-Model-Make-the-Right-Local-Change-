#!/usr/bin/env python3
"""Professor-confirmed prospective Stack active-gripper compliance runner.

This is an independent wrapper around the immutable 2026-09-02 corrective
runner.  It changes only the prospective classification of realised active
gripper compliance in Stack A/A_prime, and only when exact per-physics-step
drive-target telemetry proves that no different gripper target was issued.

The completed Stack A remains a scientific failure under its executed frozen
protocol.  This runner never edits or reclassifies that artifact and does not
contain Move, BWM, Stage 4, SAM2 or Wan2.2 execution paths.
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
import struct
import subprocess
import sys
import threading
import time
from types import MethodType
from typing import Any, Mapping, Sequence

import numpy as np
import yaml


PROTOCOL = "professor_confirmed_stack_active_gripper_compliance_v1_1_20260902"
PROTOCOL_STATUS = "professor_confirmed_20260902"
SCIENTIFIC_LABEL = "controlled_technical_validity_diagnostic"
APPROVAL_STATUS = {
    "overall": "professor_confirmed_stack_active_gripper_compliance_20260902",
    "active_stack_A_A_prime_compliance": "report_only_with_exact_drive_target_proof",
    "A0_gripper_drift": "hard_gate_0.01_unchanged",
    "inactive_gripper_drift": "hard_gate_0.01_unchanged",
    "stage4": "not_authorised",
}
TASKS = ("stack_blocks_two",)
BRANCHES = ("A", "A_prime", "A0")
SEED = 0
MAXIMUM_SIMULATOR_EXECUTIONS = 4
CHILD_TIMEOUT_SECONDS = 600
TPG_LOCAL = 8
TE_LOCAL = 140
REFERENCE_FRAMES = 141

CURRENT_RUNNER_FILENAME = "run_stage3_user_authorized_corrective.py"
CURRENT_RUNNER_SHA256 = "85eacf17e17081eeaf0f3f7a231e4c058eb15c9c77d758976a8a2087bb1ad980"
CONFIRMED_PROTOCOL_PATH = Path(
    "docs/stage3_professor_confirmed_stack_active_gripper_compliance_protocol.md"
)
CONFIRMED_PROTOCOL_SHA256 = (
    "405e1e04db7cd363faef94f6edb98bbb913070160323f8e19e0edf5a797293a9"
)
IMMUTABLE_FAILED_ROOT = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_user_authorized_corrective_seed000_20260902_01"
)
IMMUTABLE_FAILED_SHA256SUMS_SHA256 = (
    "372b9bef9d3dbf6ba0f2541003e3673b6ec8a70de9c9a7530ff116f171515392"
)
ACTIVE_GRIPPER_DRIFT_PREFIX = "active_gripper_drift:"
RELATIVE_TRANSLATION_LIMIT_M = 0.002
RELATIVE_ROTATION_LIMIT_RAD = 0.017453292519943295


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def float64_hex(value: float) -> str:
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("nonfinite_drive_target")
    return struct.pack(">d", numeric).hex()


def load_current_runner() -> Any:
    path = Path(__file__).with_name(CURRENT_RUNNER_FILENAME)
    if not path.is_file() or sha256_file(path) != CURRENT_RUNNER_SHA256:
        raise RuntimeError("immutable_corrective_runner_identity_failed")
    spec = importlib.util.spec_from_file_location("frozen_corrective_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("immutable_corrective_runner_import_failed")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def drive_targets(robot: Any) -> Mapping[str, Any]:
    from bwm_smoke.robotwin_sidecar_adapter import (
        commanded_normalized_gripper_drive_target,
    )

    values = {
        arm: float(commanded_normalized_gripper_drive_target(robot, arm))
        for arm in ("left", "right")
    }
    return {
        "values": values,
        "float64_hex": {arm: float64_hex(value) for arm, value in values.items()},
    }


def install_drive_target_telemetry(adapter: Any, raw_dir: Path) -> Mapping[str, Any]:
    """Log command intent and simulator readback around every physics step."""

    raw_dir = Path(raw_dir)
    anchor = drive_targets(adapter.task.robot)
    anchor_record = {
        "protocol": PROTOCOL,
        "captured_before_suffix_intervention": True,
        "physics_step": int(adapter.physics_step),
        "drive_target": anchor,
    }
    write_json(raw_dir / "gripper_drive_target_anchor.json", anchor_record)
    telemetry_path = raw_dir / "gripper_drive_target_readback.jsonl"
    original_step = adapter._step_after_applied_command

    def wrapped_step(self: Any, command: Mapping[str, Any]) -> None:
        before = drive_targets(self.task.robot)
        enriched = dict(command)
        for arm in ("left", "right"):
            enriched[f"{arm}_gripper_drive_target_readback_before"] = before["values"][arm]
            enriched[f"{arm}_gripper_drive_target_readback_before_float64_hex"] = before["float64_hex"][arm]
        original_step(enriched)
        after = drive_targets(self.task.robot)
        row = {
            "physics_step": int(self.physics_step),
            "mode": command.get("mode"),
            "commanded_left_gripper_normalized": command.get("left_gripper_normalized"),
            "commanded_right_gripper_normalized": command.get("right_gripper_normalized"),
            "before": before,
            "after": after,
        }
        with telemetry_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(jsonable(row), sort_keys=True) + "\n")

    adapter._step_after_applied_command = MethodType(wrapped_step, adapter)
    return anchor_record


def validate_drive_target_telemetry(
    *,
    anchor: Mapping[str, Any],
    telemetry_rows: Sequence[Mapping[str, Any]],
    command_rows: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    reasons: list[str] = []
    expected = dict(anchor.get("drive_target", {}).get("float64_hex", {}))
    if set(expected) != {"left", "right"}:
        reasons.append("drive_target_anchor_missing")
    if not telemetry_rows:
        reasons.append("drive_target_telemetry_empty")
    if len(telemetry_rows) != len(command_rows):
        reasons.append(
            f"drive_target_telemetry_command_count_mismatch:{len(telemetry_rows)}!={len(command_rows)}"
        )
    mismatch_steps: list[int] = []
    command_change_steps: list[int] = []
    for row in telemetry_rows:
        step = int(row.get("physics_step", -1))
        for phase in ("before", "after"):
            actual = row.get(phase, {}).get("float64_hex", {})
            if any(actual.get(arm) != expected.get(arm) for arm in ("left", "right")):
                mismatch_steps.append(step)
        for arm in ("left", "right"):
            value = row.get(f"commanded_{arm}_gripper_normalized")
            if value is not None:
                try:
                    matches = float64_hex(float(value)) == expected.get(arm)
                except (TypeError, ValueError):
                    matches = False
                if not matches:
                    command_change_steps.append(step)
    mismatch_steps = sorted(set(mismatch_steps))
    command_change_steps = sorted(set(command_change_steps))
    if mismatch_steps:
        reasons.append(f"drive_target_readback_changed_steps:{mismatch_steps}")
    if command_change_steps:
        reasons.append(f"different_gripper_command_emitted_steps:{command_change_steps}")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "comparison": "exact_float64_bytes_without_rounding",
        "anchor_float64_hex": expected,
        "telemetry_row_count": len(telemetry_rows),
        "command_row_count": len(command_rows),
        "readback_mismatch_steps": mismatch_steps,
        "different_gripper_command_steps": command_change_steps,
    }


def relative_pose_retention_gate(reference_dir: Path, *, base: Any, helper: Any) -> Mapping[str, Any]:
    from bwm_smoke.stage3_reference import load_reference_window

    window = load_reference_window(
        reference_dir,
        tb_global=TPG_LOCAL,
        te_global=TE_LOCAL,
        history_frames=9,
        expected_frames=REFERENCE_FRAMES,
    )
    metadata = read_json(Path(reference_dir) / "metadata.json")
    active = (
        window.left_eef_pose_wxyz
        if metadata["active_arm"] == "left"
        else window.right_eef_pose_wxyz
    )
    target_name = helper.SOURCE_TARGETS["stack_blocks_two"]
    target = window.actor_pose_wxyz[:, window.actor_names.index(target_name)]
    translations: list[np.ndarray] = []
    rotations: list[np.ndarray] = []
    for target_pose, eef_pose in zip(target[TPG_LOCAL:], active[TPG_LOCAL:]):
        translation, rotation = base.relative_pose(target_pose, eef_pose)
        translations.append(np.asarray(translation, dtype=np.float64))
        rotations.append(np.asarray(rotation, dtype=np.float64))
    translation_array = np.asarray(translations)
    rotation_array = np.asarray(rotations)
    finite = bool(np.isfinite(translation_array).all() and np.isfinite(rotation_array).all())
    if finite:
        translation_drift = float(
            np.linalg.norm(translation_array - translation_array[0], axis=-1).max()
        )
        rotation_drift = float(
            base.quat_geodesic(
                rotation_array,
                np.repeat(rotation_array[0:1], len(rotation_array), axis=0),
            ).max()
        )
    else:
        translation_drift = float("nan")
        rotation_drift = float("nan")
    reasons: list[str] = []
    if not finite:
        reasons.append("target_eef_relative_pose_nonfinite")
    if not math.isfinite(translation_drift) or translation_drift > RELATIVE_TRANSLATION_LIMIT_M:
        reasons.append(f"target_eef_relative_translation_drift_m:{translation_drift}")
    if not math.isfinite(rotation_drift) or rotation_drift > RELATIVE_ROTATION_LIMIT_RAD:
        reasons.append(f"target_eef_relative_rotation_drift_rad:{rotation_drift}")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "translation_drift_m_max": translation_drift,
        "translation_limit_m": RELATIVE_TRANSLATION_LIMIT_M,
        "rotation_drift_rad_max": rotation_drift,
        "rotation_limit_rad": RELATIVE_ROTATION_LIMIT_RAD,
    }


def classify_active_compliance(
    inherited_reasons: Sequence[str],
    *,
    task: str,
    branch: str,
    telemetry_gate: Mapping[str, Any],
    relative_pose_gate: Mapping[str, Any],
) -> Mapping[str, Any]:
    hard = [str(reason) for reason in inherited_reasons]
    report_only: list[str] = []
    prospective = task == "stack_blocks_two" and branch in ("A", "A_prime")
    if prospective and telemetry_gate.get("passed") and relative_pose_gate.get("passed"):
        kept: list[str] = []
        for reason in hard:
            if reason.startswith(ACTIVE_GRIPPER_DRIFT_PREFIX):
                report_only.append(reason)
            else:
                kept.append(reason)
        hard = kept
    else:
        if not telemetry_gate.get("passed"):
            hard.extend(f"drive_target_telemetry:{reason}" for reason in telemetry_gate.get("reasons", []))
        if not relative_pose_gate.get("passed"):
            hard.extend(f"relative_pose_retention:{reason}" for reason in relative_pose_gate.get("reasons", []))
    return {
        "passed": not hard,
        "hard_fail_reasons": hard,
        "report_only_active_gripper_compliance": report_only,
        "prospective_rule_applied": bool(prospective),
    }


def bind_frozen_mask_metrics(base: Any, helper: Any) -> str:
    """Repair diagnostics only; never alter simulator frames or thresholds."""

    if hasattr(helper, "mask_metrics"):
        return "helper_existing_mask_metrics"
    if not hasattr(base, "mask_metrics"):
        raise RuntimeError("frozen_base_mask_metrics_unavailable")
    helper.mask_metrics = base.mask_metrics
    return "frozen_base_mask_metrics_alias_for_cpu_diagnostics"


def prepare_runtime() -> tuple[Any, Any, Any, Any, Any]:
    current = load_current_runner()
    current.PROTOCOL = PROTOCOL
    current.RUNNER_VERSION = "professor_confirmed_stack_active_compliance_wrapper_v1_1"
    current.APPROVAL_STATUS = APPROVAL_STATUS
    current.TASKS = TASKS
    current.BRANCHES = BRANCHES
    current.MAXIMUM_SIMULATOR_EXECUTIONS = MAXIMUM_SIMULATOR_EXECUTIONS
    parent = current.load_parent()
    parent.PROTOCOL = PROTOCOL
    parent.APPROVAL_STATUS = APPROVAL_STATUS
    parent.TASKS = TASKS
    base, helper, approved = parent.load_dependencies()
    mask_metrics_source = bind_frozen_mask_metrics(base, helper)
    approved.PROTOCOL = PROTOCOL
    approved.PROTOCOL_STATUS = PROTOCOL_STATUS
    approved.MASK_METRICS_SOURCE = mask_metrics_source
    original_make_adapter = parent.make_adapter
    original_branch_gate = approved.branch_gate

    def telemetry_make_adapter(*args: Any, **kwargs: Any) -> Any:
        adapter, metadata, active, active_obj = original_make_adapter(*args, **kwargs)
        raw_dir = Path(args[1] if len(args) > 1 else kwargs["raw_dir"])
        branch = str(args[3] if len(args) > 3 else kwargs["branch"])
        if branch in BRANCHES:
            anchor = install_drive_target_telemetry(adapter, raw_dir)
            root = raw_dir.parents[3]
            boundary = read_json(root / "tasks/stack_blocks_two/checkpoint/boundary.json")
            held = boundary["held_low_level_state"]
            expected = {
                "left": float64_hex(held["left_gripper_drive_target"]),
                "right": float64_hex(held["right_gripper_drive_target"]),
            }
            actual = anchor["drive_target"]["float64_hex"]
            gate = {
                "passed": actual == expected,
                "comparison": "exact_float64_bytes_without_rounding",
                "expected_boundary_float64_hex": expected,
                "actual_restored_float64_hex": actual,
            }
            write_json(raw_dir / "gripper_drive_target_anchor_gate.json", gate)
            if not gate["passed"]:
                raise RuntimeError("restored_gripper_drive_target_not_byte_identical")
        return adapter, metadata, active, active_obj

    def compliance_branch_gate(reference_dir: Path, **kwargs: Any) -> Mapping[str, Any]:
        gate = dict(original_branch_gate(reference_dir, **kwargs))
        task = str(kwargs["task"])
        branch = str(kwargs["branch"])
        root = Path(reference_dir).parents[2]
        raw_dir = root / "tasks" / task / "raw" / branch
        anchor = read_json(raw_dir / "gripper_drive_target_anchor.json")
        telemetry = load_lines(raw_dir / "gripper_drive_target_readback.jsonl")
        commands = load_lines(raw_dir / "commands.jsonl")
        telemetry_gate = validate_drive_target_telemetry(
            anchor=anchor,
            telemetry_rows=telemetry,
            command_rows=commands,
        )
        relative_gate = relative_pose_retention_gate(reference_dir, base=base, helper=helper)
        classification = classify_active_compliance(
            gate["reasons"],
            task=task,
            branch=branch,
            telemetry_gate=telemetry_gate,
            relative_pose_gate=relative_gate,
        )
        gate.update(
            passed=classification["passed"],
            reasons=classification["hard_fail_reasons"],
            active_gripper_compliance_report_only=classification[
                "report_only_active_gripper_compliance"
            ],
            active_gripper_compliance_rule=(
                "report_only_with_exact_unchanged_drive_target_proof"
                if branch in ("A", "A_prime")
                else "hard_gate_0.01_unchanged"
            ),
            drive_target_telemetry_gate=telemetry_gate,
            target_eef_relative_pose_retention_gate=relative_gate,
            professor_confirmed_protocol=True,
            protocol=PROTOCOL,
            protocol_status=PROTOCOL_STATUS,
        )
        write_json(Path(reference_dir) / "gate.json", gate)
        return gate

    parent.make_adapter = telemetry_make_adapter
    approved.branch_gate = compliance_branch_gate
    parent.load_dependencies = lambda: (base, helper, approved)
    current.load_parent = lambda: parent
    return current, parent, base, helper, approved


def copy_branch_telemetry(artifact_root: Path, branch: str) -> None:
    raw_dir = Path(artifact_root) / "tasks/stack_blocks_two/raw" / branch
    reference_dir = Path(artifact_root) / "references/stack_blocks_two" / branch
    if not reference_dir.is_dir():
        return
    names = (
        "gripper_drive_target_anchor.json",
        "gripper_drive_target_anchor_gate.json",
        "gripper_drive_target_readback.jsonl",
    )
    for name in names:
        source = raw_dir / name
        if source.is_file():
            shutil.copy2(source, reference_dir / name)
    provenance_path = reference_dir / "phase_provenance.json"
    provenance = read_json(provenance_path)
    provenance["gripper_drive_target_telemetry"] = {
        name: {
            "source_path": str(raw_dir / name),
            "source_sha256": sha256_file(raw_dir / name),
            "destination_path": str(reference_dir / name),
            "destination_sha256": sha256_file(reference_dir / name),
        }
        for name in names
        if (reference_dir / name).is_file()
    }
    write_json(provenance_path, provenance)
    metadata_path = reference_dir / "metadata.json"
    metadata = read_json(metadata_path)
    metadata.update(
        protocol=PROTOCOL,
        approval_status=APPROVAL_STATUS,
        professor_confirmed_active_gripper_compliance=True,
        phase_provenance_sha256=sha256_file(provenance_path),
    )
    metadata["file_sha256"] = {
        path.name: sha256_file(path)
        for path in sorted(reference_dir.iterdir())
        if path.is_file() and path.name not in {"metadata.json", "run_result.json"}
    }
    write_json(metadata_path, metadata)


def stack_boundary_child(args: argparse.Namespace) -> int:
    current, _, _, _, _ = prepare_runtime()
    return int(current.stack_boundary_child(args))


def branch_child(args: argparse.Namespace) -> int:
    if args.task != "stack_blocks_two" or args.branch not in BRANCHES or int(args.seed) != SEED:
        raise ValueError("branch_outside_professor_confirmed_stack_scope")
    current, _, _, _, _ = prepare_runtime()
    status = int(current.branch_child(args))
    copy_branch_telemetry(args.artifact_root, args.branch)
    return status


def marker_path(root: Path, mode: str, branch: str) -> Path:
    if mode == "stack-boundary":
        return Path(root) / "executions/01_stack_common_boundary.json"
    return Path(root) / "executions" / f"branch_stack_blocks_two_{branch}.json"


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


def run_child(args: argparse.Namespace, mode: str, branch: str, index: int) -> Mapping[str, Any]:
    process_dir = args.artifact_root / "processes" / f"{index:02d}_{mode}_stack_{branch}_seed000"
    process_dir.mkdir(parents=True, exist_ok=False)
    command = [
        str(args.python),
        str(Path(__file__).resolve()),
        mode,
        "--project-root", str(args.project_root),
        "--robotwin-root", str(args.robotwin_root),
        "--artifact-root", str(args.artifact_root),
        "--move-preregistration", str(args.move_preregistration),
    ]
    if mode == "branch":
        command.extend(["--task", "stack_blocks_two", "--branch", branch, "--seed", "0", "--execution-index", str(index)])
    write_json(process_dir / "command.json", command)
    config = yaml.safe_load((args.project_root / "configs/stage3_simulator.yaml").read_text(encoding="utf-8"))
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update({str(key): str(value) for key, value in config["runtime_environment"]["child_process"].items()})
    project_src = str((args.project_root / "src").resolve())
    inherited = [item for item in env.get("PYTHONPATH", "").split(os.pathsep) if item]
    resolved = [str((args.project_root / item).resolve()) if not Path(item).is_absolute() else item for item in inherited]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([project_src, *resolved]))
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
    marker = read_json(marker_path(args.artifact_root, mode, branch)) if marker_path(args.artifact_root, mode, branch).is_file() else {}
    record = {
        "mode": mode,
        "branch": branch,
        "execution_index": index,
        "command": command,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "runtime_seconds": time.monotonic() - started,
        "peak_gpu_memory_mib": max((int(row.get("memory_used_mib", 0)) for row in samples), default=0),
        "counts_as_simulator_execution": bool(marker),
        "counts_as_scientific_launch": bool(marker.get("scientific_launch", False)),
        "intervention_command_emitted": bool(marker.get("intervention_command_emitted", False)),
        "marker": marker,
    }
    write_json(process_dir / "gpu_samples.json", samples)
    write_json(process_dir / "process.json", record)
    return record


def verify_preflight(args: argparse.Namespace) -> Mapping[str, Any]:
    current, _, _, _, _ = prepare_runtime()
    inherited = current.verify_preflight(args)
    failed_manifest = IMMUTABLE_FAILED_ROOT / "SHA256SUMS"
    protocol_path = args.project_root / CONFIRMED_PROTOCOL_PATH
    checks = {
        "passed": False,
        "inherited": inherited,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "current_runner": {"actual": sha256_file(Path(__file__).with_name(CURRENT_RUNNER_FILENAME)), "expected": CURRENT_RUNNER_SHA256},
        "confirmed_protocol": {"path": str(protocol_path), "actual": sha256_file(protocol_path) if protocol_path.is_file() else None, "expected": CONFIRMED_PROTOCOL_SHA256},
        "immutable_failed_stack_A": {"path": str(failed_manifest), "actual": sha256_file(failed_manifest) if failed_manifest.is_file() else None, "expected": IMMUTABLE_FAILED_SHA256SUMS_SHA256},
        "scope": {"tasks": list(TASKS), "branches": list(BRANCHES), "seed": SEED, "maximum_simulator_executions": MAXIMUM_SIMULATOR_EXECUTIONS},
    }
    checks["passed"] = bool(
        inherited["passed"]
        and checks["current_runner"]["actual"] == CURRENT_RUNNER_SHA256
        and checks["confirmed_protocol"]["actual"] == CONFIRMED_PROTOCOL_SHA256
        and checks["immutable_failed_stack_A"]["actual"] == IMMUTABLE_FAILED_SHA256SUMS_SHA256
    )
    return checks


def finalise(args: argparse.Namespace, processes: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    current, _, base, _, approved = prepare_runtime()
    reference_dirs = [args.artifact_root / "references/stack_blocks_two" / branch for branch in BRANCHES]
    references = []
    for branch, path in zip(BRANCHES, reference_dirs):
        gate = read_json(path / "gate.json") if (path / "gate.json").is_file() else {"passed": False, "status": "not_generated"}
        references.append({"branch": branch, "path": str(path), "passed": bool(gate.get("passed")), "gate": gate})
    shared = approved.shared_history_gate(reference_dirs, base) if all((path / "gate.json").is_file() for path in reference_dirs) else {"passed": False, "status": "three_references_not_available"}
    write_json(args.artifact_root / "gates/stack_shared_history.json", shared)
    manifest = {
        "protocol": PROTOCOL,
        "protocol_status": PROTOCOL_STATUS,
        "approval_status": APPROVAL_STATUS,
        "immutable_prior_stack_A_reclassified": False,
        "prior_stack_A_classification": "Scientific FAIL under the executed frozen protocol",
        "valid_reference_count": sum(int(row["passed"]) for row in references),
        "reference_count": len(references),
        "references": references,
        "shared_history": shared,
        "processes": list(processes),
        "simulator_execution_count": sum(int(row["counts_as_simulator_execution"]) for row in processes),
        "scientific_launch_count": sum(int(row["counts_as_scientific_launch"]) for row in processes),
        "retry_count": 0,
        "stage4_authorised": False,
        "created_at_utc": utc_now(),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_json(args.artifact_root / "stage3_stack_active_compliance_manifest.json", manifest)
    files = [path for path in args.artifact_root.rglob("*") if path.is_file() and path.name != "SHA256SUMS"]
    (args.artifact_root / "SHA256SUMS").write_text(
        "\n".join(f"{sha256_file(path)}  {path.relative_to(args.artifact_root)}" for path in sorted(files)) + "\n",
        encoding="utf-8",
    )
    return manifest


def orchestrate(args: argparse.Namespace) -> int:
    if args.artifact_root.exists():
        raise RuntimeError("professor_confirmed_stack_active_compliance_root_exists")
    args.artifact_root.mkdir(parents=True, exist_ok=False)
    for name in (Path(__file__).name, CURRENT_RUNNER_FILENAME):
        shutil.copy2(Path(__file__).with_name(name), args.artifact_root / name)
    preflight = verify_preflight(args)
    write_json(args.artifact_root / "preflight/input_gate.json", preflight)
    if not preflight["passed"]:
        write_json(args.artifact_root / "STOPPED.json", {"reason": "preflight_failed", "simulator_executions": 0})
        return 10
    processes: list[Mapping[str, Any]] = []
    boundary = run_child(args, "stack-boundary", "boundary", 1)
    processes.append(boundary)
    write_json(args.artifact_root / "process_ledger.json", processes)
    if boundary["exit_code"] != 0:
        finalise(args, processes)
        return 30 if boundary["exit_code"] == 30 else 20
    for index, branch in enumerate(BRANCHES, start=2):
        row = run_child(args, "branch", branch, index)
        processes.append(row)
        write_json(args.artifact_root / "process_ledger.json", processes)
        if row["exit_code"] not in (0, 30):
            write_json(args.artifact_root / "STOPPED.json", {"reason": "shared_integrity_or_engineering_failure", "branch": branch})
            finalise(args, processes)
            return 21
    if len(processes) > MAXIMUM_SIMULATOR_EXECUTIONS:
        raise AssertionError("simulator_execution_limit_exceeded")
    manifest = finalise(args, processes)
    return 0 if manifest["valid_reference_count"] == 3 and manifest["shared_history"]["passed"] else 40


def self_test() -> int:
    unchanged = {"passed": True, "reasons": []}
    result = classify_active_compliance(
        ["active_gripper_drift:0.0107"],
        task="stack_blocks_two",
        branch="A",
        telemetry_gate=unchanged,
        relative_pose_gate=unchanged,
    )
    assert result["passed"] and result["report_only_active_gripper_compliance"]
    a0 = classify_active_compliance(
        ["active_gripper_drift:0.0107"],
        task="stack_blocks_two",
        branch="A0",
        telemetry_gate=unchanged,
        relative_pose_gate=unchanged,
    )
    assert not a0["passed"]
    assert TASKS == ("stack_blocks_two",) and MAXIMUM_SIMULATOR_EXECUTIONS == 4
    print(json.dumps({"passed": True, "tests": 3}, sort_keys=True))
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
    for name in ("project_root", "robotwin_root", "artifact_root", "move_preregistration"):
        setattr(args, name, getattr(args, name).resolve())
    if args.mode == "stack-boundary":
        return stack_boundary_child(args)
    if args.mode == "branch":
        return branch_child(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
