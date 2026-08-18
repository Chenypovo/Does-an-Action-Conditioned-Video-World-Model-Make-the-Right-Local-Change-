#!/usr/bin/env python3
"""Resume an interrupted frozen simulator-only Stage 3 screening run.

This filename intentionally does not match ``scripts/run_stage3_*.py`` so the
recovery launcher cannot change the source hash frozen into canonical-prefix
artifacts.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Mapping

import h5py
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bwm_smoke.simulator_sidecar import sha256_file, validate_sidecar  # noqa: E402
from bwm_smoke.stage3_execution import (  # noqa: E402
    BRANCHES,
    TASKS,
    frozen_candidate_specs,
    project_source_hashes,
)
from bwm_smoke.stage3_reference import (  # noqa: E402
    load_reference_window,
    reference_file_hashes,
    validate_normalisation_contract,
)
from bwm_smoke.stage3_reproducibility import evaluate_reproducibility  # noqa: E402
from bwm_smoke.stage3_screening import (  # noqa: E402
    evaluate_candidate_triplet,
    evaluate_common_prefix_state,
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")


class RepeatedHang(RuntimeError):
    pass


class RunController:
    def __init__(
        self,
        timeout_seconds: int,
        identical_hang_limit: int,
        child_environment: Mapping[str, str] | None = None,
    ):
        self.timeout_seconds = int(timeout_seconds)
        self.identical_hang_limit = int(identical_hang_limit)
        self.child_environment = {
            str(key): str(value) for key, value in (child_environment or {}).items()
        }
        self.last_hang_signature = None
        self.consecutive_hangs = 0

    def run(self, command: list[str], log_dir: Path) -> Mapping[str, Any]:
        log_dir.mkdir(parents=True, exist_ok=False)
        stdout_path = log_dir / "stdout.log"
        stderr_path = log_dir / "stderr.log"
        started = time.monotonic()
        timed_out = False
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                env={**os.environ, **self.child_environment},
            )
            try:
                exit_code = process.wait(timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    exit_code = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    exit_code = process.wait(timeout=10)
        runtime = time.monotonic() - started
        stderr_tail = stderr_path.read_bytes()[-4096:]
        signature = None
        if timed_out:
            signature = sha256(stderr_tail).hexdigest()
            if signature == self.last_hang_signature:
                self.consecutive_hangs += 1
            else:
                self.last_hang_signature = signature
                self.consecutive_hangs = 1
        else:
            self.last_hang_signature = None
            self.consecutive_hangs = 0
        record = {
            "command": command,
            "exit_code": int(exit_code),
            "timed_out": timed_out,
            "runtime_seconds": runtime,
            "stdout_sha256": sha256_file(stdout_path),
            "stderr_sha256": sha256_file(stderr_path),
            "hang_signature": signature,
            "consecutive_identical_hangs": self.consecutive_hangs,
        }
        _write_json(log_dir / "process.json", record)
        if timed_out and self.consecutive_hangs >= self.identical_hang_limit:
            raise RepeatedHang(
                f"Identical simulator hang repeated {self.consecutive_hangs} times; "
                f"signature={signature}, last_log={log_dir}"
            )
        return record


def _child_command(
    python: Path,
    robotwin_root: Path,
    *,
    task: str,
    seed: int,
    output_dir: Path,
    branch: str = "A",
    candidate_id: str | None = None,
    common_prefix_only: bool = False,
    approach_probe_only: bool = False,
    canonical_prefix_dir: Path | None = None,
    approach_probe_dir: Path | None = None,
    shared_command_source_dir: Path | None = None,
) -> list[str]:
    command = [
        str(python),
        str(PROJECT_ROOT / "scripts" / "run_stage3_simulator.py"),
        "--robotwin-root",
        str(robotwin_root),
        "run-one",
        "--task",
        task,
        "--seed",
        str(seed),
        "--branch",
        branch,
        "--output-dir",
        str(output_dir),
    ]
    if approach_probe_only:
        command.append("--approach-probe-only")
    elif common_prefix_only:
        command.append("--common-prefix-only")
    else:
        if candidate_id is None:
            raise ValueError("candidate_id is required for branch execution")
        command.extend(("--candidate-id", str(candidate_id)))
    if canonical_prefix_dir is not None:
        command.extend(("--canonical-prefix-dir", str(canonical_prefix_dir)))
    if approach_probe_dir is not None:
        command.extend(("--approach-probe-dir", str(approach_probe_dir)))
    if shared_command_source_dir is not None:
        command.extend(
            ("--shared-command-source-dir", str(shared_command_source_dir))
        )
    return command


def run_gate(args, config, controller) -> Mapping[str, Any]:
    gate_root = args.artifact_root / "reproducibility"
    gate_root.mkdir(parents=True, exist_ok=False)
    seed = int(config["reproducibility_gate"]["frozen_gate_seed"])
    repeat_count = int(config["reproducibility_gate"]["independent_repeats"])
    task_reports = {}
    for task in TASKS:
        task_root = gate_root / task
        approach_probe_root = task_root / "approach_probe"
        approach_probe_process = controller.run(
            _child_command(
                args.python,
                args.robotwin_root,
                task=task,
                seed=seed,
                output_dir=approach_probe_root,
                approach_probe_only=True,
            ),
            task_root / "_process" / "approach_probe",
        )
        if approach_probe_process["exit_code"] != 0:
            task_reports[task] = {
                "passed": False,
                "reason": "approach_probe_process_failed",
                "approach_probe_process": approach_probe_process,
            }
            continue
        approach_probe_hashes = {
            "approach_probe_commands_sha256": sha256_file(
                approach_probe_root / "commands.jsonl"
            ),
            "approach_probe_metadata_sha256": sha256_file(
                approach_probe_root / "metadata.json"
            ),
        }
        canonical_root = task_root / "canonical_common_prefix"
        canonical_process = controller.run(
            _child_command(
                args.python,
                args.robotwin_root,
                task=task,
                seed=seed,
                output_dir=canonical_root,
                common_prefix_only=True,
                approach_probe_dir=approach_probe_root,
            ),
            task_root / "_process" / "canonical_common_prefix",
        )
        if canonical_process["exit_code"] != 0:
            task_reports[task] = {
                "passed": False,
                "reason": "canonical_common_prefix_process_failed",
                "canonical_process": canonical_process,
                "approach_probe_process": approach_probe_process,
                **approach_probe_hashes,
            }
            continue
        roots = []
        process_records = []
        for repeat in range(repeat_count):
            root = gate_root / task / f"repeat_{repeat:02d}"
            roots.append(root)
            process_records.append(
                controller.run(
                    _child_command(
                        args.python,
                        args.robotwin_root,
                        task=task,
                        seed=seed,
                        output_dir=root,
                        common_prefix_only=True,
                        canonical_prefix_dir=canonical_root,
                    ),
                    gate_root / task / "_process" / f"repeat_{repeat:02d}",
                )
            )
        if any(item["exit_code"] != 0 for item in process_records):
            task_reports[task] = {
                "passed": False,
                "reason": "one_or_more_repeat_processes_failed",
                "canonical_process": canonical_process,
                "approach_probe_process": approach_probe_process,
                **approach_probe_hashes,
                "canonical_commands_sha256": sha256_file(canonical_root / "commands.jsonl"),
                "processes": process_records,
            }
        else:
            result = evaluate_reproducibility(roots, config, task=task, seed=seed)
            task_reports[task] = {
                **asdict(result),
                "canonical_process": canonical_process,
                "approach_probe_process": approach_probe_process,
                **approach_probe_hashes,
                "canonical_commands_sha256": sha256_file(canonical_root / "commands.jsonl"),
                "processes": process_records,
            }
    report = {
        "passed": all(item["passed"] for item in task_reports.values()),
        "seed": seed,
        "tasks": task_reports,
    }
    _write_json(args.artifact_root / "reproducibility_gate.json", report)
    return report


def _require_gate(artifact_root: Path) -> None:
    path = artifact_root / "reproducibility_gate.json"
    if not path.is_file() or not json.loads(path.read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError("Reproducibility gate has not passed; screening is forbidden")


def _run_triplet(args, controller, task, seed, candidate_id, root, canonical_prefix_dir):
    roots = {branch: root / branch for branch in BRANCHES}
    process_records = {}
    for branch in BRANCHES:
        shared_command_source_dir = roots["A"] if branch == "A_prime" else None
        process_records[branch] = controller.run(
            _child_command(
                args.python,
                args.robotwin_root,
                task=task,
                seed=seed,
                branch=branch,
                candidate_id=candidate_id,
                output_dir=roots[branch],
                canonical_prefix_dir=canonical_prefix_dir,
                shared_command_source_dir=shared_command_source_dir,
            ),
            root / "_process" / branch,
        )
    return roots, process_records


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _partition_unsampled_terminal_contacts(root: Path) -> Mapping[str, Any] | None:
    """Keep post-t_e contacts raw but outside the synchronized frame stream.

    The adapter assigns contacts to the nearest sample index.  A branch can
    finish a few physics steps after the fixed terminal frame without reaching
    the next sampling step.  Those terminal contacts therefore point at the
    next, unrecorded frame.  They are outside the evaluation window and must
    not be relabelled as an earlier frame.  Preserve them verbatim in a
    dedicated audit stream and leave ``contacts.jsonl`` frame-synchronized.
    """

    root = Path(root)
    audit_path = root / "contact_frame_partition_audit.json"
    if audit_path.is_file():
        audit = _read_json(audit_path)
        validation = validate_sidecar(root)
        if not validation.passed:
            raise ValueError(
                f"Previously partitioned sidecar is invalid {root}: {validation.errors}"
            )
        return audit

    contacts_path = root / "contacts.jsonl"
    metadata_path = root / "metadata.json"
    sidecar_path = root / "sidecar.hdf5"
    for path in (contacts_path, metadata_path, sidecar_path):
        if not path.is_file():
            raise FileNotFoundError(f"Completed branch is missing {path.name}: {root}")

    with h5py.File(sidecar_path, "r") as sidecar:
        frame_indices = sidecar["frames/frame_index"][:]
        physics_steps = sidecar["frames/physics_step"][:]
    frame_count = len(frame_indices)
    if frame_count == 0:
        raise ValueError(f"Cannot partition contacts for empty sidecar: {root}")
    if not np.array_equal(frame_indices, np.arange(frame_count, dtype=np.int64)):
        raise ValueError(f"Cannot partition non-contiguous sidecar: {root}")
    final_frame_index = frame_count - 1
    final_physics_step = int(physics_steps[-1])

    raw_lines = contacts_path.read_text(encoding="utf-8").splitlines(keepends=True)
    parsed = [json.loads(line) for line in raw_lines]
    unsampled_indices = [
        index
        for index, record in enumerate(parsed)
        if int(record["frame_index"]) >= frame_count
    ]
    if not unsampled_indices:
        return None
    if any(int(parsed[index]["frame_index"]) != frame_count for index in unsampled_indices):
        raise ValueError(f"Contact skips beyond the next unsampled frame: {root}")
    if any(
        int(parsed[index]["physics_step"]) <= final_physics_step
        for index in unsampled_indices
    ):
        raise ValueError(f"Out-of-range contact is not after the terminal sample: {root}")

    metadata = _read_json(metadata_path)
    original_sha256 = sha256_file(contacts_path)
    expected_sha256 = metadata.get("file_sha256", {}).get("contacts.jsonl")
    if expected_sha256 != original_sha256:
        raise ValueError(f"Pre-partition contacts hash mismatch: {root}")

    unsampled_path = root / "contacts_unsampled_after_te.jsonl"
    if unsampled_path.exists():
        raise FileExistsError(f"Un-audited terminal contact partition already exists: {root}")
    unsampled_index_set = set(unsampled_indices)
    synchronized_lines = [
        line for index, line in enumerate(raw_lines) if index not in unsampled_index_set
    ]
    unsampled_lines = [raw_lines[index] for index in unsampled_indices]
    unsampled_path.write_text("".join(unsampled_lines), encoding="utf-8")
    temporary_contacts = root / "contacts.synchronized.tmp.jsonl"
    temporary_contacts.write_text("".join(synchronized_lines), encoding="utf-8")
    os.replace(temporary_contacts, contacts_path)

    partition = {
        "status": "terminal_unsampled_contacts_partitioned",
        "semantics": (
            "Raw contacts whose nearest sample index was not captured after fixed t_e "
            "are preserved verbatim outside the synchronized contact stream."
        ),
        "original_contacts_sha256": original_sha256,
        "synchronized_contacts_sha256": sha256_file(contacts_path),
        "unsampled_contacts_sha256": sha256_file(unsampled_path),
        "unsampled_contact_count": len(unsampled_indices),
        "original_line_numbers_one_based": [index + 1 for index in unsampled_indices],
        "final_recorded_frame_index": final_frame_index,
        "final_recorded_physics_step": final_physics_step,
        "unrecorded_nearest_frame_index": frame_count,
    }
    metadata["terminal_unsampled_contact_partition"] = partition
    metadata["file_sha256"]["contacts.jsonl"] = partition[
        "synchronized_contacts_sha256"
    ]
    metadata["file_sha256"][unsampled_path.name] = partition[
        "unsampled_contacts_sha256"
    ]
    _write_json(metadata_path, metadata)
    _write_json(audit_path, partition)

    validation = validate_sidecar(root)
    if not validation.passed:
        raise ValueError(f"Partitioned sidecar is invalid {root}: {validation.errors}")
    return partition


def _recover_completed_triplet_without_evaluation(
    args,
    config,
    *,
    task: str,
    seed: int,
    candidate_id: str,
    root: Path,
    canonical_process: Mapping[str, Any],
    canonical_commands_sha256: str,
    approach_probe_process: Mapping[str, Any],
    approach_probe_hashes: Mapping[str, str],
) -> Mapping[str, Any] | None:
    """Finish evaluation after a workflow-only failure without rerunning physics."""

    roots = {branch: root / branch for branch in BRANCHES}
    process_paths = {
        branch: root / "_process" / branch / "process.json" for branch in BRANCHES
    }
    if not all(path.is_file() for path in process_paths.values()):
        return None
    processes = {branch: _read_json(path) for branch, path in process_paths.items()}
    if any(process.get("exit_code") != 0 for process in processes.values()):
        return None
    required = (
        "actor_id_map.json",
        "commands.jsonl",
        "contacts.jsonl",
        "metadata.json",
        "sidecar.hdf5",
    )
    if not all(
        (branch_root / name).is_file()
        for branch_root in roots.values()
        for name in required
    ):
        return None

    partitions = {
        branch: partition
        for branch, branch_root in roots.items()
        if (partition := _partition_unsampled_terminal_contacts(branch_root)) is not None
    }
    evaluation = evaluate_candidate_triplet(task, roots, config)
    record = {
        "task": task,
        "seed": int(seed),
        "candidate_id": candidate_id,
        "accepted": evaluation.passed,
        "reasons": list(evaluation.reasons),
        "evidence": evaluation.evidence,
        "processes": processes,
        "canonical_process": canonical_process,
        "canonical_commands_sha256": canonical_commands_sha256,
        "approach_probe_process": approach_probe_process,
        **dict(approach_probe_hashes),
        "recovered_completed_triplet_without_physics_rerun": True,
        "contact_frame_partitions": partitions,
    }
    _write_json(root / "evaluation.json", record)
    _append_jsonl(
        args.artifact_root / "workflow_recoveries.jsonl",
        {
            "status": "completed_triplet_evaluated_without_physics_rerun",
            "task": task,
            "seed": int(seed),
            "candidate_id": candidate_id,
            "candidate_root": str(root.relative_to(args.artifact_root)),
            "accepted": evaluation.passed,
            "contact_frame_partition_branches": sorted(partitions),
            "recovered_at_unix_seconds": time.time(),
        },
    )
    return record


def _next_resume_root(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.name}__resume_{index:02d}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"No free resume directory for {path}")


def _rejection_fingerprint(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        record.get("task"),
        record.get("seed"),
        record.get("candidate_id"),
        tuple(record.get("reasons", ())),
        record.get("interrupted_artifact"),
    )


def _append_rejection_once(
    artifact_root: Path,
    rejected: list[Mapping[str, Any]],
    record: Mapping[str, Any],
) -> None:
    fingerprint = _rejection_fingerprint(record)
    if all(_rejection_fingerprint(item) != fingerprint for item in rejected):
        rejected.append(record)
        _write_json(artifact_root / "rejected_candidates.json", rejected)


def _record_interruption(
    artifact_root: Path,
    rejected: list[Mapping[str, Any]],
    *,
    task: str,
    seed: int,
    candidate_id: str | None,
    interrupted_root: Path,
    resume_reason: str,
) -> None:
    if (interrupted_root / "invalid_recovery_attempt.json").is_file():
        return
    relative_root = str(interrupted_root.relative_to(artifact_root))
    if any(item.get("interrupted_artifact") == relative_root for item in rejected):
        return
    record = {
        "task": task,
        "seed": seed,
        "candidate_id": candidate_id,
        "accepted": False,
        "reasons": [resume_reason],
        "interrupted_artifact": relative_root,
        "recovery_policy": "rerun_same_frozen_candidate_in_new_suffixed_directory",
    }
    _append_rejection_once(artifact_root, rejected, record)


def _load_reusable_process(
    output_root: Path,
    process_root: Path,
    required_outputs: tuple[str, ...],
) -> Mapping[str, Any] | None:
    process_path = process_root / "process.json"
    if not process_path.is_file():
        return None
    process = _read_json(process_path)
    if process.get("exit_code") != 0:
        return process
    if all((output_root / name).is_file() for name in required_outputs):
        return process
    return None


def _load_reusable_process_attempt(
    output_root: Path,
    process_root: Path,
    required_outputs: tuple[str, ...],
) -> tuple[Path, Path, Mapping[str, Any] | None]:
    """Use the direct attempt, or the latest complete resume attempt.

    Interrupted approach-probe runs can leave the successful process record in
    a suffixed directory.  A later recovery must reuse that exact output/process
    pair instead of rerunning an already completed seed.  Partial newer resume
    directories are ignored.
    """

    direct = _load_reusable_process(output_root, process_root, required_outputs)
    if direct is not None:
        return output_root, process_root, direct

    prefix = f"{output_root.name}__resume_"
    attempts = sorted(
        (
            candidate
            for candidate in output_root.parent.glob(f"{prefix}*")
            if candidate.is_dir()
        ),
        key=lambda candidate: candidate.name,
        reverse=True,
    )
    for candidate_output in attempts:
        suffix = candidate_output.name[len(output_root.name) :]
        candidate_process = process_root.with_name(process_root.name + suffix)
        reusable = _load_reusable_process(
            candidate_output, candidate_process, required_outputs
        )
        if reusable is not None:
            return candidate_output, candidate_process, reusable
    return output_root, process_root, None


def _candidate_evaluation_paths(seed_root: Path, candidate_id: str) -> list[Path]:
    paths = []
    direct = seed_root / candidate_id / "evaluation.json"
    if direct.is_file() and not (direct.parent / "invalid_recovery_attempt.json").is_file():
        paths.append(direct)
    paths.extend(
        path
        for path in sorted(seed_root.glob(f"{candidate_id}__resume_*/evaluation.json"))
        if not (path.parent / "invalid_recovery_attempt.json").is_file()
    )
    return paths


def _accepted_state_record(
    args,
    task: str,
    seed: int,
    candidate,
    seed_root: Path,
    candidate_root: Path,
    canonical_root: Path,
    approach_probe_root: Path,
    evaluation_record: Mapping[str, Any],
) -> Mapping[str, Any]:
    return {
        "task": task,
        "seed": seed,
        "candidate_id": candidate.candidate_id,
        "variable": candidate.variable,
        "A": candidate.a_value,
        "A_prime": candidate.a_prime_value,
        "canonical_common_prefix": str(canonical_root.relative_to(args.artifact_root)),
        "canonical_commands_sha256": sha256_file(canonical_root / "commands.jsonl"),
        "canonical_metadata_sha256": sha256_file(canonical_root / "metadata.json"),
        "approach_probe": str(approach_probe_root.relative_to(args.artifact_root)),
        "approach_probe_commands_sha256": sha256_file(
            approach_probe_root / "commands.jsonl"
        ),
        "approach_probe_metadata_sha256": sha256_file(
            approach_probe_root / "metadata.json"
        ),
        "screening_candidate": str(candidate_root.relative_to(args.artifact_root)),
        "screening_evidence": evaluation_record["evidence"],
    }


def _existing_accepted_state(args, config, screen_root: Path, task: str):
    specs = {item.candidate_id: item for item in frozen_candidate_specs(config, task)}
    records = []
    for path in screen_root.glob(f"{task}/seed_*/**/evaluation.json"):
        record = _read_json(path)
        candidate = specs.get(record.get("candidate_id"))
        if record.get("accepted") and candidate is not None:
            records.append((int(record["seed"]), candidate.candidate_id, path, record, candidate))
    if not records:
        return None
    seed, _, path, record, candidate = sorted(records, key=lambda item: (item[0], item[1]))[0]
    seed_root = next(parent for parent in path.parents if parent.name.startswith("seed_"))
    return _accepted_state_record(
        args,
        task,
        seed,
        candidate,
        seed_root,
        path.parent,
        seed_root / "canonical_common_prefix",
        seed_root / "approach_probe",
        record,
    )


def run_screening(
    args,
    config,
    controller,
    *,
    resume_reason: str | None = None,
) -> Mapping[str, Any]:
    _require_gate(args.artifact_root)
    screen_root = args.artifact_root / "screening"
    resume = resume_reason is not None
    screen_root.mkdir(parents=True, exist_ok=resume)
    accepted = {}
    rejected_path = args.artifact_root / "rejected_candidates.json"
    rejected = _read_json(rejected_path) if resume and rejected_path.is_file() else []
    if not isinstance(rejected, list):
        raise TypeError("rejected_candidates.json must contain a list")
    _write_json(rejected_path, rejected)
    if resume:
        _append_jsonl(
            args.artifact_root / "workflow_resumptions.jsonl",
            {
                "resume_reason": resume_reason,
                "screening_root": str(screen_root),
                "started_at_unix_seconds": time.time(),
            },
        )
    start = int(config["scope"]["candidate_seed_start"])
    stop = int(config["scope"]["candidate_seed_stop_inclusive"])
    for task in TASKS:
        if resume:
            existing_accepted = _existing_accepted_state(args, config, screen_root, task)
            if existing_accepted is not None:
                accepted[task] = existing_accepted
                continue
        found = False
        for seed in range(start, stop + 1):
            seed_root = screen_root / task / f"seed_{seed:03d}"
            approach_probe_root = seed_root / "approach_probe"
            approach_process_root = seed_root / "_process" / "approach_probe"
            if resume:
                (
                    approach_probe_root,
                    approach_process_root,
                    approach_probe_process,
                ) = _load_reusable_process_attempt(
                    approach_probe_root,
                    approach_process_root,
                    ("commands.jsonl", "metadata.json"),
                )
            else:
                approach_probe_process = None
            if approach_probe_process is None:
                if resume and (approach_probe_root.exists() or approach_process_root.exists()):
                    _record_interruption(
                        args.artifact_root,
                        rejected,
                        task=task,
                        seed=seed,
                        candidate_id=None,
                        interrupted_root=approach_probe_root,
                        resume_reason=resume_reason,
                    )
                    approach_probe_root = _next_resume_root(approach_probe_root)
                    approach_process_root = _next_resume_root(approach_process_root)
                approach_probe_process = controller.run(
                    _child_command(
                        args.python,
                        args.robotwin_root,
                        task=task,
                        seed=seed,
                        output_dir=approach_probe_root,
                        approach_probe_only=True,
                    ),
                    approach_process_root,
                )
            if approach_probe_process["exit_code"] != 0:
                record = {
                    "task": task,
                    "seed": seed,
                    "candidate_id": None,
                    "accepted": False,
                    "reasons": ["approach_probe_process_failed"],
                    "approach_probe_process": approach_probe_process,
                }
                _write_json(seed_root / "approach_probe_failure.json", record)
                _append_rejection_once(args.artifact_root, rejected, record)
                continue
            approach_probe_hashes = {
                "approach_probe_commands_sha256": sha256_file(
                    approach_probe_root / "commands.jsonl"
                ),
                "approach_probe_metadata_sha256": sha256_file(
                    approach_probe_root / "metadata.json"
                ),
            }
            canonical_root = seed_root / "canonical_common_prefix"
            canonical_process_root = seed_root / "_process" / "canonical_common_prefix"
            if resume:
                (
                    canonical_root,
                    canonical_process_root,
                    canonical_process,
                ) = _load_reusable_process_attempt(
                    canonical_root,
                    canonical_process_root,
                    ("commands.jsonl", "metadata.json"),
                )
            else:
                canonical_process = None
            if canonical_process is None:
                if resume and (canonical_root.exists() or canonical_process_root.exists()):
                    _record_interruption(
                        args.artifact_root,
                        rejected,
                        task=task,
                        seed=seed,
                        candidate_id=None,
                        interrupted_root=canonical_root,
                        resume_reason=resume_reason,
                    )
                    canonical_root = _next_resume_root(canonical_root)
                    canonical_process_root = _next_resume_root(canonical_process_root)
                canonical_process = controller.run(
                    _child_command(
                        args.python,
                        args.robotwin_root,
                        task=task,
                        seed=seed,
                        output_dir=canonical_root,
                        common_prefix_only=True,
                        approach_probe_dir=approach_probe_root,
                    ),
                    canonical_process_root,
                )
            if canonical_process["exit_code"] != 0:
                record = {
                    "task": task,
                    "seed": seed,
                    "candidate_id": None,
                    "accepted": False,
                    "reasons": ["canonical_common_prefix_process_failed"],
                    "canonical_process": canonical_process,
                    "approach_probe_process": approach_probe_process,
                    **approach_probe_hashes,
                }
                _write_json(seed_root / "canonical_failure.json", record)
                _append_rejection_once(args.artifact_root, rejected, record)
                continue
            common_evaluation_path = seed_root / "common_prefix_evaluation.json"
            if resume and common_evaluation_path.is_file():
                common_evaluation_record = _read_json(common_evaluation_path)
            else:
                common_evaluation = evaluate_common_prefix_state(task, canonical_root, config)
                common_evaluation_record = asdict(common_evaluation)
                _write_json(common_evaluation_path, common_evaluation_record)
            if not common_evaluation_record["passed"]:
                record = {
                    "task": task,
                    "seed": seed,
                    "candidate_id": None,
                    "accepted": False,
                    "reasons": list(common_evaluation_record["reasons"]),
                    "evidence": common_evaluation_record["evidence"],
                    "canonical_process": canonical_process,
                    "approach_probe_process": approach_probe_process,
                    **approach_probe_hashes,
                    "canonical_commands_sha256": sha256_file(
                        canonical_root / "commands.jsonl"
                    ),
                }
                _append_rejection_once(args.artifact_root, rejected, record)
                continue
            for candidate in frozen_candidate_specs(config, task):
                root = seed_root / candidate.candidate_id
                if resume:
                    evaluation_paths = _candidate_evaluation_paths(
                        seed_root, candidate.candidate_id
                    )
                    if not evaluation_paths and root.exists():
                        recovered = _recover_completed_triplet_without_evaluation(
                            args,
                            config,
                            task=task,
                            seed=seed,
                            candidate_id=candidate.candidate_id,
                            root=root,
                            canonical_process=canonical_process,
                            canonical_commands_sha256=sha256_file(
                                canonical_root / "commands.jsonl"
                            ),
                            approach_probe_process=approach_probe_process,
                            approach_probe_hashes=approach_probe_hashes,
                        )
                        if recovered is not None:
                            if not recovered["accepted"]:
                                _append_rejection_once(
                                    args.artifact_root, rejected, recovered
                                )
                            evaluation_paths = _candidate_evaluation_paths(
                                seed_root, candidate.candidate_id
                            )
                    if evaluation_paths:
                        record = _read_json(evaluation_paths[-1])
                        if record["accepted"]:
                            accepted[task] = _accepted_state_record(
                                args,
                                task,
                                seed,
                                candidate,
                                seed_root,
                                evaluation_paths[-1].parent,
                                canonical_root,
                                approach_probe_root,
                                record,
                            )
                            found = True
                            break
                        continue
                    if root.exists():
                        _record_interruption(
                            args.artifact_root,
                            rejected,
                            task=task,
                            seed=seed,
                            candidate_id=candidate.candidate_id,
                            interrupted_root=root,
                            resume_reason=resume_reason,
                        )
                        root = _next_resume_root(root)
                roots, processes = _run_triplet(
                    args, controller, task, seed, candidate.candidate_id, root, canonical_root
                )
                if any(item["exit_code"] != 0 for item in processes.values()):
                    record = {
                        "task": task,
                        "seed": seed,
                        "candidate_id": candidate.candidate_id,
                        "accepted": False,
                        "reasons": ["one_or_more_branch_processes_failed"],
                        "processes": processes,
                    }
                else:
                    partitions = {
                        branch: partition
                        for branch, branch_root in roots.items()
                        if (
                            partition := _partition_unsampled_terminal_contacts(
                                branch_root
                            )
                        )
                        is not None
                    }
                    evaluation = evaluate_candidate_triplet(task, roots, config)
                    record = {
                        "task": task,
                        "seed": seed,
                        "candidate_id": candidate.candidate_id,
                        "accepted": evaluation.passed,
                        "reasons": list(evaluation.reasons),
                        "evidence": evaluation.evidence,
                        "processes": processes,
                        "contact_frame_partitions": partitions,
                    }
                record["canonical_process"] = canonical_process
                record["canonical_commands_sha256"] = sha256_file(canonical_root / "commands.jsonl")
                record["approach_probe_process"] = approach_probe_process
                record.update(approach_probe_hashes)
                _write_json(root / "evaluation.json", record)
                if record["accepted"]:
                    accepted[task] = _accepted_state_record(
                        args,
                        task,
                        seed,
                        candidate,
                        seed_root,
                        root,
                        canonical_root,
                        approach_probe_root,
                        record,
                    )
                    found = True
                    break
                _append_rejection_once(args.artifact_root, rejected, record)
            if found:
                break
        if not found:
            raise RuntimeError(f"No accepted simulator state in frozen range for {task}")
    report = {
        "status": "accepted_simulator_states_frozen",
        "selection_policy": config["scope"]["selection_policy"],
        "resumed_after_interruption": resume,
        "resume_reason": resume_reason,
        "accepted": accepted,
        "rejected_count": len(rejected),
        "rejected_ledger": "rejected_candidates.json",
    }
    _write_json(args.artifact_root / "accepted_states.json", report)
    return report


def _state_stats(path: Path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.asarray(data["state_pose"]["p01"]), np.asarray(data["state_pose"]["p99"])


def run_generation(args, config, controller) -> Mapping[str, Any]:
    _require_gate(args.artifact_root)
    accepted_path = args.artifact_root / "accepted_states.json"
    if not accepted_path.is_file():
        raise RuntimeError("Accepted simulator states are not frozen")
    accepted_report = json.loads(accepted_path.read_text(encoding="utf-8"))
    references_root = args.artifact_root / "references"
    references_root.mkdir(parents=True, exist_ok=False)
    p01, p99 = _state_stats(args.stat_json)
    references = []
    for task in TASKS:
        state = accepted_report["accepted"][task]
        state_id = f"{task}_seed_{int(state['seed']):03d}_{state['candidate_id']}"
        canonical_root = (args.artifact_root / state["canonical_common_prefix"]).resolve()
        try:
            canonical_root.relative_to(args.artifact_root.resolve())
        except ValueError as error:
            raise ValueError("Accepted canonical common prefix escapes artifact root") from error
        if sha256_file(canonical_root / "commands.jsonl") != state["canonical_commands_sha256"]:
            raise RuntimeError("Accepted canonical common-prefix command hash mismatch")
        if sha256_file(canonical_root / "metadata.json") != state["canonical_metadata_sha256"]:
            raise RuntimeError("Accepted canonical common-prefix metadata hash mismatch")
        root = references_root / state_id
        roots, processes = _run_triplet(
            args, controller, task, int(state["seed"]), state["candidate_id"], root,
            canonical_root,
        )
        if any(item["exit_code"] != 0 for item in processes.values()):
            raise RuntimeError(f"Independent reference generation failed for frozen {state_id}")
        partitions = {
            branch: partition
            for branch, branch_root in roots.items()
            if (partition := _partition_unsampled_terminal_contacts(branch_root))
            is not None
        }
        evaluation = evaluate_candidate_triplet(task, roots, config)
        _write_json(
            root / "evaluation.json",
            {**asdict(evaluation), "contact_frame_partitions": partitions},
        )
        if not evaluation.passed:
            raise RuntimeError(
                f"Frozen accepted state failed independent reference regeneration: "
                f"{state_id}: {evaluation.reasons}"
            )
        for branch in BRANCHES:
            metadata = json.loads((roots[branch] / "metadata.json").read_text(encoding="utf-8"))
            window = load_reference_window(
                roots[branch],
                tb_global=int(metadata["tb_global"]),
                te_global=int(metadata["te_global"]),
            )
            references.append(
                {
                    "reference_id": f"{state_id}_{branch}",
                    "state_id": state_id,
                    "task": task,
                    "seed": int(state["seed"]),
                    "candidate_id": state["candidate_id"],
                    "branch": branch,
                    "tb_global": int(metadata["tb_global"]),
                    "t_delta_global": int(evaluation.evidence["t_delta_global"]),
                    "tc_global": int(evaluation.evidence["tc_global"]),
                    "te_global": int(metadata["te_global"]),
                    "window_start_global": window.window_start_global,
                    "effective_frames": len(window.eef14),
                    "history_rgb_sha256": list(window.history_rgb_sha256),
                    "normalisation": validate_normalisation_contract(window, p01, p99),
                    "file_sha256": reference_file_hashes(roots[branch]),
                }
            )
    if len(references) != 9:
        raise AssertionError(f"Expected exactly nine references, got {len(references)}")
    manifest = {
        "status": "stage3_references_complete_waiting_stage4_approval",
        "project_config_sha256": sha256_file(PROJECT_ROOT / "configs" / "stage3_simulator.yaml"),
        "project_source_sha256": project_source_hashes(PROJECT_ROOT),
        "provenance": config["provenance"],
        "runtime_environment": config["runtime_environment"],
        "normalisation_stat_json": str(args.stat_json),
        "normalisation_stat_sha256": sha256_file(args.stat_json),
        "accepted_states_sha256": sha256_file(accepted_path),
        "reference_count": len(references),
        "references": references,
    }
    _write_json(args.artifact_root / "stage3_manifest.json", manifest)
    return manifest


def _prepare_child_environment(config: Mapping[str, Any]) -> Mapping[str, str]:
    values = {
        str(key): str(value)
        for key, value in config["runtime_environment"]["child_process"].items()
    }
    required = {
        "VK_ICD_FILENAMES",
        "XDG_RUNTIME_DIR",
        "XDG_CACHE_HOME",
        "CUDA_HOME",
        "TORCH_CUDA_ARCH_LIST",
        "CUBLAS_WORKSPACE_CONFIG",
        "PYTHONHASHSEED",
    }
    missing = sorted(required.difference(values))
    if missing:
        raise RuntimeError(f"Frozen child environment is incomplete: {missing}")
    icd_path = Path(values["VK_ICD_FILENAMES"])
    if not icd_path.is_file():
        raise FileNotFoundError(f"Frozen Vulkan ICD is missing: {icd_path}")
    expected_icd_hash = config["provenance"]["gpu_environment"]["vulkan_icd_sha256"]
    if sha256_file(icd_path) != expected_icd_hash:
        raise RuntimeError("Frozen Vulkan ICD hash mismatch")
    cuda_home = Path(values["CUDA_HOME"])
    if not (cuda_home / "bin" / "nvcc").is_file():
        raise FileNotFoundError(f"Frozen CUDA toolkit is missing: {cuda_home}")
    for key in ("XDG_RUNTIME_DIR", "XDG_CACHE_HOME"):
        Path(values[key]).mkdir(parents=True, exist_ok=True)
    Path(values["XDG_RUNTIME_DIR"]).chmod(0o700)
    return values


def _parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=("gate", "screen", "screen-resume", "generate")
    )
    parser.add_argument(
        "--artifact-root", type=Path, default=Path("/root/autodl-tmp/stage3/artifacts/stage3_simulator")
    )
    parser.add_argument(
        "--robotwin-root", type=Path, default=Path("/root/autodl-tmp/stage3/upstreams/RoboTwin")
    )
    parser.add_argument(
        "--python", type=Path, default=Path("/root/autodl-tmp/stage3/envs/robotwin-venv/bin/python")
    )
    parser.add_argument(
        "--stat-json",
        type=Path,
        default=Path("/root/autodl-tmp/stage1/upstreams/boundless-world-model/demo/stat.json"),
    )
    parser.add_argument(
        "--resume-reason",
        help="Recorded reason for resuming an interrupted simulator-only screening run.",
    )
    return parser


def main():
    args = _parser().parse_args()
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "stage3_simulator.yaml").read_text(encoding="utf-8")
    )
    args.artifact_root.mkdir(parents=True, exist_ok=True)
    try:
        child_environment = _prepare_child_environment(config)
        controller = RunController(
            config["process_control"]["per_process_timeout_seconds"],
            config["process_control"]["identical_consecutive_hang_limit"],
            child_environment=child_environment,
        )
        if args.command == "gate":
            report = run_gate(args, config, controller)
        elif args.command in ("screen", "screen-resume"):
            if args.command == "screen-resume" and not args.resume_reason:
                raise ValueError("screen-resume requires --resume-reason")
            if args.command == "screen" and args.resume_reason:
                raise ValueError("--resume-reason is only valid with screen-resume")
            report = run_screening(
                args,
                config,
                controller,
                resume_reason=args.resume_reason,
            )
        else:
            report = run_generation(args, config, controller)
    except RepeatedHang as error:
        report = {"status": "stopped_after_repeated_identical_hang", "error": str(error)}
        _write_json(args.artifact_root / "repeated_hang_stop.json", report)
        _append_jsonl(args.artifact_root / "workflow_failures.jsonl", report)
        print(json.dumps(report, sort_keys=True), file=sys.stderr)
        return 2
    except Exception as error:
        report = {
            "status": "workflow_failed",
            "error_type": type(error).__name__,
            "error": str(error),
        }
        _write_json(args.artifact_root / "workflow_failure.json", report)
        _append_jsonl(args.artifact_root / "workflow_failures.jsonl", report)
        print(json.dumps(report, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
