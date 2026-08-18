#!/usr/bin/env python3
"""Orchestrate the frozen simulator-only Stage 3 hard gates."""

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

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bwm_smoke.simulator_sidecar import sha256_file  # noqa: E402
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


def run_screening(args, config, controller) -> Mapping[str, Any]:
    _require_gate(args.artifact_root)
    screen_root = args.artifact_root / "screening"
    screen_root.mkdir(parents=True, exist_ok=False)
    accepted = {}
    rejected = []
    _write_json(args.artifact_root / "rejected_candidates.json", rejected)
    start = int(config["scope"]["candidate_seed_start"])
    stop = int(config["scope"]["candidate_seed_stop_inclusive"])
    for task in TASKS:
        found = False
        for seed in range(start, stop + 1):
            seed_root = screen_root / task / f"seed_{seed:03d}"
            approach_probe_root = seed_root / "approach_probe"
            approach_probe_process = controller.run(
                _child_command(
                    args.python,
                    args.robotwin_root,
                    task=task,
                    seed=seed,
                    output_dir=approach_probe_root,
                    approach_probe_only=True,
                ),
                seed_root / "_process" / "approach_probe",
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
                rejected.append(record)
                _write_json(args.artifact_root / "rejected_candidates.json", rejected)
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
                seed_root / "_process" / "canonical_common_prefix",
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
                rejected.append(record)
                _write_json(args.artifact_root / "rejected_candidates.json", rejected)
                continue
            common_evaluation = evaluate_common_prefix_state(task, canonical_root, config)
            _write_json(
                seed_root / "common_prefix_evaluation.json",
                asdict(common_evaluation),
            )
            if not common_evaluation.passed:
                record = {
                    "task": task,
                    "seed": seed,
                    "candidate_id": None,
                    "accepted": False,
                    "reasons": list(common_evaluation.reasons),
                    "evidence": common_evaluation.evidence,
                    "canonical_process": canonical_process,
                    "approach_probe_process": approach_probe_process,
                    **approach_probe_hashes,
                    "canonical_commands_sha256": sha256_file(
                        canonical_root / "commands.jsonl"
                    ),
                }
                rejected.append(record)
                _write_json(args.artifact_root / "rejected_candidates.json", rejected)
                continue
            for candidate in frozen_candidate_specs(config, task):
                root = seed_root / candidate.candidate_id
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
                    evaluation = evaluate_candidate_triplet(task, roots, config)
                    record = {
                        "task": task,
                        "seed": seed,
                        "candidate_id": candidate.candidate_id,
                        "accepted": evaluation.passed,
                        "reasons": list(evaluation.reasons),
                        "evidence": evaluation.evidence,
                        "processes": processes,
                    }
                record["canonical_process"] = canonical_process
                record["canonical_commands_sha256"] = sha256_file(canonical_root / "commands.jsonl")
                record["approach_probe_process"] = approach_probe_process
                record.update(approach_probe_hashes)
                _write_json(root / "evaluation.json", record)
                if record["accepted"]:
                    accepted[task] = {
                        "task": task,
                        "seed": seed,
                        "candidate_id": candidate.candidate_id,
                        "variable": candidate.variable,
                        "A": candidate.a_value,
                        "A_prime": candidate.a_prime_value,
                        "canonical_common_prefix": str(canonical_root.relative_to(args.artifact_root)),
                        "canonical_commands_sha256": sha256_file(canonical_root / "commands.jsonl"),
                        "canonical_metadata_sha256": sha256_file(canonical_root / "metadata.json"),
                        "approach_probe": str(
                            approach_probe_root.relative_to(args.artifact_root)
                        ),
                        **approach_probe_hashes,
                        "screening_evidence": record["evidence"],
                    }
                    found = True
                    break
                rejected.append(record)
                _write_json(args.artifact_root / "rejected_candidates.json", rejected)
            if found:
                break
        if not found:
            raise RuntimeError(f"No accepted simulator state in frozen range for {task}")
    report = {
        "status": "accepted_simulator_states_frozen",
        "selection_policy": config["scope"]["selection_policy"],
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
        evaluation = evaluate_candidate_triplet(task, roots, config)
        _write_json(root / "evaluation.json", asdict(evaluation))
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
    parser.add_argument("command", choices=("gate", "screen", "generate"))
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
        elif args.command == "screen":
            report = run_screening(args, config, controller)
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
