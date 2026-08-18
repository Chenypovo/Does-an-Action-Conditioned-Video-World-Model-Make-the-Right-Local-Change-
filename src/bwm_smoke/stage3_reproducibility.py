"""Five-repeat simulator reproducibility hard gate."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import h5py

from .simulator_sidecar import SimulatorSnapshot, compare_snapshots, sha256_file, validate_sidecar


@dataclass(frozen=True)
class RepeatComparison:
    repeat_index: int
    passed: bool
    initial_metrics: Mapping[str, float]
    terminal_metrics: Mapping[str, float]
    command_sha256: str
    canonical_command_sha256: str
    failures: Tuple[str, ...]


@dataclass(frozen=True)
class ReproducibilityResult:
    passed: bool
    task: str
    seed: int
    repeats: Tuple[RepeatComparison, ...]


def _snapshot(root: Path, frame_index: int) -> SimulatorSnapshot:
    with h5py.File(Path(root) / "sidecar.hdf5", "r") as sidecar:
        names = tuple(json.loads(sidecar.attrs["actor_names_json"]))
        actor_pose = sidecar["frames/actors/pose_wxyz"][frame_index]
        return SimulatorSnapshot(
            actor_pose_wxyz={name: actor_pose[index] for index, name in enumerate(names)},
            left_eef_pose_wxyz=sidecar["frames/eef/left_pose_wxyz"][frame_index],
            right_eef_pose_wxyz=sidecar["frames/eef/right_pose_wxyz"][frame_index],
            left_gripper=float(sidecar["frames/eef/left_gripper"][frame_index]),
            right_gripper=float(sidecar["frames/eef/right_gripper"][frame_index]),
            camera_intrinsic_cv=sidecar["frames/camera/intrinsic_cv"][frame_index],
            camera_extrinsic_cv=sidecar["frames/camera/extrinsic_cv"][frame_index],
            camera_cam2world_gl=sidecar["frames/camera/cam2world_gl"][frame_index],
            rgb=sidecar["frames/rgb/head_camera"][frame_index],
        )


def evaluate_reproducibility(
    roots: Sequence[Path], config: Mapping[str, Any], *, task: str, seed: int
) -> ReproducibilityResult:
    gate = config["reproducibility_gate"]
    expected = int(gate["independent_repeats"])
    if len(roots) != expected:
        raise ValueError(f"Expected exactly {expected} independent repeats")
    metadata = []
    actor_map_hashes = []
    command_hashes = []
    canonical_command_hashes = []
    for root in roots:
        validation = validate_sidecar(root)
        if not validation.passed:
            raise ValueError(f"Invalid repeat sidecar {root}: {validation.errors}")
        item = json.loads((Path(root) / "metadata.json").read_text(encoding="utf-8"))
        if item.get("status") != "repro_prefix_complete":
            raise ValueError(f"Repeat is not a completed common prefix: {root}")
        metadata.append(item)
        actor_map_hashes.append(sha256_file(Path(root) / "actor_id_map.json"))
        command_hashes.append(sha256_file(Path(root) / "commands.jsonl"))
        canonical = item.get("canonical_common_prefix")
        if not isinstance(canonical, Mapping) or not canonical.get("commands_sha256"):
            raise ValueError(f"Repeat does not identify a canonical command log: {root}")
        canonical_command_hashes.append(str(canonical["commands_sha256"]))
    tbs = {int(item["tb_global"]) for item in metadata}
    if len(tbs) != 1:
        raise ValueError("Repeated common prefixes ended at different t_b indices")
    tb = next(iter(tbs))
    reference_initial = _snapshot(roots[0], 0)
    reference_terminal = _snapshot(roots[0], tb)
    comparisons = []
    for index, root in enumerate(roots):
        initial = compare_snapshots(reference_initial, _snapshot(root, 0), gate["initial"])
        terminal = compare_snapshots(
            reference_terminal, _snapshot(root, tb), gate["common_prefix_terminal"]
        )
        failures = [f"initial:{name}" for name in initial.failed_metrics]
        failures.extend(f"terminal:{name}" for name in terminal.failed_metrics)
        if actor_map_hashes[index] != actor_map_hashes[0]:
            failures.append("actor_id_map_hash")
        if command_hashes[index] != canonical_command_hashes[index]:
            failures.append("canonical_command_log_hash")
        if canonical_command_hashes[index] != canonical_command_hashes[0]:
            failures.append("canonical_command_source_hash")
        comparisons.append(
            RepeatComparison(
                repeat_index=index,
                passed=not failures,
                initial_metrics=initial.metrics,
                terminal_metrics=terminal.metrics,
                command_sha256=command_hashes[index],
                canonical_command_sha256=canonical_command_hashes[index],
                failures=tuple(failures),
            )
        )
    passed = all(item.passed for item in comparisons)
    return ReproducibilityResult(passed, task, int(seed), tuple(comparisons))
