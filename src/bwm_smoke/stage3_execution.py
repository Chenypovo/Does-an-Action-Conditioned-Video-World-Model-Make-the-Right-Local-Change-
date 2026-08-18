"""Frozen Stage 3 RoboTwin candidate execution.

No BWM code is imported or executed here.  Each call creates a new RoboTwin
scene, runs one common prefix, and either stops at ``t_b`` or executes one of
the three simulator branches through the fixed ``t_e``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Tuple

import numpy as np
import yaml

from .robotwin_sidecar_adapter import (
    GRIPPER_HOLD_MODES,
    HeldLowLevelState,
    RoboTwinSidecarAdapter,
    actor_source_ids,
)
from .simulator_sidecar import sha256_file


TASKS = ("adjust_bottle", "stack_blocks_two", "move_can_pot")
BRANCHES = ("A", "A_prime", "A0")


def project_source_hashes(project_root: Path) -> Mapping[str, str]:
    """Hash every Python/config file that can affect a Stage 3 run."""
    root = Path(project_root).resolve()
    paths = [root / "configs" / "stage3_simulator.yaml"]
    paths.extend((
        root / "environment" / "robotwin_runtime.patch",
        root / "environment" / "stage3_requirements.txt",
    ))
    paths.extend(sorted((root / "src" / "bwm_smoke").glob("*.py")))
    paths.extend(sorted((root / "scripts").glob("run_stage3_*.py")))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Stage 3 source files: {missing}")
    return {str(path.relative_to(root)): sha256_file(path) for path in paths}


@dataclass(frozen=True)
class CandidateSpec:
    candidate_id: str
    variable: str
    a_value: Any
    a_prime_value: Any

    def branch_value(self, branch: str) -> Any:
        if branch == "A":
            return self.a_value
        if branch == "A_prime":
            return self.a_prime_value
        if branch == "A0":
            return None
        raise ValueError(f"Unknown branch {branch!r}")


def _with_gripper_drive_targets(
    held: HeldLowLevelState, targets: Mapping[str, Any]
) -> HeldLowLevelState:
    if set(targets) != {"left", "right"}:
        raise ValueError("Preserved gripper drive targets must contain left and right")
    values = {arm: float(targets[arm]) for arm in ("left", "right")}
    if not all(np.isfinite(value) and 0.0 <= value <= 1.0 for value in values.values()):
        raise ValueError("Preserved gripper drive targets must be finite values in [0,1]")
    return replace(
        held,
        left_gripper_drive_target=values["left"],
        right_gripper_drive_target=values["right"],
    )


def _with_active_gripper_preload(
    held: HeldLowLevelState, active_arm: str, offset: float
) -> HeldLowLevelState:
    if active_arm not in {"left", "right"}:
        raise ValueError(f"Unknown active arm: {active_arm!r}")
    offset = float(offset)
    if not np.isfinite(offset) or not 0.0 < offset <= 1.0:
        raise ValueError("Active gripper preload offset must be finite and in (0,1]")
    targets = {
        "left": held.left_gripper,
        "right": held.right_gripper,
    }
    targets[active_arm] = max(0.0, targets[active_arm] - offset)
    return _with_gripper_drive_targets(held, targets)


def frozen_candidate_specs(config: Mapping[str, Any], task_name: str) -> Tuple[CandidateSpec, ...]:
    if task_name not in TASKS:
        raise ValueError(f"Task outside frozen scope: {task_name!r}")
    task = config["tasks"][task_name]
    if task_name == "adjust_bottle":
        result = []
        for index, pair in enumerate(task["lift_candidate_pairs_m"]):
            result.append(CandidateSpec(f"lift_{index:02d}", "post_grasp_lift_height_m", pair["A"], pair["A_prime"]))
        for index, pair in enumerate(task["placement_candidate_pairs_m"]):
            result.append(CandidateSpec(f"placement_{index:02d}", "placement_distance_m", pair["A"], pair["A_prime"]))
        return tuple(result)
    if task_name == "stack_blocks_two":
        return tuple(
            CandidateSpec(f"contact_nearmiss_{index:02d}", "lateral_contact_offset_m", contact, near)
            for index, (contact, near) in enumerate(
                zip(task["contact_offsets_m"], task["near_miss_offsets_m"])
            )
        )
    if task_name == "move_can_pot":
        result = []
        for distance in task["transport_distances_m"]:
            for pair_index, pair in enumerate(task["direction_pairs_degrees"]):
                result.append(
                    CandidateSpec(
                        f"direction_d{int(round(distance * 100)):02d}_p{pair_index:02d}",
                        "post_grasp_planar_transport_direction",
                        {"distance_m": distance, "angle_degrees": pair["A"]},
                        {"distance_m": distance, "angle_degrees": pair["A_prime"]},
                    )
                )
        return tuple(result)
    raise ValueError(f"Task outside frozen scope: {task_name!r}")


def _load_robotwin_task(robotwin_root: Path, task_name: str, seed: int, config: Mapping[str, Any]):
    root = Path(robotwin_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module(f"envs.{task_name}")
    task = getattr(module, task_name)()
    global_config = importlib.import_module("envs._GLOBAL_CONFIGS")
    config_path = Path(global_config.CONFIGS_PATH) / "demo_clean.yml"
    args = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    args["task_name"] = task_name
    args["task_config"] = "demo_clean"
    args["render_freq"] = 0
    args["save_freq"] = None
    args["save_data"] = False
    args["collect_data"] = False
    args["need_plan"] = True
    args["camera"]["head_camera_type"] = config["simulator"]["head_camera_type"]
    args["camera"]["collect_head_camera"] = True
    args["camera"]["collect_wrist_camera"] = False
    embodiment_map = yaml.safe_load(
        (Path(global_config.CONFIGS_PATH) / "_embodiment_config.yml").read_text(encoding="utf-8")
    )
    embodiment = args["embodiment"]
    if len(embodiment) != 1:
        raise ValueError("Stage 3 is frozen to one dual-arm embodiment")
    robot_file = (root / embodiment_map[embodiment[0]]["file_path"]).resolve()
    embodiment_config = yaml.safe_load((robot_file / "config.yml").read_text(encoding="utf-8"))
    args["left_robot_file"] = str(robot_file)
    args["right_robot_file"] = str(robot_file)
    args["left_embodiment_config"] = embodiment_config
    args["right_embodiment_config"] = embodiment_config
    args["dual_arm_embodied"] = True
    args["embodiment_name"] = embodiment[0]
    task.setup_demo(now_ep_num=0, seed=int(seed), **args)
    return task, args


def _arm_tag(task: Any, task_name: str):
    arm_type = importlib.import_module("envs.utils").ArmTag
    if task_name == "adjust_bottle":
        return arm_type("right" if task.qpose_tag == 1 else "left")
    if task_name == "stack_blocks_two":
        return arm_type("left" if task.block1.get_pose().p[0] < 0 else "right")
    return task.arm_tag


def _related_actors(task: Any, task_name: str) -> Mapping[str, Any]:
    if task_name == "adjust_bottle":
        return {"bottle": task.bottle}
    if task_name == "stack_blocks_two":
        return {"red_block": task.block1, "green_block": task.block2}
    if task_name == "move_can_pot":
        return {"can": task.can, "pot": task.pot}
    raise ValueError(task_name)

def _robot_body_identity(robot: Any) -> Mapping[str, Any]:
    names: set[str] = set()
    actor_ids: set[int] = set()
    for arm in ("left", "right"):
        articulation = getattr(robot, f"{arm}_entity")
        if not hasattr(articulation, "get_links"):
            raise ValueError(f"{arm} robot articulation does not expose links")
        for link in articulation.get_links():
            raw_name = link.get_name() if hasattr(link, "get_name") else link.name
            names.add(str(raw_name))
            actor_ids.update(actor_source_ids(link))
    if not actor_ids:
        raise ValueError("Robot has no per-scene body actor IDs")
    return {"names": sorted(names), "actor_ids": sorted(actor_ids)}

def _first_target_gripper_contact_physics_step(
    root: Path, metadata: Mapping[str, Any], task_name: str
) -> int:
    transported = {
        "adjust_bottle": "bottle",
        "stack_blocks_two": "red_block",
        "move_can_pot": "can",
    }[task_name]
    target_ids = set(int(value) for value in metadata["related_actor_ids"][transported])
    gripper_names = set(str(value) for value in metadata["robot_gripper_body_names"])
    steps = []
    for line in (Path(root) / "contacts.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        ids = {int(record["body0_actor_id"]), int(record["body1_actor_id"])}
        names = {str(record["body0"]), str(record["body1"])}
        if ids & target_ids and names & gripper_names:
            steps.append(int(record["physics_step"]))
    if not steps:
        raise RuntimeError("approach_probe_has_no_simulator_recorded_target_contact")
    return min(steps)


def _write_rebased_command_continuation(
    source_path: Path,
    destination_path: Path,
    *,
    after_source_physics_step: int,
    first_destination_physics_step: int,
) -> Mapping[str, Any]:
    """Freeze the post-t_b remainder of a probe with destination-local step indices."""
    records = [
        json.loads(line)
        for line in Path(source_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [
        record
        for record in records
        if int(record.get("physics_step", -1)) > int(after_source_physics_step)
    ]
    if not selected:
        raise RuntimeError("approach_probe_has_no_post_tb_continuation_commands")
    destination_records = []
    for offset, record in enumerate(selected):
        payload = dict(record)
        payload["physics_step"] = int(first_destination_physics_step) + offset
        destination_records.append(payload)
    destination_path = Path(destination_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in destination_records),
        encoding="utf-8",
    )
    return {
        "filename": destination_path.name,
        "sha256": sha256_file(destination_path),
        "command_count": len(destination_records),
        "source_first_physics_step": int(selected[0]["physics_step"]),
        "source_last_physics_step": int(selected[-1]["physics_step"]),
        "destination_first_physics_step": int(destination_records[0]["physics_step"]),
        "destination_last_physics_step": int(destination_records[-1]["physics_step"]),
    }



def _grasp_action_sequence(
    task: Any, task_name: str, arm: Any
) -> tuple[Any, list[Any]]:
    """Plan the deterministic grasp and expose its pre-contact first action."""
    actor_attribute = {
        "adjust_bottle": "bottle",
        "stack_blocks_two": "block1",
        "move_can_pot": "can",
    }[task_name]
    actor = getattr(task, actor_attribute)
    planned_arm, actions = task.grasp_actor(actor, arm_tag=arm, pre_grasp_dis=0.05)
    actions = list(actions)
    if not task.plan_success or len(actions) < 2:
        raise RuntimeError("shared_grasp_planner_failed")
    return planned_arm, actions


def _move_to_precontact(task: Any, task_name: str, arm: Any) -> None:
    """Execute only the pre-grasp move; no target contact is allowed yet."""
    planned_arm, actions = _grasp_action_sequence(task, task_name, arm)
    if not task.move((planned_arm, actions[:1])) or not task.plan_success:
        raise RuntimeError("shared_precontact_planner_failed")


def _shared_grasp_and_lift_from_precontact(
    task: Any, task_name: str, arm: Any, lift_m: float, retreat_y_m: float = 0.0
) -> None:
    """Continue the common grasp after ``t_b`` and perform the shared lift."""
    planned_arm, actions = _grasp_action_sequence(task, task_name, arm)
    if not task.move((planned_arm, actions[1:])):
        raise RuntimeError("shared_grasp_planner_failed")
    if not task.plan_success:
        raise RuntimeError("shared_grasp_planner_failed")
    lift_action = task.move_by_displacement(
        arm_tag=arm,
        y=float(retreat_y_m),
        z=float(lift_m),
        move_axis="world",
    )
    if not task.move(lift_action):
        raise RuntimeError("shared_initial_lift_planner_failed")
    if not task.plan_success:
        raise RuntimeError("shared_initial_lift_planner_failed")


def _execute_intervention(task: Any, task_name: str, arm: Any, spec: CandidateSpec, branch: str) -> None:
    value = spec.branch_value(branch)
    if task_name == "adjust_bottle":
        if spec.variable == "post_grasp_lift_height_m":
            action = task.move_by_displacement(arm_tag=arm, z=float(value), move_axis="world")
        elif spec.variable == "placement_distance_m":
            direction = -1.0 if str(arm) == "left" else 1.0
            action = task.move_by_displacement(arm_tag=arm, x=direction * float(value), move_axis="world")
        else:
            raise ValueError(spec.variable)
    elif task_name == "stack_blocks_two":
        red = np.asarray(task.block1.get_pose().p, dtype=np.float64)
        green = np.asarray(task.block2.get_pose().p, dtype=np.float64)
        desired = green + np.asarray([0.0, float(value), 0.05])
        delta = desired - red
        action = task.move_by_displacement(
            arm_tag=arm, x=float(delta[0]), y=float(delta[1]), z=float(delta[2]), move_axis="world"
        )
    elif task_name == "move_can_pot":
        can = np.asarray(task.can.get_pose().p[:2], dtype=np.float64)
        pot = np.asarray(task.pot.get_pose().p[:2], dtype=np.float64)
        direction = pot - can
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-9:
            raise RuntimeError("can_to_pot_direction_is_degenerate")
        direction /= norm
        angle = np.deg2rad(float(value["angle_degrees"]))
        rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        delta = rotation @ direction * float(value["distance_m"])
        action = task.move_by_displacement(
            arm_tag=arm, x=float(delta[0]), y=float(delta[1]), move_axis="world"
        )
    else:
        raise ValueError(task_name)
    if not task.move(action) or not task.plan_success:
        raise RuntimeError("intervention_planner_failed")


def execute_one(
    *,
    robotwin_root: Path,
    project_root: Path,
    output_dir: Path,
    task_name: str,
    seed: int,
    branch: str,
    candidate: CandidateSpec | None,
    common_prefix_only: bool = False,
    approach_probe_only: bool = False,
    approach_probe_dir: Path | None = None,
    canonical_prefix_dir: Path | None = None,
    shared_command_source_dir: Path | None = None,
    gripper_hold_mode: str | None = None,
    active_gripper_preload_offset: float | None = None,
    active_gripper_preload_feedback_gain: float | None = None,
) -> Mapping[str, Any]:
    """Execute one independently initialized simulator run and preserve failures."""
    if task_name not in TASKS:
        raise ValueError(f"Task outside frozen scope: {task_name}")
    if not common_prefix_only and branch not in BRANCHES:
        raise ValueError(f"Branch outside frozen scope: {branch}")
    if approach_probe_only and (
        common_prefix_only or approach_probe_dir is not None or canonical_prefix_dir is not None
    ):
        raise ValueError("Approach probe mode cannot be combined with replay modes")
    if approach_probe_dir is not None and (
        not common_prefix_only or canonical_prefix_dir is not None
    ):
        raise ValueError("Approach probe replay is only valid for canonical common-prefix creation")
    if shared_command_source_dir is not None and (
        common_prefix_only or approach_probe_only or branch != "A_prime"
    ):
        raise ValueError("Shared-command replay is only valid for an A_prime branch")
    if (
        not common_prefix_only
        and not approach_probe_only
        and branch == "A_prime"
        and shared_command_source_dir is None
    ):
        raise ValueError("A_prime requires the nominal A shared-command source")

    project_root = Path(project_root).resolve()
    config_path = project_root / "configs" / "stage3_simulator.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    configured_hold_mode = str(config["control"]["gripper_hold_mode"])
    gripper_hold_mode = configured_hold_mode if gripper_hold_mode is None else gripper_hold_mode
    if gripper_hold_mode not in GRIPPER_HOLD_MODES:
        raise ValueError(
            f"gripper_hold_mode must be one of {GRIPPER_HOLD_MODES}, got {gripper_hold_mode!r}"
        )
    if active_gripper_preload_offset is not None or active_gripper_preload_feedback_gain is not None:
        raise ValueError(
            "Post-grasp A0 preload diagnostics were superseded by the pre-contact A0 protocol"
        )
    output_dir = Path(output_dir)
    canonical_metadata = None
    canonical_commands = None
    canonical_continuation_commands = None
    if canonical_prefix_dir is not None:
        canonical_prefix_dir = Path(canonical_prefix_dir).resolve()
        canonical_metadata_path = canonical_prefix_dir / "metadata.json"
        canonical_commands = canonical_prefix_dir / "commands.jsonl"
        if not canonical_metadata_path.is_file() or not canonical_commands.is_file():
            raise FileNotFoundError("Canonical common-prefix sidecar is incomplete")
        canonical_metadata = json.loads(canonical_metadata_path.read_text(encoding="utf-8"))
        if canonical_metadata.get("status") != "repro_prefix_complete":
            raise ValueError("Canonical sidecar is not a completed common prefix")
        if (
            canonical_metadata.get("task") != task_name
            or int(canonical_metadata.get("seed", -1)) != int(seed)
        ):
            raise ValueError("Canonical common prefix task/seed mismatch")
        if canonical_metadata.get("project_config_sha256") != sha256_file(config_path):
            raise ValueError("Canonical common prefix config hash mismatch")
        if canonical_metadata.get("project_source_sha256") != project_source_hashes(project_root):
            raise ValueError("Canonical common prefix source hash mismatch")
        continuation = canonical_metadata.get("post_tb_shared_approach_continuation")
        if not isinstance(continuation, Mapping):
            raise ValueError("Canonical common prefix lacks frozen post-t_b continuation")
        if continuation.get("filename") != "post_tb_shared_approach_continuation.jsonl":
            raise ValueError("Canonical post-t_b continuation filename is not frozen")
        canonical_continuation_commands = canonical_prefix_dir / continuation["filename"]
        if not canonical_continuation_commands.is_file():
            raise FileNotFoundError("Canonical post-t_b continuation is missing")
        if sha256_file(canonical_continuation_commands) != continuation.get("sha256"):
            raise ValueError("Canonical post-t_b continuation hash mismatch")
    shared_source_metadata = None
    shared_source_commands = None
    shared_source_interval = None
    if shared_command_source_dir is not None:
        if canonical_metadata is None or candidate is None:
            raise ValueError("Shared-command replay requires canonical and candidate metadata")
        shared_command_source_dir = Path(shared_command_source_dir).resolve()
        shared_source_metadata_path = shared_command_source_dir / "metadata.json"
        shared_source_commands = shared_command_source_dir / "commands.jsonl"
        if not shared_source_metadata_path.is_file() or not shared_source_commands.is_file():
            raise FileNotFoundError("Nominal A shared-command source is incomplete")
        shared_source_metadata = json.loads(
            shared_source_metadata_path.read_text(encoding="utf-8")
        )
        if shared_source_metadata.get("status") != "reference_complete":
            raise ValueError("Nominal A shared-command source is not a completed reference")
        if (
            shared_source_metadata.get("task") != task_name
            or int(shared_source_metadata.get("seed", -1)) != int(seed)
            or shared_source_metadata.get("branch") != "A"
            or shared_source_metadata.get("candidate_id") != candidate.candidate_id
        ):
            raise ValueError("Nominal A shared-command source identity mismatch")
        if shared_source_metadata.get("project_config_sha256") != sha256_file(config_path):
            raise ValueError("Nominal A shared-command source config hash mismatch")
        if shared_source_metadata.get("project_source_sha256") != project_source_hashes(
            project_root
        ):
            raise ValueError("Nominal A shared-command source source hash mismatch")
        expected_commands_hash = shared_source_metadata.get("file_sha256", {}).get(
            "commands.jsonl"
        )
        if sha256_file(shared_source_commands) != expected_commands_hash:
            raise ValueError("Nominal A shared-command source command hash mismatch")
        shared_source_interval = shared_source_metadata.get(
            "post_tb_shared_grasp_and_lift"
        )
        if not isinstance(shared_source_interval, Mapping):
            raise ValueError("Nominal A source lacks a shared grasp-and-lift interval")
        if shared_source_interval.get("mode") != "planned_nominal_A_source":
            raise ValueError("Nominal A shared-command interval mode is invalid")
        first_step = int(shared_source_interval.get("first_physics_step", -1))
        last_step = int(shared_source_interval.get("last_physics_step", -1))
        command_count = int(shared_source_interval.get("command_count", -1))
        if first_step < 1 or last_step < first_step or command_count != last_step - first_step + 1:
            raise ValueError("Nominal A shared-command interval is invalid")
    approach_probe_metadata = None
    approach_probe_commands = None
    if approach_probe_dir is not None:
        approach_probe_dir = Path(approach_probe_dir).resolve()
        approach_probe_metadata_path = approach_probe_dir / "metadata.json"
        approach_probe_commands = approach_probe_dir / "commands.jsonl"
        if not approach_probe_metadata_path.is_file() or not approach_probe_commands.is_file():
            raise FileNotFoundError("Approach-probe sidecar is incomplete")
        approach_probe_metadata = json.loads(
            approach_probe_metadata_path.read_text(encoding="utf-8")
        )
        if approach_probe_metadata.get("status") != "approach_probe_complete":
            raise ValueError("Approach-probe sidecar is not complete")
        if (
            approach_probe_metadata.get("task") != task_name
            or int(approach_probe_metadata.get("seed", -1)) != int(seed)
        ):
            raise ValueError("Approach-probe task/seed mismatch")
        if approach_probe_metadata.get("project_config_sha256") != sha256_file(config_path):
            raise ValueError("Approach-probe config hash mismatch")
        if approach_probe_metadata.get("project_source_sha256") != project_source_hashes(project_root):
            raise ValueError("Approach-probe source hash mismatch")

    started = time.monotonic()
    task = None
    adapter = None
    result: dict[str, Any] = {
        "task": task_name,
        "seed": int(seed),
        "branch": "approach_probe" if approach_probe_only else (
            "common_prefix" if common_prefix_only else branch
        ),
        "candidate_id": None if candidate is None else candidate.candidate_id,
        "gripper_hold_mode": gripper_hold_mode,
        "active_gripper_preload_offset": active_gripper_preload_offset,
        "active_gripper_preload_feedback_gain": (
            active_gripper_preload_feedback_gain
        ),
    }
    if canonical_metadata is not None:
        result["canonical_common_prefix"] = {
            "source_dir": str(canonical_prefix_dir),
            "commands_sha256": sha256_file(canonical_commands),
            "metadata_sha256": sha256_file(canonical_prefix_dir / "metadata.json"),
            "tb_global": int(canonical_metadata["tb_global"]),
            "gripper_hold_mode": canonical_metadata.get(
                "gripper_hold_mode", "unrecorded_legacy"
            ),
        }
    if shared_source_metadata is not None:
        result["shared_command_source"] = {
            "source_dir": str(shared_command_source_dir),
            "metadata_sha256": sha256_file(shared_command_source_dir / "metadata.json"),
            "commands_sha256": sha256_file(shared_source_commands),
        }
    if approach_probe_metadata is not None:
        result["approach_probe"] = {
            "source_dir": str(approach_probe_dir),
            "commands_sha256": sha256_file(approach_probe_commands),
            "metadata_sha256": sha256_file(approach_probe_dir / "metadata.json"),
        }

    try:
        task, _args = _load_robotwin_task(robotwin_root, task_name, seed, config)
        related_actors = _related_actors(task, task_name)
        robot_bodies = _robot_body_identity(task.robot)
        arm = _arm_tag(task, task_name)
        result["active_arm"] = str(arm)
        provenance = dict(config["provenance"])
        metadata = {
            **result,
            "project_config_sha256": sha256_file(config_path),
            "project_commit": provenance["project_base_commit"],
            "project_branch": provenance["project_branch"],
            "project_source_sha256": project_source_hashes(project_root),
            "provenance": provenance,
            "simulator": config["simulator"],
            "related_actor_scene_names": {
                name: source.get_name() for name, source in related_actors.items()
            },
            "related_actor_ids": {
                name: list(actor_source_ids(source)) for name, source in related_actors.items()
            },
            "robot_gripper_body_names": list(task.robot.gripper_name),
            "robot_body_names": robot_bodies["names"],
            "robot_body_actor_ids": robot_bodies["actor_ids"],
            "intervention": None if candidate is None else {
                "variable": candidate.variable,
                "branch_value": candidate.branch_value(branch) if not common_prefix_only else None,
            },
        }
        adapter = RoboTwinSidecarAdapter(
            task,
            output_dir,
            related_actor_sources=related_actors,
            metadata=metadata,
            physics_hz=int(config["simulator"]["physics_hz"]),
            sample_hz=int(config["simulator"]["sample_hz"]),
            compression_level=int(config["logging"]["hdf5_compression_level"]),
        )
        task.take_dense_action = adapter.take_dense_action
        if approach_probe_only:
            _move_to_precontact(task, task_name, arm)
            result.update(
                status="approach_probe_complete",
                runtime_seconds=time.monotonic() - started,
                final_physics_step=adapter.physics_step,
                final_frame_index=adapter.latest_frame_index,
            )
            adapter.writer.metadata.update(result)
            adapter.finalize(
                status=result["status"],
                reason="precontact_boundary_approach_probe_completed",
            )
            return result
        if canonical_metadata is None:
            if approach_probe_metadata is None or approach_probe_commands is None:
                raise ValueError("Canonical pre-contact prefix requires an approach probe")
            first_contact_step = _first_target_gripper_contact_physics_step(
                approach_probe_dir, approach_probe_metadata, task_name
            )
            guard_steps = int(
                config["precontact_boundary"]["simulator_contact_guard_physics_steps"]
            )
            safe_cutoff_step = first_contact_step - guard_steps
            if safe_cutoff_step < 1:
                raise RuntimeError("approach_probe_contact_occurs_before_frozen_guard")
            approach_replay = adapter.replay_command_log(
                approach_probe_commands,
                maximum_physics_step=safe_cutoff_step,
            )
            result["approach_probe"].update(
                first_contact_physics_step=first_contact_step,
                contact_guard_physics_steps=guard_steps,
                safe_cutoff_physics_step=safe_cutoff_step,
                replay=approach_replay,
            )
            history_start = adapter.clock.next_frame_index
            history_hold = adapter.freeze_low_level_state()
            precontact_drive_targets = {
                "left": history_hold.left_gripper_drive_target,
                "right": history_hold.right_gripper_drive_target,
            }
            result["precontact_tb_gripper_drive_targets"] = precontact_drive_targets
            tb_global = history_start + int(config["timeline"]["history_frames"]) - 1
            adapter.hold_until_frame(
                history_hold, tb_global, gripper_hold_mode=gripper_hold_mode
            )
            result["post_tb_shared_approach_continuation"] = (
                _write_rebased_command_continuation(
                    approach_probe_commands,
                    output_dir / "post_tb_shared_approach_continuation.jsonl",
                    after_source_physics_step=safe_cutoff_step,
                    first_destination_physics_step=adapter.physics_step + 1,
                )
            )
        else:
            replay = adapter.replay_command_log(canonical_commands)
            tb_global = int(canonical_metadata["tb_global"])
            if adapter.latest_frame_index != tb_global:
                raise RuntimeError(
                    "Canonical replay ended at frame "
                    f"{adapter.latest_frame_index}, expected t_b={tb_global}"
                )
            result["canonical_common_prefix"].update(replay)
            precontact_drive_targets = canonical_metadata.get(
                "precontact_tb_gripper_drive_targets"
            )
            if precontact_drive_targets is None:
                raise ValueError(
                    "Canonical common prefix lacks pre-contact t_b gripper drive targets"
                )
            result["precontact_tb_gripper_drive_targets"] = precontact_drive_targets
        held_at_tb = adapter.freeze_low_level_state()
        result["tb_global"] = tb_global
        result["tb_phase"] = "precontact"
        if common_prefix_only:
            result["status"] = "repro_prefix_complete"
            result["runtime_seconds"] = time.monotonic() - started
            adapter.writer.metadata.update(result)
            reason = (
                "frozen_precontact_common_prefix_completed"
                if canonical_metadata is None
                else "frozen_precontact_common_prefix_replay_completed"
            )
            adapter.finalize(status=result["status"], reason=reason)
            return result
        held_for_te = held_at_tb
        if branch == "A0":
            result["preserved_gripper_drive_target_source"] = "precontact_tb"
        else:
            if candidate is None:
                raise ValueError("A and A_prime require a frozen candidate")
            if canonical_continuation_commands is None:
                raise RuntimeError("Frozen post-t_b approach continuation is unavailable")
            continuation_replay = adapter.replay_command_log(
                canonical_continuation_commands
            )
            result["post_tb_shared_approach_continuation"] = {
                **canonical_metadata["post_tb_shared_approach_continuation"],
                "replay": continuation_replay,
            }
            shared_first_step = adapter.physics_step + 1
            if branch == "A_prime":
                source_first_step = int(shared_source_interval["first_physics_step"])
                source_last_step = int(shared_source_interval["last_physics_step"])
                if source_first_step != shared_first_step:
                    raise ValueError(
                        "Nominal A shared-command interval does not start after the "
                        "canonical continuation"
                    )
                shared_replay = adapter.replay_command_log(
                    shared_source_commands,
                    minimum_physics_step=source_first_step,
                    maximum_physics_step=source_last_step,
                )
                result["post_tb_shared_grasp_and_lift"] = {
                    **shared_source_interval,
                    "mode": "replayed_nominal_A_commands",
                    "replay": shared_replay,
                }
            else:
                _shared_grasp_and_lift_from_precontact(
                    task,
                    task_name,
                    arm,
                    float(config["tasks"][task_name]["shared_initial_lift_m"]),
                    float(
                        config["tasks"][task_name].get(
                            "shared_initial_retreat_y_m", 0.0
                        )
                    ),
                )
                shared_last_step = adapter.physics_step
                result["post_tb_shared_grasp_and_lift"] = {
                    "mode": "planned_nominal_A_source",
                    "first_physics_step": shared_first_step,
                    "last_physics_step": shared_last_step,
                    "command_count": shared_last_step - shared_first_step + 1,
                }
            _execute_intervention(task, task_name, arm, candidate, branch)
            held_for_te = adapter.freeze_low_level_state()
            result["preserved_gripper_drive_target_source"] = "post_intervention"
        te_global = tb_global + int(config["timeline"]["future_frames_after_tb"])
        if adapter.latest_frame_index > te_global:
            raise RuntimeError(
                "frozen_horizon_too_short: "
                f"latest_frame={adapter.latest_frame_index}, t_e={te_global}"
            )
        if adapter.latest_frame_index < te_global:
            adapter.hold_until_frame(
                held_for_te,
                te_global,
                gripper_hold_mode=gripper_hold_mode,
            )
        result.update(
            status="reference_complete",
            te_global=te_global,
            runtime_seconds=time.monotonic() - started,
            active_arm=str(arm),
        )
        adapter.writer.metadata.update(result)
        adapter.finalize(status=result["status"], reason="simulator_run_completed_pending_acceptance")
        return result
    except BaseException as error:
        result.update(
            status="rejected_exception",
            rejection_reason=f"{type(error).__name__}:{error}",
            runtime_seconds=time.monotonic() - started,
        )
        if adapter is not None:
            adapter.writer.metadata.update(result)
            try:
                adapter.finalize(status=result["status"], reason=result["rejection_reason"])
            except BaseException as finalize_error:
                result["finalize_error"] = f"{type(finalize_error).__name__}:{finalize_error}"
        else:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "failure.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        raise
    finally:
        if task is not None:
            try:
                task.close_env()
            except BaseException:
                pass
