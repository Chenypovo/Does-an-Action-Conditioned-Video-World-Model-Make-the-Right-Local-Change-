from pathlib import Path

import json
import numpy as np
import pytest
import yaml

from bwm_smoke.robotwin_sidecar_adapter import HeldLowLevelState
from bwm_smoke.stage3_execution import (
    _move_to_precontact,
    _write_rebased_command_continuation,
    _robot_body_identity,
    _shared_grasp_and_lift_from_precontact,
    _with_active_gripper_preload,
    _with_gripper_drive_targets,
    frozen_candidate_specs,
    project_source_hashes,
)


def _config():
    path = Path(__file__).parents[1] / "configs" / "stage3_simulator.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_adjust_candidates_keep_lift_priority_then_frozen_fallback():
    specs = frozen_candidate_specs(_config(), "adjust_bottle")
    assert [spec.candidate_id for spec in specs] == [
        "lift_00", "lift_01", "lift_02", "placement_00", "placement_01"
    ]
    assert [(spec.a_value, spec.a_prime_value) for spec in specs[:3]] == [
        (0.10, 0.04), (0.08, 0.03), (0.06, 0.02)
    ]


def test_stack_candidates_are_frozen_contact_near_miss_pairs():
    specs = frozen_candidate_specs(_config(), "stack_blocks_two")
    assert [(spec.a_value, spec.a_prime_value) for spec in specs] == [
        (0.0, 0.06), (0.01, 0.07)
    ]


def test_move_candidates_share_distance_and_change_only_direction():
    specs = frozen_candidate_specs(_config(), "move_can_pot")
    assert len(specs) == 6
    for spec in specs:
        assert spec.a_value["distance_m"] == spec.a_prime_value["distance_m"]
        assert spec.a_value["angle_degrees"] == 0
        assert abs(spec.a_prime_value["angle_degrees"]) == 90


def test_candidate_generation_rejects_scope_expansion():
    with pytest.raises(ValueError, match="outside frozen scope"):
        frozen_candidate_specs(_config(), "extra_task")


@pytest.mark.parametrize(
    ("task_name", "actor_attribute", "retreat_y_m"),
    [
        ("adjust_bottle", "bottle", 0.0),
        ("stack_blocks_two", "block1", 0.0),
        ("move_can_pot", "can", -0.10),
    ],
)
def test_grasp_is_split_at_precontact_tb(task_name, actor_attribute, retreat_y_m):
    class MinimalTask:
        plan_success = True

        def __init__(self):
            self.actor = object()
            setattr(self, actor_attribute, self.actor)
            self.grasped = None
            self.pre_grasp_dis = None
            self.displacement = None
            self.moves = []

        def grasp_actor(self, actor, **kwargs):
            self.grasped = actor
            self.pre_grasp_dis = kwargs["pre_grasp_dis"]
            return "left", ["precontact", "approach", "close"]

        def move_by_displacement(self, **kwargs):
            self.displacement = kwargs
            return "lift"

        def move(self, action):
            self.moves.append(action)
            return True

    task = MinimalTask()
    _move_to_precontact(task, task_name, "left")
    _shared_grasp_and_lift_from_precontact(
        task, task_name, "left", 0.04, retreat_y_m
    )
    assert task.grasped is task.actor
    assert task.pre_grasp_dis == 0.05
    assert task.moves == [
        ("left", ["precontact"]),
        ("left", ["approach", "close"]),
        "lift",
    ]
    assert task.displacement == {
        "arm_tag": "left",
        "y": retreat_y_m,
        "z": 0.04,
        "move_axis": "world",
    }


def test_robot_body_identity_includes_both_articulation_link_ids():
    class Link:
        def __init__(self, name, actor_id):
            self.name = name
            self.id = actor_id

    class Articulation:
        def __init__(self, links):
            self.links = links



        def get_links(self):
            return self.links

    robot = type(
        "Robot",
        (),
        {
            "left_entity": Articulation([Link("left_base", 1), Link("left_camera", 2)]),
            "right_entity": Articulation([Link("right_base", 3), Link("right_gripper", 4)]),
        },
    )()
    identity = _robot_body_identity(robot)
    assert identity == {
        "names": ["left_base", "left_camera", "right_base", "right_gripper"],
        "actor_ids": [1, 2, 3, 4],
    }


def test_runtime_source_manifest_hashes_stage3_code():
    project_root = Path(__file__).parents[1]
    hashes = project_source_hashes(project_root)
    assert "configs/stage3_simulator.yaml" in hashes
    assert "scripts/run_stage3_workflow.py" in hashes
    assert "src/bwm_smoke/stage3_execution.py" in hashes
    assert "environment/robotwin_runtime.patch" in hashes
    assert "environment/stage3_requirements.txt" in hashes


def test_preserved_gripper_drive_targets_restore_shared_grasp_command():
    held = HeldLowLevelState(
        left_arm_position=np.asarray([0.1, 0.2]),
        right_arm_position=np.asarray([-0.1, -0.2]),
        left_gripper=0.79,
        right_gripper=1.0,
        left_gripper_drive_target=0.78,
        right_gripper_drive_target=1.0,
    )
    restored = _with_gripper_drive_targets(held, {"left": 0.0, "right": 1.0})
    assert restored.left_gripper == 0.79
    assert restored.left_gripper_drive_target == 0.0
    assert restored.right_gripper_drive_target == 1.0

    with pytest.raises(ValueError, match="left and right"):
        _with_gripper_drive_targets(held, {"left": 0.0})
    with pytest.raises(ValueError, match="finite values"):
        _with_gripper_drive_targets(held, {"left": float("nan"), "right": 1.0})


def test_active_gripper_preload_anchors_realised_state_with_frozen_offset():
    held = HeldLowLevelState(
        left_arm_position=np.asarray([0.1, 0.2]),
        right_arm_position=np.asarray([-0.1, -0.2]),
        left_gripper=0.79,
        right_gripper=1.0,
        left_gripper_drive_target=0.0,
        right_gripper_drive_target=1.0,
    )
    preloaded = _with_active_gripper_preload(held, "left", 0.05)
    assert preloaded.left_gripper == 0.79
    assert preloaded.left_gripper_drive_target == pytest.approx(0.74)
    assert preloaded.right_gripper_drive_target == 1.0

    with pytest.raises(ValueError, match="Unknown active arm"):
        _with_active_gripper_preload(held, "middle", 0.05)
    with pytest.raises(ValueError, match="finite and in"):
        _with_active_gripper_preload(held, "left", 0.0)


def test_post_tb_probe_continuation_is_filtered_rebased_and_hashed(tmp_path):
    source = tmp_path / "probe_commands.jsonl"
    source.write_text(
        "".join(
            json.dumps({"physics_step": step, "value": step}) + "\n"
            for step in range(1, 5)
        ),
        encoding="utf-8",
    )
    destination = tmp_path / "post_tb_shared_approach_continuation.jsonl"
    result = _write_rebased_command_continuation(
        source,
        destination,
        after_source_physics_step=2,
        first_destination_physics_step=100,
    )
    records = [
        json.loads(line)
        for line in destination.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["physics_step"] for record in records] == [100, 101]
    assert [record["value"] for record in records] == [3, 4]
    assert result["command_count"] == 2
    assert result["source_first_physics_step"] == 3
    assert result["destination_last_physics_step"] == 101
    assert len(result["sha256"]) == 64
