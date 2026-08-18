import json

import h5py
import numpy as np
import pytest

from bwm_smoke.robotwin_sidecar_adapter import (
    RoboTwinSidecarAdapter,
    actual_normalized_gripper_state,
    build_actor_id_map,
    commanded_normalized_gripper_drive_target,
    feedback_preload_drive_target,
)
from bwm_smoke.simulator_sidecar import validate_sidecar


class FakePose:
    def __init__(self, p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)):
        self.p = np.asarray(p, dtype=float)
        self.q = np.asarray(q, dtype=float)


class FakeEntity:
    def __init__(self, name, actor_id, pose=None):
        self.name = name
        self.per_scene_id = actor_id
        self._pose = pose or FakePose()

    def get_pose(self):
        return self._pose


class FakeJoint:
    def __init__(self, drive_target=0.0):
        self.drive_target = float(drive_target)

    def get_drive_target(self):
        return np.asarray([self.drive_target])

    def set_drive_target(self, value):
        self.drive_target = float(value)


class FakeArticulation:
    def __init__(self, joints, qpos):
        self._joints = list(joints)
        self._qpos = np.asarray(qpos, dtype=float)

    def get_active_joints(self):
        return self._joints

    def get_qpos(self):
        return self._qpos


class FakeRobot:
    def __init__(self):
        self.left_arm_joints = [FakeJoint(), FakeJoint()]
        self.right_arm_joints = [FakeJoint(), FakeJoint()]
        self.left_gripper_joint = FakeJoint(0.0)
        self.right_gripper_joint = FakeJoint(0.04)
        self.left_entity = FakeArticulation(
            self.left_arm_joints + [self.left_gripper_joint], [0.2, -0.3, 0.01]
        )
        self.right_entity = FakeArticulation(
            self.right_arm_joints + [self.right_gripper_joint], [-0.4, 0.5, 0.03]
        )
        self.left_gripper = [(self.left_gripper_joint, 1.0, 0.0)]
        self.right_gripper = [(self.right_gripper_joint, 1.0, 0.0)]
        self.left_gripper_scale = [0.0, 0.04]
        self.right_gripper_scale = [0.0, 0.04]
        self.left_gripper_val = 0.99
        self.right_gripper_val = 0.01

    def get_left_ee_pose(self):
        return [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]

    def get_right_ee_pose(self):
        return [-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]

    def set_arm_joints(self, position, _velocity, arm):
        entity = getattr(self, f"{arm}_entity")
        entity._qpos[:2] = np.asarray(position)

    def set_gripper(self, normalized, arm, step_limit):
        entity = getattr(self, f"{arm}_entity")
        scale = getattr(self, f"{arm}_gripper_scale")
        target = scale[0] + normalized * (scale[1] - scale[0])
        getattr(self, f"{arm}_gripper_joint").set_drive_target(target)
        if step_limit != 0.0:
            entity._qpos[2] = target


class FakePoint:
    position = np.array([0.1, 0.2, 0.3])
    normal = np.array([0.0, 0.0, 1.0])
    impulse = np.array([0.0, 0.0, 0.2])
    separation = -0.0001


class FakeBody:
    def __init__(self, entity):
        self.entity = entity


class FakeContact:
    def __init__(self, first, second):
        self.bodies = [FakeBody(first), FakeBody(second)]
        self.points = [FakePoint()]


class FakeScene:
    def __init__(self, entities):
        self.entities = entities
        self.steps = 0

    def get_all_actors(self):
        return self.entities

    def get_all_articulations(self):
        return []

    def step(self):
        self.steps += 1

    def get_contacts(self):
        return [FakeContact(self.entities[0], self.entities[1])] if self.steps >= 1 else []


class FakeCamera:
    height = 2
    width = 3

    def take_picture(self):
        pass

    def get_picture(self, name):
        if name == "Color":
            return np.full((2, 3, 4), [0.5, 0.25, 0.0, 1.0], dtype=np.float32)
        segmentation = np.zeros((2, 3, 4), dtype=np.uint32)
        segmentation[..., 1] = 300
        return segmentation

    def get_intrinsic_matrix(self):
        return np.eye(3)

    def get_extrinsic_matrix(self):
        return np.eye(4)[:3]

    def get_model_matrix(self):
        return np.eye(4)


class FakeCameras:
    static_camera_name = ["head_camera"]
    static_camera_list = [FakeCamera()]


class FakeTask:
    def __init__(self):
        target = FakeEntity("target", 300, FakePose([0.1, 0.0, 0.8]))
        finger = FakeEntity("finger", 9)
        self.scene = FakeScene([target, finger])
        self.target = target
        self.robot = FakeRobot()
        self.cameras = FakeCameras()

    def _update_render(self):
        pass


def test_actual_gripper_reads_physical_qpos_not_cached_command():
    robot = FakeRobot()
    assert robot.left_gripper_val == 0.99
    assert actual_normalized_gripper_state(robot, "left") == 0.25
    assert actual_normalized_gripper_state(robot, "right") == 0.75


def test_commanded_gripper_reads_drive_target_not_physical_qpos():
    robot = FakeRobot()
    assert commanded_normalized_gripper_drive_target(robot, "left") == 0.0
    assert commanded_normalized_gripper_drive_target(robot, "right") == 1.0


def test_actor_map_preserves_raw_ids_above_palette_range():
    scene = FakeScene([FakeEntity("box", 300), FakeEntity("box", 301)])
    result = build_actor_id_map(scene)
    assert result["name_to_ids"]["box"] == [300, 301]
    assert result["id_to_name"] == {"300": "box", "301": "box"}


def test_actor_map_unwraps_articulation_link_component_entity():
    class FakeLinkComponent:
        def __init__(self, entity):
            self.entity = entity

        def get_name(self):
            return self.entity.name

    class FakeLinkArticulation:
        def __init__(self, links):
            self.links = links

        def get_links(self):
            return self.links

    class FakeLinkScene:
        def __init__(self, links):
            self.articulations = [FakeLinkArticulation(links)]

        def get_all_actors(self):
            return []

        def get_all_articulations(self):
            return self.articulations

    footprint = FakeEntity("footprint", 7)
    result = build_actor_id_map(FakeLinkScene([FakeLinkComponent(footprint)]))
    assert result["name_to_ids"]["footprint"] == [7]
    assert result["id_to_name"] == {"7": "footprint"}


def _empty_control():
    return {
        "left_arm": None,
        "left_gripper": None,
        "right_arm": None,
        "right_gripper": None,
    }


def test_adapter_synchronizes_raw_mask_commands_contacts_and_frames(tmp_path):
    task = FakeTask()
    adapter = RoboTwinSidecarAdapter(
        task,
        tmp_path / "run",
        related_actor_sources={"target": task.target},
        metadata={"task": "adjust_bottle", "seed": 0},
    )
    control = _empty_control()
    control["left_arm"] = {
        "position": np.tile([0.4, -0.2], (8, 1)),
        "velocity": np.zeros((8, 2)),
    }
    adapter.take_dense_action(control)
    adapter.finalize(status="rejected", reason="unit_test")

    validation = validate_sidecar(tmp_path / "run")
    assert validation.passed, validation.errors
    with h5py.File(tmp_path / "run" / "sidecar.hdf5", "r") as sidecar:
        assert sidecar["frames/frame_index"][:].tolist() == [0, 1]
        assert sidecar["frames/physics_step"][:].tolist() == [0, 8]
        mask = sidecar["frames/actor_id_mask/head_camera"][:]
        assert mask.dtype == np.uint32
        assert np.all(mask == 300)
        assert sidecar["frames/eef/left_gripper"][0] == 0.25
    commands = [
        json.loads(line)
        for line in (tmp_path / "run" / "commands.jsonl").read_text().splitlines()
    ]
    assert [record["physics_step"] for record in commands] == list(range(1, 9))
    assert commands[-1]["left_arm_position"] == [0.4, -0.2]
    contact = json.loads((tmp_path / "run" / "contacts.jsonl").read_text().splitlines()[0])
    assert contact["body0_actor_id"] == 300
    assert contact["body1_actor_id"] == 9
    assert contact["point"] == [0.1, 0.2, 0.3]


def test_a0_hold_records_nonzero_both_arm_and_gripper_state(tmp_path):
    task = FakeTask()
    adapter = RoboTwinSidecarAdapter(
        task,
        tmp_path / "a0",
        related_actor_sources={"target": task.target},
        metadata={"branch": "A0"},
    )
    held = adapter.freeze_low_level_state()
    adapter.hold_until_frame(held, 1)
    adapter.finalize(status="reference", reason="a0_hold")
    first = json.loads((tmp_path / "a0" / "commands.jsonl").read_text().splitlines()[0])
    assert first["mode"] == "hold_realised_eef_with_preserved_gripper_drive_target"
    assert first["left_arm_position"] == [0.2, -0.3]
    assert first["right_arm_position"] == [-0.4, 0.5]
    assert first["left_gripper_normalized"] == 0.0
    assert first["right_gripper_normalized"] == 1.0
    assert first["left_gripper_realised_anchor"] == 0.25
    assert first["right_gripper_realised_anchor"] == 0.75


def test_closed_loop_preload_reduces_force_as_realised_gripper_closes(tmp_path):
    task = FakeTask()
    adapter = RoboTwinSidecarAdapter(
        task,
        tmp_path / "feedback",
        related_actor_sources={"target": task.target},
        metadata={"branch": "A0", "diagnostic": "closed_loop_preload"},
    )
    held = adapter.freeze_low_level_state()
    adapter.hold_until_frame(
        held,
        1,
        active_gripper_preload_feedback={
            "active_arm": "left",
            "offset": 0.02,
            "gain": 2.0,
        },
    )
    adapter.finalize(status="diagnostic", reason="feedback_preload")
    first = json.loads(
        (tmp_path / "feedback" / "commands.jsonl").read_text().splitlines()[0]
    )
    assert first["mode"] == "hold_realised_eef_with_closed_loop_gripper_preload"
    assert first["left_gripper_normalized"] == pytest.approx(0.23)
    assert first["feedback_preload_anchor"] == 0.25
    assert first["feedback_preload_realised_before_command"] == 0.25
    assert first["feedback_preload_offset"] == 0.02
    assert first["feedback_preload_gain"] == 2.0
    assert feedback_preload_drive_target(
        anchor=0.25, realised=0.24, offset=0.02, gain=2.0
    ) == pytest.approx(0.25)


def test_legacy_diagnostic_mode_matches_realised_gripper_state(tmp_path):
    task = FakeTask()
    adapter = RoboTwinSidecarAdapter(
        task,
        tmp_path / "legacy",
        related_actor_sources={"target": task.target},
        metadata={"branch": "A0", "diagnostic": "legacy"},
    )
    held = adapter.freeze_low_level_state()
    adapter.hold_until_frame(held, 1, gripper_hold_mode="match_realised_state")
    adapter.finalize(status="diagnostic", reason="legacy_comparator")
    first = json.loads((tmp_path / "legacy" / "commands.jsonl").read_text().splitlines()[0])
    assert first["mode"] == "hold_realised_low_level_state"
    assert first["left_gripper_normalized"] == 0.25
    assert first["right_gripper_normalized"] == 0.75

    with pytest.raises(ValueError, match="Unknown gripper hold mode"):
        adapter.hold_one_physics_step(held, gripper_hold_mode="invalid")

def test_canonical_command_log_replays_verbatim_in_fresh_scene(tmp_path):
    source_task = FakeTask()
    source = RoboTwinSidecarAdapter(
        source_task,
        tmp_path / "source",
        related_actor_sources={"target": source_task.target},
        metadata={"kind": "canonical"},
    )
    control = _empty_control()
    control["left_arm"] = {
        "position": np.asarray([[0.1 + index * 0.01, -0.2] for index in range(8)]),
        "velocity": np.zeros((8, 2)),
    }
    control["left_gripper"] = {
        "result": np.linspace(0.2, 0.6, 8),
        "per_step": 0.05,
        "num_step": 8,
    }
    source.take_dense_action(control)
    source.finalize(status="repro_prefix_complete", reason="canonical")

    replay_task = FakeTask()
    replay = RoboTwinSidecarAdapter(
        replay_task,
        tmp_path / "replay",
        related_actor_sources={"target": replay_task.target},
        metadata={"kind": "replay"},
    )
    result = replay.replay_command_log(tmp_path / "source" / "commands.jsonl")
    replay.finalize(status="repro_prefix_complete", reason="replay")

    assert result == {
        "command_count": 8,
        "final_physics_step": 8,
        "final_frame_index": 1,
    }
    assert (tmp_path / "replay" / "commands.jsonl").read_bytes() == (
        tmp_path / "source" / "commands.jsonl"
    ).read_bytes()
    assert np.allclose(replay_task.robot.left_entity.get_qpos(), [0.17, -0.2, 0.024])


def test_canonical_command_log_replay_honours_inclusive_physics_cutoff(tmp_path):
    source_task = FakeTask()
    source = RoboTwinSidecarAdapter(
        source_task,
        tmp_path / "source_cutoff",
        related_actor_sources={"target": source_task.target},
        metadata={"kind": "probe"},
    )
    control = _empty_control()
    control["left_arm"] = {
        "position": np.asarray([[0.1 + index * 0.01, -0.2] for index in range(8)]),
        "velocity": np.zeros((8, 2)),
    }
    source.take_dense_action(control)
    source.finalize(status="approach_probe_complete", reason="probe")

    replay_task = FakeTask()
    replay = RoboTwinSidecarAdapter(
        replay_task,
        tmp_path / "replay_cutoff",
        related_actor_sources={"target": replay_task.target},
        metadata={"kind": "canonical"},
    )
    result = replay.replay_command_log(
        tmp_path / "source_cutoff" / "commands.jsonl",
        maximum_physics_step=4,
    )
    replay.finalize(status="repro_prefix_complete", reason="cutoff")

    assert result == {
        "command_count": 4,
        "final_physics_step": 4,
        "final_frame_index": 0,
        "maximum_physics_step": 4,
    }


def test_command_log_replay_honours_inclusive_physics_interval(tmp_path):
    source_task = FakeTask()
    source = RoboTwinSidecarAdapter(
        source_task,
        tmp_path / "source_interval",
        related_actor_sources={"target": source_task.target},
        metadata={"kind": "nominal_A"},
    )
    control = _empty_control()
    control["left_arm"] = {
        "position": np.asarray(
            [[0.1 + index * 0.01, -0.2] for index in range(8)]
        ),
        "velocity": np.zeros((8, 2)),
    }
    source.take_dense_action(control)
    source.finalize(status="reference_complete", reason="nominal_A")

    replay_task = FakeTask()
    replay = RoboTwinSidecarAdapter(
        replay_task,
        tmp_path / "replay_interval",
        related_actor_sources={"target": replay_task.target},
        metadata={"kind": "A_prime"},
    )
    replay.replay_command_log(
        tmp_path / "source_interval" / "commands.jsonl",
        maximum_physics_step=3,
    )
    result = replay.replay_command_log(
        tmp_path / "source_interval" / "commands.jsonl",
        minimum_physics_step=4,
        maximum_physics_step=6,
    )
    replay.finalize(status="reference_complete", reason="A_prime")

    assert result == {
        "command_count": 3,
        "final_physics_step": 6,
        "final_frame_index": 0,
        "minimum_physics_step": 4,
        "maximum_physics_step": 6,
    }
    records = [
        json.loads(line)
        for line in (tmp_path / "replay_interval" / "commands.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["physics_step"] for record in records] == [1, 2, 3, 4, 5, 6]
