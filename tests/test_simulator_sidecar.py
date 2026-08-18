import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from bwm_smoke.simulator_sidecar import (
    PhysicsSampleClock,
    SimulatorSnapshot,
    Stage3SidecarWriter,
    compare_snapshots,
    quaternion_geodesic_rad,
    validate_sidecar,
)


def test_stage3_protocol_is_precontact_a0_and_simulator_only():
    config_path = Path(__file__).parents[1] / "configs" / "stage3_simulator.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["status"] == "frozen_simulator_protocol_precontact_a0"
    revision = config["protocol_revision"]
    assert revision["revision_id"] == (
        "precontact_tb_held_pose_a0_v8_shared_command_replay"
    )
    shared_correction = revision["shared_command_replay_correction"]
    assert shared_correction["old_policy"] == (
        "independently_replan_shared_grasp_and_lift_in_A_and_A_prime"
    )
    assert shared_correction["new_policy"] == (
        "plan_once_in_nominal_A_then_replay_verbatim_in_A_prime"
    )
    assert shared_correction["shared_segment_semantics_changed"] is False
    assert shared_correction["intervention_ranges_changed"] is False
    assert shared_correction["numeric_tolerances_changed"] is False
    assert shared_correction["accepted_state_selection_rule_changed"] is False
    assert shared_correction["prior_v7_failure_artifacts_preserved"] is True
    move_correction = revision["move_can_pot_measurement_correction"]
    assert move_correction["old_origin"] == "t_b"
    assert move_correction["new_origin"] == "shared_grasp_terminal_global"
    assert move_correction["final_action_effect_metric_origin_unchanged"] == "t_b"
    assert move_correction["intervention_ranges_changed"] is False
    assert move_correction["numeric_tolerances_changed"] is False
    assert move_correction["prior_v6_failure_artifacts_preserved"] is True
    assert "initial_support_contact" in revision["contact_policy_correction"]
    assert revision["physical_contact_definition"] == (
        "any_matching_contact_point_with_nonzero_solver_impulse"
    )
    assert revision["raw_contact_manifolds_preserved"] is True
    assert revision["failed_diagnostic_artifacts_preserved"] is True
    assert config["control"]["gripper_hold_mode"] == "preserve_drive_target"
    assert config["control"]["a0_policy"] == (
        "hold_precontact_tb_eef_pose_and_gripper_drive_target"
    )
    assert config["control"]["shared_active_branch_policy"] == (
        "plan_once_in_nominal_A_then_replay_verbatim_in_A_prime"
    )
    assert config["scope"]["simulator_only"] is True
    assert config["scope"]["custom_bwm_inference_allowed"] is False
    assert config["scope"]["wan22_allowed"] is False
    assert config["scope"]["accepted_states"] == 3
    assert config["scope"]["branches"] == ["A", "A_prime", "A0"]
    assert config["reproducibility_gate"]["independent_repeats"] == 5
    assert config["timeline"]["history_frames"] == 9
    assert config["timeline"]["tb_window_index"] == 8
    assert config["timeline"]["te_window_index"] == 140
    assert config["timeline"]["effective_frames"] % 4 == 1
    assert config["timeline"]["require_tb_strictly_before_tc"] is True
    assert config["timeline"]["shared_grasp_and_initial_lift_occur_after_tb"] is True
    assert "background_texture.zip" in config["provenance"]["deliberately_omitted_assets"]
    assert set(config["tasks"]) == {
        "adjust_bottle",
        "stack_blocks_two",
        "move_can_pot",
    }
    assert config["tasks"]["adjust_bottle"]["preferred_variable"] == "post_grasp_lift_height_m"


def test_physics_sample_clock_uses_frozen_250_to_30_schedule():
    clock = PhysicsSampleClock(physics_hz=250, sample_hz=30)
    assert [clock.physics_step_for_frame(index) for index in range(10)] == [
        0,
        8,
        17,
        25,
        33,
        42,
        50,
        58,
        67,
        75,
    ]
    assert clock.physics_step_for_frame(140) == 1167
    due = []
    for physics_step in range(1168):
        frame = clock.pop_due_frame(physics_step)
        if frame is not None:
            due.append((frame, physics_step))
    assert len(due) == 141
    assert due[0] == (0, 0)
    assert due[-1] == (140, 1167)


def test_clock_rejects_missed_sample():
    clock = PhysicsSampleClock()
    with pytest.raises(RuntimeError, match="Missed sample"):
        clock.pop_due_frame(1)


def _snapshot(*, actor_x=0.0, left_q=None, rgb_value=0):
    if left_q is None:
        left_q = [1.0, 0.0, 0.0, 0.0]
    return SimulatorSnapshot(
        actor_pose_wxyz={"target": np.array([actor_x, 0, 0, 1, 0, 0, 0], dtype=float)},
        left_eef_pose_wxyz=np.array([0, 0, 0, *left_q], dtype=float),
        right_eef_pose_wxyz=np.array([0, 0, 0, 1, 0, 0, 0], dtype=float),
        left_gripper=0.2,
        right_gripper=0.8,
        camera_intrinsic_cv=np.eye(3),
        camera_extrinsic_cv=np.eye(4)[:3],
        camera_cam2world_gl=np.eye(4),
        rgb=np.full((2, 3, 3), rgb_value, dtype=np.uint8),
    )


def _thresholds():
    return {
        "actor_translation_m_max": 0.001,
        "actor_rotation_rad_max": 0.001,
        "eef_translation_m_max": 0.001,
        "eef_rotation_rad_max": 0.001,
        "gripper_abs_max": 0.001,
        "camera_matrix_abs_max": 1e-9,
        "rgb_mae_max": 0.25,
        "rgb_p99_abs_max": 1.0,
        "rgb_changed_fraction_max": 0.01,
        "rgb_changed_threshold_uint8": 2,
    }


def test_snapshot_comparison_is_quaternion_sign_invariant():
    reference = _snapshot(left_q=[1, 0, 0, 0])
    candidate = _snapshot(left_q=[-1, 0, 0, 0])
    comparison = compare_snapshots(reference, candidate, _thresholds())
    assert comparison.passed
    assert comparison.metrics["eef_rotation_rad_max"] == pytest.approx(0.0)
    assert quaternion_geodesic_rad(np.array([1, 0, 0, 0]), np.array([-1, 0, 0, 0])) == pytest.approx(0.0)


def test_snapshot_comparison_reports_physical_and_rgb_failures():
    comparison = compare_snapshots(
        _snapshot(),
        _snapshot(actor_x=0.01, rgb_value=10),
        _thresholds(),
    )
    assert not comparison.passed
    assert "actor_translation_m_max" in comparison.failed_metrics
    assert "rgb_mae_max" in comparison.failed_metrics
    assert "rgb_changed_fraction_max" in comparison.failed_metrics


def _append_frame(writer, frame_index, physics_step):
    writer.append_frame(
        frame_index=frame_index,
        physics_step=physics_step,
        simulator_time_seconds=physics_step / 250.0,
        rgb=np.full((2, 3, 3), frame_index, dtype=np.uint8),
        actor_id_mask=np.full((2, 3), 17, dtype=np.uint32),
        actor_pose_wxyz={
            "target": np.array([0, 0, frame_index / 1000, 1, 0, 0, 0], dtype=float)
        },
        left_eef_pose_wxyz=np.array([0, 0, 0, 1, 0, 0, 0], dtype=float),
        right_eef_pose_wxyz=np.array([0, 0, 0, 1, 0, 0, 0], dtype=float),
        left_gripper=0.0,
        right_gripper=1.0,
        camera_intrinsic_cv=np.eye(3),
        camera_extrinsic_cv=np.eye(4)[:3],
        camera_cam2world_gl=np.eye(4),
    )


def test_sidecar_roundtrip_preserves_raw_mask_and_synchronisation(tmp_path):
    output = tmp_path / "reference"
    writer = Stage3SidecarWriter(
        output,
        actor_names=["target"],
        actor_id_map={"name_to_ids": {"target": [17]}, "id_to_name": {"17": "target"}},
        frame_shape=(2, 3),
        metadata={"task": "adjust_bottle", "seed": 3, "branch": "A"},
    )
    writer.append_command({"physics_step": 0, "left_arm_position": [0] * 6})
    _append_frame(writer, 0, 0)
    writer.append_contacts(
        [
            {
                "physics_step": 1,
                "frame_index": 0,
                "body0": "left_gripper",
                "body1": "target",
                "point": [0.0, 0.0, 0.0],
            }
        ]
    )
    writer.append_command({"physics_step": 1, "left_arm_position": [0.1] * 6})
    _append_frame(writer, 1, 8)
    hashes = writer.finalize(status="accepted", reason="all_frozen_gates_passed")
    assert set(hashes) == {
        "actor_id_map.json",
        "commands.jsonl",
        "contacts.jsonl",
        "sidecar.hdf5",
    }
    validation = validate_sidecar(output)
    assert validation.passed, validation.errors
    assert validation.frame_count == 2
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["acceptance_or_rejection_reason"] == "all_frozen_gates_passed"


def test_sidecar_rejects_coloured_uint8_mask(tmp_path):
    writer = Stage3SidecarWriter(
        tmp_path / "bad",
        actor_names=["target"],
        actor_id_map={},
        frame_shape=(2, 3),
        metadata={},
    )
    kwargs = dict(
        frame_index=0,
        physics_step=0,
        simulator_time_seconds=0.0,
        rgb=np.zeros((2, 3, 3), dtype=np.uint8),
        actor_id_mask=np.zeros((2, 3, 3), dtype=np.uint8),
        actor_pose_wxyz={"target": np.array([0, 0, 0, 1, 0, 0, 0])},
        left_eef_pose_wxyz=np.array([0, 0, 0, 1, 0, 0, 0]),
        right_eef_pose_wxyz=np.array([0, 0, 0, 1, 0, 0, 0]),
        left_gripper=0.0,
        right_gripper=0.0,
        camera_intrinsic_cv=np.eye(3),
        camera_extrinsic_cv=np.eye(4)[:3],
        camera_cam2world_gl=np.eye(4),
    )
    with pytest.raises(ValueError, match="raw actor-ID mask"):
        writer.append_frame(**kwargs)
