from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from bwm_smoke.simulator_sidecar import PhysicsSampleClock, Stage3SidecarWriter
from bwm_smoke.stage3_screening import (
    _has_physical_contact_between,
    _maximum_solver_impulse_between,
    _task_checks,
    evaluate_candidate_triplet,
    evaluate_common_prefix_state,
)


def test_proximity_only_sapien_contact_manifold_is_not_physical_contact():
    records = ({
        "frame_index": 12,
        "body0_actor_id": 1,
        "body1_actor_id": 2,
        "separation_m": 0.008,
        "impulse": [0.0, 0.0, 0.0],
    },)
    assert _maximum_solver_impulse_between(records, {1}, {2}, 10) == 0.0
    assert not _has_physical_contact_between(records, {1}, {2}, 10)


def test_nonzero_sapien_solver_impulse_is_physical_contact():
    records = ({
        "frame_index": 12,
        "body0_actor_id": 1,
        "body1_actor_id": 2,
        "separation_m": -0.0001,
        "impulse": [0.0, 0.0, 0.02],
    },)
    assert _maximum_solver_impulse_between(records, {1}, {2}, 10) == 0.02
    assert _has_physical_contact_between(records, {1}, {2}, 10)


def test_physical_contact_respects_start_frame():
    records = ({
        "frame_index": 9,
        "body0_actor_id": 1,
        "body1_actor_id": 2,
        "separation_m": -0.0001,
        "impulse": [0.0, 0.0, 0.02],
    },)
    assert not _has_physical_contact_between(records, {1}, {2}, 10)


def _config():
    path = Path(__file__).parents[1] / "configs" / "stage3_simulator.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write_adjust(
    root,
    branch,
    *,
    include_grasp_contact=True,
    realised_gripper=None,
    support_contact_frames=(),
    status="reference_complete",
):
    metadata = {
        "task": "adjust_bottle",
        "seed": 0,
        "branch": branch,
        "candidate_id": "lift_00",
        "tb_global": 8,
        "te_global": 140,
        "tb_phase": "precontact",
        "active_arm": "left",
        "related_actor_ids": {"bottle": [300]},
        "related_actor_scene_names": {"bottle": "bottle"},
        "robot_gripper_body_names": ["left_gripper"],
        "robot_body_names": ["left_gripper"],
        "robot_body_actor_ids": [9],
        "intervention": {
            "variable": "post_grasp_lift_height_m",
            "branch_value": None if branch in {"A0", "common_prefix"} else (
                0.10 if branch == "A" else 0.04
            ),
        },
    }
    writer = Stage3SidecarWriter(
        root,
        actor_names=["bottle"],
        actor_id_map={
            "name_to_ids": {"bottle": [300], "left_gripper": [9]},
            "id_to_name": {"300": "bottle", "9": "left_gripper"},
        },
        frame_shape=(2, 3),
        metadata=metadata,
    )
    writer.append_command({
        "physics_step": 0,
        "left_gripper_normalized": 1.0,
    })
    clock = PhysicsSampleClock()
    if branch in {"A", "A_prime"}:
        writer.append_command({
            "physics_step": clock.physics_step_for_frame(10),
            "left_gripper_normalized": 0.0,
        })
    held_branch = branch in {"A0", "common_prefix"}
    for frame in range(141):
        if frame <= 8 or held_branch:
            bottle_z = 0.80
            eef_x = 0.10
            eef_z = 0.90
        elif frame < 30:
            progress = min((frame - 8) / 12.0, 1.0)
            bottle_z = 0.80 + 0.04 * progress
            eef_x = 0.10
            eef_z = 0.90 + 0.08 * progress
        elif branch == "A":
            bottle_z = 0.94
            eef_x = 0.11
            eef_z = 1.04
        else:
            bottle_z = 0.88
            eef_x = 0.105
            eef_z = 0.98
        if realised_gripper is not None:
            gripper = float(realised_gripper)
        else:
            gripper = 1.0 if frame <= 8 or held_branch else 0.0
        step = clock.physics_step_for_frame(frame)
        writer.append_frame(
            frame_index=frame,
            physics_step=step,
            simulator_time_seconds=step / 250,
            rgb=np.full((2, 3, 3), frame % 255, dtype=np.uint8),
            actor_id_mask=np.full((2, 3), 300, dtype=np.uint32),
            actor_pose_wxyz={
                "bottle": np.array([0.10, 0.0, bottle_z, 1.0, 0.0, 0.0, 0.0])
            },
            left_eef_pose_wxyz=np.array(
                [eef_x, 0.0, eef_z, 1.0, 0.0, 0.0, 0.0]
            ),
            right_eef_pose_wxyz=np.array(
                [-0.2, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0]
            ),
            left_gripper=gripper,
            right_gripper=1.0,
            camera_intrinsic_cv=np.eye(3),
            camera_extrinsic_cv=np.eye(4)[:3],
            camera_cam2world_gl=np.eye(4),
        )
    if include_grasp_contact and branch in {"A", "A_prime"}:
        writer.append_contacts([{
            "physics_step": clock.physics_step_for_frame(12),
            "frame_index": 12,
            "body0": "left_gripper",
            "body1": "bottle",
            "body0_actor_id": 9,
            "body1_actor_id": 300,
            "point": [0.1, 0.0, 0.82],
            "separation_m": -0.0001,
        }])
    for frame in support_contact_frames:
        writer.append_contacts([{
            "physics_step": clock.physics_step_for_frame(frame),
            "frame_index": frame,
            "body0": "bottle",
            "body1": "table",
            "body0_actor_id": 300,
            "body1_actor_id": 6,
            "point": [0.1, 0.0, 0.80],
            "separation_m": -0.0001,
        }])
    writer.finalize(status=status, reason="unit_test")


def test_adjust_candidate_accepts_only_from_simulator_evidence(tmp_path):
    roots = {branch: tmp_path / branch for branch in ("A", "A_prime", "A0")}
    for branch, root in roots.items():
        _write_adjust(root, branch)
    result = evaluate_candidate_triplet("adjust_bottle", roots, _config())
    assert result.passed, result.reasons
    assert result.evidence["tc_global"] == 12
    assert result.evidence["t_delta_global"] == 30
    assert result.evidence["adjust_realised_effect_m"] >= 0.03


def test_initial_support_contact_is_phase_aware_for_precontact_a0(tmp_path):
    roots = {branch: tmp_path / branch for branch in ("A", "A_prime", "A0")}
    for branch, root in roots.items():
        frames = (8, 120) if branch == "A0" else (8, 20)
        _write_adjust(root, branch, support_contact_frames=frames)
    result = evaluate_candidate_triplet("adjust_bottle", roots, _config())
    assert result.passed, result.reasons
    assert result.evidence["A_initial_support_actor_ids"] == [6]
    assert result.evidence["A0_initial_support_actor_ids"] == [6]


def test_initial_support_contact_after_shared_grasp_is_rejected_for_active_branch(
    tmp_path,
):
    roots = {branch: tmp_path / branch for branch in ("A", "A_prime", "A0")}
    _write_adjust(roots["A"], "A", support_contact_frames=(8, 100))
    _write_adjust(roots["A_prime"], "A_prime", support_contact_frames=(8, 20))
    _write_adjust(roots["A0"], "A0", support_contact_frames=(8, 120))
    result = evaluate_candidate_triplet("adjust_bottle", roots, _config())
    assert not result.passed
    assert "A:unexpected_transported_contact=table:6" in result.reasons


def test_missing_grasp_contact_is_a_preserved_rejection_reason(tmp_path):
    roots = {branch: tmp_path / branch for branch in ("A", "A_prime", "A0")}
    for branch, root in roots.items():
        _write_adjust(root, branch, include_grasp_contact=(branch != "A"))
    result = evaluate_candidate_triplet("adjust_bottle", roots, _config())
    assert not result.passed
    assert "A:no_simulator_recorded_gripper_target_contact_after_tb" in result.reasons


def test_common_prefix_prefilter_requires_precontact_stationary_target(tmp_path):
    root = tmp_path / "common_prefix"
    _write_adjust(root, "common_prefix", realised_gripper=0.8, status="repro_prefix_complete")
    result = evaluate_common_prefix_state("adjust_bottle", root, _config())
    assert result.passed, result.reasons
    assert result.evidence["active_gripper_realised_at_tb"] == 0.8
    assert result.evidence["precontact_target_gripper_contact_count"] == 0


def _move_window(root, final_xy, *, shared_xy=(0.0, 0.0), pot_xy=(0.2, 0.0)):
    poses = np.zeros((141, 2, 7), dtype=np.float64)
    poses[:, :, 3] = 1.0
    poses[:, :, 2] = 0.8
    poses[:, 1, :3] = np.array([pot_xy[0], pot_xy[1], 0.8])
    poses[20:, 0, :2] = np.asarray(shared_xy, dtype=np.float64)
    poses[-1, 0, :2] = np.asarray(final_xy, dtype=np.float64)
    return SimpleNamespace(
        root=root,
        window_start_global=0,
        actor_names=("can", "pot"),
        actor_pose_wxyz=poses,
        tb_local=8,
        tb_global=8,
    )


def test_zero_move_vector_is_rejected_without_crashing_screening(tmp_path):
    roots = {}
    for branch in ("A", "A_prime"):
        root = tmp_path / branch
        root.mkdir()
        (root / "contacts.jsonl").write_text("", encoding="utf-8")
        roots[branch] = root
    windows = {
        "A": _move_window(roots["A"], [0.0, 0.0]),
        "A_prime": _move_window(roots["A_prime"], [0.0, 0.08]),
    }
    metadata = {
        "A": {
            "intervention": {"branch_value": {"angle_degrees": 0}},
            "related_actor_ids": {"can": [1], "pot": [2]},
        },
        "A_prime": {
            "intervention": {"branch_value": {"angle_degrees": 90}},
            "related_actor_ids": {"can": [1], "pot": [2]},
        },
    }
    reasons = []
    evidence = {"shared_grasp_terminal_global": 20}
    _task_checks(
        "move_can_pot",
        roots,
        windows,
        metadata,
        _config(),
        reasons,
        evidence,
    )
    assert "move_can_pot:realised_transport_direction_undefined" in reasons
    assert evidence["realised_direction_separation_degrees"] is None
    assert evidence["A_direction_error_degrees"] is None


def test_move_direction_is_measured_after_shared_grasp_not_from_tb(tmp_path):
    roots = {}
    for branch in ("A", "A_prime"):
        root = tmp_path / branch
        root.mkdir()
        (root / "contacts.jsonl").write_text("", encoding="utf-8")
        roots[branch] = root
    windows = {
        "A": _move_window(
            roots["A"],
            [0.08, -0.10],
            shared_xy=[0.0, -0.10],
            pot_xy=[0.20, -0.10],
        ),
        "A_prime": _move_window(
            roots["A_prime"],
            [0.0, -0.02],
            shared_xy=[0.0, -0.10],
            pot_xy=[0.20, -0.10],
        ),
    }
    metadata = {
        "A": {
            "intervention": {"branch_value": {"angle_degrees": 0}},
            "related_actor_ids": {"can": [1], "pot": [2]},
        },
        "A_prime": {
            "intervention": {"branch_value": {"angle_degrees": 90}},
            "related_actor_ids": {"can": [1], "pot": [2]},
        },
    }
    reasons = []
    evidence = {"shared_grasp_terminal_global": 20}
    _task_checks(
        "move_can_pot", roots, windows, metadata, _config(), reasons, evidence
    )
    assert not [reason for reason in reasons if reason.startswith("move_can_pot:")]
    assert evidence["transport_measurement_origin_global"] == 20
    assert np.isclose(evidence["A_transport_m"], 0.08)
    assert np.isclose(evidence["A_prime_transport_m"], 0.08)
    assert np.isclose(evidence["realised_direction_separation_degrees"], 90.0)
    assert np.isclose(evidence["A_direction_error_degrees"], 0.0)
    assert np.isclose(evidence["A_prime_direction_error_degrees"], 0.0)
