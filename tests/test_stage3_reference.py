import numpy as np

from bwm_smoke.simulator_sidecar import PhysicsSampleClock, Stage3SidecarWriter
from bwm_smoke.stage3_reference import (
    first_contact_frame,
    load_reference_window,
    realised_t_delta,
    reference_file_hashes,
    validate_a0_hold,
    validate_normalisation_contract,
    validate_shared_history,
)


def _make_reference(root, *, branch, divergence_frame=None, contact_frame=None):
    writer = Stage3SidecarWriter(
        root,
        actor_names=["target"],
        actor_id_map={"name_to_ids": {"target": [300]}, "id_to_name": {"300": "target"}},
        frame_shape=(2, 3),
        metadata={"task": "adjust_bottle", "seed": 0, "branch": branch},
    )
    clock = PhysicsSampleClock()
    for frame in range(141):
        left_x = 0.1
        if divergence_frame is not None and frame >= divergence_frame:
            left_x += 0.01
        step = clock.physics_step_for_frame(frame)
        writer.append_frame(
            frame_index=frame,
            physics_step=step,
            simulator_time_seconds=step / 250,
            rgb=np.full((2, 3, 3), frame % 255, dtype=np.uint8),
            actor_id_mask=np.full((2, 3), 300, dtype=np.uint32),
            actor_pose_wxyz={"target": np.array([0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0])},
            left_eef_pose_wxyz=np.array([left_x, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
            right_eef_pose_wxyz=np.array([-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
            left_gripper=0.25,
            right_gripper=0.75,
            camera_intrinsic_cv=np.eye(3),
            camera_extrinsic_cv=np.eye(4)[:3],
            camera_cam2world_gl=np.eye(4),
        )
    if contact_frame is not None:
        writer.append_contacts(
            [{
                "physics_step": clock.physics_step_for_frame(contact_frame),
                "frame_index": contact_frame,
                "body0": "left_gripper",
                "body1": "target",
                "point": [0.0, 0.0, 0.8],
            }]
        )
    writer.finalize(status="reference", reason="unit_test")


def test_reference_window_contract_and_realised_events(tmp_path):
    paths = {name: tmp_path / name for name in ("A", "A_prime", "A0")}
    _make_reference(paths["A"], branch="A", contact_frame=4)
    _make_reference(paths["A_prime"], branch="A_prime", divergence_frame=9)
    _make_reference(paths["A0"], branch="A0")
    windows = {
        name: load_reference_window(path, tb_global=8, te_global=140)
        for name, path in paths.items()
    }
    assert windows["A"].eef14.shape == (141, 14)
    assert windows["A"].eef14.dtype == np.float32
    assert windows["A"].tb_local == 8
    assert windows["A"].te_local == 140
    assert len(validate_shared_history([windows["A"], windows["A_prime"], windows["A0"]])) == 9
    assert realised_t_delta(
        windows["A"],
        windows["A_prime"],
        position_tolerance_m=0.001,
        rotation_tolerance_rad=0.01,
        gripper_tolerance=0.01,
    ) == (9, 9)
    held = validate_a0_hold(
        windows["A0"],
        position_tolerance_m=0.001,
        rotation_tolerance_rad=0.01,
        gripper_tolerance=0.01,
    )
    assert held == {"left_gripper_at_tb": 0.25, "right_gripper_at_tb": 0.75}
    assert first_contact_frame(paths["A"], lambda a, b: {a, b} == {"left_gripper", "target"}) == 4
    assert set(reference_file_hashes(paths["A"])) == {
        "actor_id_map.json", "commands.jsonl", "contacts.jsonl", "metadata.json", "sidecar.hdf5"
    }


def test_reference_normalisation_stays_float32_and_reports_clipping(tmp_path):
    root = tmp_path / "A"
    _make_reference(root, branch="A")
    window = load_reference_window(root, tb_global=8, te_global=140)
    evidence = validate_normalisation_contract(
        window,
        np.full(14, -2.0, dtype=np.float32),
        np.full(14, 2.0, dtype=np.float32),
    )
    assert len(evidence["raw_eef14_sha256"]) == 64
    assert len(evidence["normalized_eef14_sha256"]) == 64
    assert evidence["clipped_values"] == 0
    assert len(evidence["clipping_rate_per_dimension"]) == 14
