from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest


ROOT = Path(__file__).parents[1]
RUNNER = ROOT / "scripts/run_stage3_professor_approved_bounded_continuation_20260903.py"
SPEC = importlib.util.spec_from_file_location("bounded_continuation_20260903", RUNNER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def source() -> str:
    return RUNNER.read_text(encoding="utf-8")


def function_text(name: str, next_name: str) -> str:
    text = source()
    start = text.index(f"def {name}")
    return text[start : text.index(f"def {next_name}", start)]


def make_source_sidecar(path: Path, *, start_z: float = 0.7, end_z: float = 0.8) -> str:
    with h5py.File(path, "w") as h5:
        h5.attrs["actor_names_json"] = json.dumps(["can", "pot"])
        frames = h5.create_group("frames")
        frames.create_dataset("frame_index", data=np.arange(2, dtype=np.int64))
        frames.create_dataset("physics_step", data=np.asarray([0, 10], dtype=np.int64))
        actors = frames.create_group("actors")
        pose = np.zeros((2, 2, 7), dtype=np.float64)
        pose[:, :, 3] = 1.0
        pose[0, 0, 2] = start_z
        pose[1, 0, 2] = end_z
        actors.create_dataset("pose_wxyz", data=pose)
    return MODULE.sha256_file(path)


def make_reference_sidecar(path: Path, *, mask_value: int = 1) -> None:
    with h5py.File(path, "w") as h5:
        frames = h5.create_group("frames")
        rgb = frames.create_group("rgb")
        rgb.create_dataset("head_camera", data=np.zeros((9, 2, 3, 3), dtype=np.uint8))
        masks = frames.create_group("actor_id_mask")
        masks.create_dataset(
            "head_camera", data=np.full((9, 2, 3), mask_value, dtype=np.uint32)
        )
        actors = frames.create_group("actors")
        actors.create_dataset("pose_wxyz", data=np.zeros((9, 2, 7), dtype=np.float32))
        eef = frames.create_group("eef")
        eef.create_dataset("left_pose_wxyz", data=np.zeros((9, 7), dtype=np.float32))
        eef.create_dataset("right_pose_wxyz", data=np.zeros((9, 7), dtype=np.float32))
        eef.create_dataset("left_gripper", data=np.zeros(9, dtype=np.float32))
        eef.create_dataset("right_gripper", data=np.zeros(9, dtype=np.float32))
        camera = frames.create_group("camera")
        camera.create_dataset("intrinsic_cv", data=np.zeros((9, 3, 3), dtype=np.float32))
        camera.create_dataset("extrinsic_cv", data=np.zeros((9, 4, 4), dtype=np.float32))
        frames.create_dataset("physics_step", data=np.arange(9, dtype=np.int64))


def test_scope_status_and_no_stack_A_rerun() -> None:
    assert MODULE.PROTOCOL_STATUS == "professor_approved_as_reported_by_user_20260903"
    assert MODULE.STACK_BRANCHES == ("A_prime", "A0")
    assert MODULE.MOVE_BRANCHES == ("A", "A_prime", "A0")
    assert MODULE.MAXIMUM_SIMULATOR_EXECUTIONS == 6
    assert MODULE.SEED == 0
    assert MODULE.APPROVAL_STATUS["stage4"] == "not_authorised"
    choices = MODULE.parser()._subparsers._group_actions[0].choices
    assert "stack-boundary" not in choices
    assert "stack-branch" in choices


def test_frozen_hashes_and_retreat_vector() -> None:
    assert MODULE.STACK_SOURCE_CHECKPOINT_SHA256 == "049ac597e1ac65a75431a48d191bf1b82e6e91811f4b225ef73de34d8b70b214"
    assert MODULE.MOVE_SOURCE_CHECKPOINT_SHA256 == "0852f4dbe982afce4faf8d8a24116d9236b8ef927551e60e398d19d980e98a29"
    assert MODULE.MOVE_SOURCE_BOUNDARY_SHA256 == "5d8fc3f7f7d60e47a2609ccf6a42673be9a77ee77bbf29bc0e1f4cfa160dd853"
    assert MODULE.MOVE_RETREAT_VECTOR_WORLD_XYZ_M == pytest.approx(
        (-0.14435981543051055, 0.0, 0.0)
    )


def test_retention_is_recomputed_from_source_frame_zero(tmp_path: Path) -> None:
    sidecar = tmp_path / "sidecar.hdf5"
    sidecar_hash = make_source_sidecar(sidecar)
    stored = float(np.float64(0.8) - np.float64(0.7))
    result = MODULE.source_cumulative_retention_gate(
        {"passed": True, "retention_lift_m": stored, "t_pg_global": 1},
        actual_checkpoint_sha256="c",
        actual_boundary_sha256="b",
        expected_checkpoint_sha256="c",
        expected_boundary_sha256="b",
        source_sidecar=sidecar,
        expected_sidecar_sha256=sidecar_hash,
    )
    assert result["passed"]
    assert result["measurement_origin"] == "hash_pinned_guardfix_source_episode_frame_0"
    assert result["start_frame_index"] == 0 and result["end_frame_index"] == 1
    assert result["source_cumulative_retention_lift_m"] == pytest.approx(0.1)
    assert result["displacement_world_xyz_m"] == pytest.approx([0.0, 0.0, 0.1])


def test_retention_fails_closed_for_hash_mismatch_below_gate_and_stored_mismatch(
    tmp_path: Path,
) -> None:
    sidecar = tmp_path / "sidecar.hdf5"
    sidecar_hash = make_source_sidecar(sidecar, start_z=0.7, end_z=0.72)
    result = MODULE.source_cumulative_retention_gate(
        {"passed": True, "retention_lift_m": 0.04, "t_pg_global": 1},
        actual_checkpoint_sha256="changed",
        actual_boundary_sha256="b",
        expected_checkpoint_sha256="c",
        expected_boundary_sha256="b",
        source_sidecar=sidecar,
        expected_sidecar_sha256=sidecar_hash,
    )
    assert not result["passed"]
    assert "source_checkpoint_sha256_mismatch" in result["reasons"]
    assert "source_cumulative_retention_lift_below_existing_gate" in result["reasons"]
    assert "source_stored_retention_does_not_exactly_match_sidecar" in result["reasons"]
    wrong_hash = MODULE.source_cumulative_retention_gate(
        {"passed": True, "retention_lift_m": 0.02, "t_pg_global": 1},
        actual_checkpoint_sha256="c",
        actual_boundary_sha256="b",
        expected_checkpoint_sha256="c",
        expected_boundary_sha256="b",
        source_sidecar=sidecar,
        expected_sidecar_sha256="wrong",
    )
    assert not wrong_hash["passed"]
    assert "source_sidecar_sha256_mismatch" in wrong_hash["reasons"]


def test_incremental_retreat_is_explicitly_separate_from_cumulative_retention(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "tasks/move_can_pot/raw/boundary"
    raw.mkdir(parents=True)
    sidecar = raw / "sidecar.hdf5"
    make_source_sidecar(sidecar, start_z=0.8, end_z=0.801)
    gate = {
        "t_pg_global": 1,
        "retention_provenance": {"source_cumulative_retention_lift_m": 0.1},
    }
    MODULE.write_json(raw / "move_retreat_feasibility_gate.json", gate)
    result = MODULE.enrich_move_retention_provenance(tmp_path)
    assert result["available"]
    updated = MODULE.read_json(raw / "move_retreat_feasibility_gate.json")
    incremental = updated["retention_provenance"]["incremental_retreat_measurement"]
    assert incremental["not_used_as_cumulative_retention_gate"] is True
    assert incremental["incremental_z_displacement_m"] == pytest.approx(0.001)
    assert updated["retention_provenance"]["quantities_are_separate"] is True


def test_orchestrator_has_six_fixed_slots_and_zero_retry() -> None:
    body = function_text("orchestrate", "self_test")
    assert "STACK_BRANCHES" in body and "MOVE_BRANCHES" in body
    assert 'index=3' in body
    assert "MAXIMUM_SIMULATOR_EXECUTIONS" in body
    assert "retry" not in body.lower()
    assert ("range" + "(1, 50)") not in source()
    tree = ast.parse(source())
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imports.update(
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    )
    assert not any(
        "stage4" in name or "sam2" in name or "wan" in name or "bwm" in name
        for name in imports
    )


def test_mask_metrics_repair_is_diagnostics_alias_only() -> None:
    body = function_text("configure_move_runtime", "stack_branch_child")
    assert "helper.mask_metrics = base.mask_metrics" in body
    assert "source_cumulative_retention_gate" in body
    assert "np.clip" not in source().lower()


def test_final_manifest_can_never_hide_stack_A_fail() -> None:
    body = function_text("finalise", "orchestrate")
    assert '"stage3_satisfied": False' in body
    assert '"immutable_stack_A_persistent_rotation_scientific_FAIL"' in body
    assert '"rerun": False' in body
    assert '"reclassified": False' in body
    assert '"execution_runner"' in body
    assert '"finalise_only_runner"' in body


def test_shared_history_uses_camera_datasets_and_detects_one_byte_change(
    tmp_path: Path,
) -> None:
    paths = {}
    for name in ("A", "A_prime", "A0"):
        path = tmp_path / name
        path.mkdir()
        make_reference_sidecar(path / "sidecar.hdf5")
        paths[name] = path
    gate = MODULE.history_identity_gate(paths)
    assert gate["passed"]
    assert all(gate["byte_identity"].values())
    (tmp_path / "A0/sidecar.hdf5").unlink()
    make_reference_sidecar(tmp_path / "A0/sidecar.hdf5", mask_value=2)
    changed = MODULE.history_identity_gate(paths)
    assert not changed["passed"]
    assert not changed["byte_identity"]["actor_id_mask_sha256"]
