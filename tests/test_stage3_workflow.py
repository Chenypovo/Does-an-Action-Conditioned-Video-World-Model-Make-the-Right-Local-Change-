from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np
import pytest


def _load_workflow():
    path = Path(__file__).parents[1] / "scripts" / "run_stage3_workflow.py"
    spec = spec_from_file_location("stage3_workflow_test_module", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_resume_workflow():
    path = Path(__file__).parents[1] / "scripts" / "resume_stage3_screening.py"
    spec = spec_from_file_location("stage3_resume_workflow_test_module", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_controller_stops_after_two_identical_timeouts(tmp_path):
    workflow = _load_workflow()
    controller = workflow.RunController(timeout_seconds=0, identical_hang_limit=2)
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    first = controller.run(command, tmp_path / "first")
    assert first["timed_out"]
    assert first["consecutive_identical_hangs"] == 1
    assert (tmp_path / "first" / "process.json").is_file()
    with pytest.raises(workflow.RepeatedHang, match="repeated 2 times"):
        controller.run(command, tmp_path / "second")
    assert (tmp_path / "second" / "process.json").is_file()


def test_run_controller_passes_only_explicit_child_environment(tmp_path):
    workflow = _load_workflow()
    controller = workflow.RunController(
        timeout_seconds=10,
        identical_hang_limit=2,
        child_environment={"STAGE3_TEST_ENV": "frozen"},
    )
    command = [sys.executable, "-c", "import os; print(os.environ['STAGE3_TEST_ENV'])"]
    result = controller.run(command, tmp_path / "environment")
    assert result["exit_code"] == 0
    assert (tmp_path / "environment" / "stdout.log").read_text().strip() == "frozen"


def test_child_command_builds_precontact_approach_probe(tmp_path):
    workflow = _load_workflow()
    probe_root = tmp_path / "approach_probe"
    command = workflow._child_command(
        Path(sys.executable),
        tmp_path / "RoboTwin",
        task="adjust_bottle",
        seed=0,
        output_dir=probe_root,
        approach_probe_only=True,
    )
    assert "--approach-probe-only" in command
    assert "--common-prefix-only" not in command
    assert "--candidate-id" not in command
    assert command[command.index("--output-dir") + 1] == str(probe_root)


def test_child_command_connects_probe_to_canonical_prefix(tmp_path):
    workflow = _load_workflow()
    probe_root = tmp_path / "approach_probe"
    command = workflow._child_command(
        Path(sys.executable),
        tmp_path / "RoboTwin",
        task="adjust_bottle",
        seed=0,
        output_dir=tmp_path / "canonical",
        common_prefix_only=True,
        approach_probe_dir=probe_root,
    )
    assert "--common-prefix-only" in command
    assert command[command.index("--approach-probe-dir") + 1] == str(probe_root)


def test_child_command_rejects_branch_without_candidate(tmp_path):
    workflow = _load_workflow()
    with pytest.raises(ValueError, match="candidate_id is required"):
        workflow._child_command(
            Path(sys.executable),
            tmp_path / "RoboTwin",
            task="adjust_bottle",
            seed=0,
            output_dir=tmp_path / "branch",
        )


def test_child_command_connects_a_prime_to_nominal_a_commands(tmp_path):
    workflow = _load_workflow()
    nominal_a = tmp_path / "A"
    command = workflow._child_command(
        Path(sys.executable),
        tmp_path / "RoboTwin",
        task="adjust_bottle",
        seed=0,
        branch="A_prime",
        candidate_id="lift_00",
        output_dir=tmp_path / "A_prime",
        canonical_prefix_dir=tmp_path / "canonical",
        shared_command_source_dir=nominal_a,
    )
    assert command[command.index("--shared-command-source-dir") + 1] == str(
        nominal_a
    )


def test_triplet_replays_only_nominal_a_commands_into_a_prime(tmp_path):
    workflow = _load_workflow()

    class RecordingController:
        def __init__(self):
            self.commands = []

        def run(self, command, _log_dir):
            self.commands.append(command)
            return {"exit_code": 0}

    args = type(
        "Args",
        (),
        {"python": Path(sys.executable), "robotwin_root": tmp_path / "RoboTwin"},
    )()
    controller = RecordingController()
    root = tmp_path / "candidate"
    workflow._run_triplet(
        args,
        controller,
        "adjust_bottle",
        0,
        "lift_00",
        root,
        tmp_path / "canonical",
    )

    commands_by_branch = {
        command[command.index("--branch") + 1]: command
        for command in controller.commands
    }
    assert "--shared-command-source-dir" not in commands_by_branch["A"]
    assert commands_by_branch["A_prime"][
        commands_by_branch["A_prime"].index("--shared-command-source-dir") + 1
    ] == str(root / "A")
    assert "--shared-command-source-dir" not in commands_by_branch["A0"]


def test_next_resume_root_never_reuses_existing_directory(tmp_path):
    workflow = _load_resume_workflow()
    interrupted = tmp_path / "direction_d10_p00"
    interrupted.mkdir()
    first_resume = tmp_path / "direction_d10_p00__resume_01"
    first_resume.mkdir()

    assert workflow._next_resume_root(interrupted) == (
        tmp_path / "direction_d10_p00__resume_02"
    )


def test_reusable_process_attempt_uses_latest_complete_resume(tmp_path):
    workflow = _load_resume_workflow()
    output_root = tmp_path / "approach_probe"
    process_root = tmp_path / "_process" / "approach_probe"

    incomplete = tmp_path / "approach_probe__resume_03"
    incomplete.mkdir()
    (incomplete / "commands.jsonl").write_text("partial")

    complete = tmp_path / "approach_probe__resume_02"
    complete_process = tmp_path / "_process" / "approach_probe__resume_02"
    complete.mkdir()
    complete_process.mkdir(parents=True)
    (complete / "commands.jsonl").write_text("commands")
    (complete / "metadata.json").write_text("{}")
    (complete_process / "process.json").write_text(
        json.dumps({"exit_code": 0, "runtime_seconds": 1.0})
    )

    selected_output, selected_process, record = (
        workflow._load_reusable_process_attempt(
            output_root,
            process_root,
            ("commands.jsonl", "metadata.json"),
        )
    )

    assert selected_output == complete
    assert selected_process == complete_process
    assert record["exit_code"] == 0


def test_interruption_record_is_idempotent_and_preserves_partial_artifact(tmp_path):
    workflow = _load_resume_workflow()
    interrupted = tmp_path / "screening" / "move_can_pot" / "seed_012" / "candidate"
    interrupted.mkdir(parents=True)
    partial = interrupted / "sidecar.hdf5"
    partial.write_bytes(b"partial")
    rejected = []

    for reason in (
        "scheduled_shutdown_2026-08-17T20:00+08:00",
        "source_hash_guard_stop_2026-08-17T20:18+08:00",
    ):
        workflow._record_interruption(
            tmp_path,
            rejected,
            task="move_can_pot",
            seed=12,
            candidate_id="direction_d10_p00",
            interrupted_root=interrupted,
            resume_reason=reason,
        )

    assert partial.read_bytes() == b"partial"
    assert len(rejected) == 1
    assert rejected[0]["reasons"] == [
        "scheduled_shutdown_2026-08-17T20:00+08:00"
    ]
    assert rejected[0]["recovery_policy"] == (
        "rerun_same_frozen_candidate_in_new_suffixed_directory"
    )


def test_candidate_evaluation_paths_include_resumed_attempts(tmp_path):
    workflow = _load_resume_workflow()
    direct = tmp_path / "candidate" / "evaluation.json"
    resumed = tmp_path / "candidate__resume_01" / "evaluation.json"
    direct.parent.mkdir()
    resumed.parent.mkdir()
    direct.write_text("{}")
    resumed.write_text("{}")

    assert workflow._candidate_evaluation_paths(tmp_path, "candidate") == [
        direct,
        resumed,
    ]


def test_candidate_evaluation_paths_skip_invalid_recovery_attempt(tmp_path):
    workflow = _load_resume_workflow()
    invalid = tmp_path / "candidate__resume_01" / "evaluation.json"
    valid = tmp_path / "candidate__resume_02" / "evaluation.json"
    invalid.parent.mkdir()
    valid.parent.mkdir()
    invalid.write_text("{}")
    valid.write_text("{}")
    (invalid.parent / "invalid_recovery_attempt.json").write_text("{}")

    assert workflow._candidate_evaluation_paths(tmp_path, "candidate") == [valid]


def test_invalid_recovery_attempt_is_not_relabelled_as_interruption(tmp_path):
    workflow = _load_resume_workflow()
    invalid = tmp_path / "screening" / "move_can_pot" / "seed_012" / "candidate"
    invalid.mkdir(parents=True)
    (invalid / "invalid_recovery_attempt.json").write_text("{}")
    rejected = []

    workflow._record_interruption(
        tmp_path,
        rejected,
        task="move_can_pot",
        seed=12,
        candidate_id="candidate",
        interrupted_root=invalid,
        resume_reason="source_hash_guard_stop",
    )

    assert rejected == []


def test_unsampled_terminal_contacts_are_preserved_outside_synchronized_stream(
    tmp_path,
):
    workflow = _load_resume_workflow()
    from bwm_smoke.simulator_sidecar import Stage3SidecarWriter, validate_sidecar

    root = tmp_path / "branch"
    writer = Stage3SidecarWriter(
        root,
        actor_names=("target",),
        actor_id_map={
            "name_to_ids": {"target": [17]},
            "id_to_name": {"17": "target"},
        },
        frame_shape=(2, 2),
        metadata={"task": "move_can_pot", "seed": 18, "branch": "A_prime"},
    )
    frame = {
        "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
        "actor_id_mask": np.full((2, 2), 17, dtype=np.uint32),
        "actor_pose_wxyz": {
            "target": np.array([0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0])
        },
        "left_eef_pose_wxyz": np.array([0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0]),
        "right_eef_pose_wxyz": np.array([0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0]),
        "left_gripper": 0.25,
        "right_gripper": 0.75,
        "camera_intrinsic_cv": np.eye(3),
        "camera_extrinsic_cv": np.eye(4)[:3],
        "camera_cam2world_gl": np.eye(4),
    }
    writer.append_frame(
        frame_index=0,
        physics_step=0,
        simulator_time_seconds=0.0,
        **frame,
    )
    writer.append_frame(
        frame_index=1,
        physics_step=8,
        simulator_time_seconds=8 / 250,
        **frame,
    )
    writer.append_contacts(
        (
            {
                "physics_step": 8,
                "frame_index": 1,
                "body0": "finger",
                "body1": "target",
                "point": [0.0, 0.0, 0.8],
            },
            {
                "physics_step": 9,
                "frame_index": 2,
                "body0": "finger",
                "body1": "target",
                "point": [0.0, 0.0, 0.8],
            },
        )
    )
    writer.finalize(status="reference_complete", reason="test")
    original_lines = (root / "contacts.jsonl").read_text().splitlines(keepends=True)
    assert validate_sidecar(root).errors == ("contact_frame",)

    audit = workflow._partition_unsampled_terminal_contacts(root)

    assert audit["unsampled_contact_count"] == 1
    assert audit["original_line_numbers_one_based"] == [2]
    assert (root / "contacts.jsonl").read_text() == original_lines[0]
    assert (root / "contacts_unsampled_after_te.jsonl").read_text() == original_lines[1]
    metadata = json.loads((root / "metadata.json").read_text())
    assert metadata["file_sha256"]["contacts_unsampled_after_te.jsonl"] == (
        workflow.sha256_file(root / "contacts_unsampled_after_te.jsonl")
    )
    assert validate_sidecar(root).passed
    assert workflow._partition_unsampled_terminal_contacts(root) == audit
