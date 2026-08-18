#!/usr/bin/env python3
"""Fail-closed Stage 4 pre-inference gate without overwriting earlier evidence."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bwm_smoke.stage4 import (
    array_sha256,
    build_generation_plan,
    load_state_pose_stats,
    write_new_json,
)
from bwm_smoke.conversion import normalise_eef14_from_state_stats
from bwm_smoke.simulator_sidecar import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=REPOSITORY_ROOT / "configs/stage4_bwm.yaml"
    )
    parser.add_argument("--stage2-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def git(repository: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments], text=True
    ).strip()


def read_parquet_matrix(path: Path) -> np.ndarray:
    table = pq.read_table(path)
    if table.column_names != ["observation.state"]:
        raise ValueError(f"Unexpected conditioning columns: {table.column_names}")
    column = table["observation.state"].combine_chunks()
    matrix = np.asarray(column.to_pylist(), dtype=np.float32)
    if matrix.shape != (141, 14) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"Invalid conditioning matrix {path}: {matrix.shape}")
    return matrix


def decoded_video(path: Path) -> tuple[list[np.ndarray], dict]:
    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
        metadata = dict(reader.get_meta_data())
    finally:
        reader.close()
    return frames, metadata


def main() -> int:
    args = parse_args()
    protocol = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage3_root = Path(protocol["artifacts"]["stage3_root"])
    stage4_root = Path(protocol["artifacts"]["stage4_root"])
    bwm_root = Path(protocol["artifacts"]["bwm_root"])
    checks: dict[str, dict] = {}

    def check(name: str, passed: bool, details=None) -> None:
        checks[name] = {"passed": bool(passed), "details": details}

    stage2 = json.loads(args.stage2_report.read_text(encoding="utf-8"))
    check("stage2_gate", stage2.get("overall_pass") is True, str(args.stage2_report))

    frozen_path = stage4_root / "protocol" / "frozen_protocol.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    calibration_path = stage4_root / frozen["tracking"]["calibration_report"]
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    check(
        "frozen_protocol",
        frozen.get("status") == "frozen_and_calibrated_before_custom_bwm_output",
        {"path": str(frozen_path), "sha256": sha256_file(frozen_path)},
    )
    check(
        "tracker_calibration",
        calibration.get("status") == "passed"
        and sha256_file(calibration_path)
        == frozen["tracking"]["calibration_report_sha256"],
        {"path": str(calibration_path), "sha256": sha256_file(calibration_path)},
    )

    expected_key_hashes = {
        "stage3_manifest.json": protocol["provenance"]["stage3_manifest_sha256"],
        "accepted_states.json": protocol["provenance"]["accepted_states_sha256"],
        "_orchestration/final_reference_audit.log": protocol["provenance"][
            "final_reference_audit_sha256"
        ],
    }
    key_hashes = {
        relative: sha256_file(stage3_root / relative)
        for relative in expected_key_hashes
    }
    check("stage3_key_hashes", key_hashes == expected_key_hashes, key_hashes)

    stage3_manifest = json.loads(
        (stage3_root / "stage3_manifest.json").read_text(encoding="utf-8")
    )
    reference_file_mismatches = []
    for reference in stage3_manifest["references"]:
        reference_root = (
            stage3_root
            / "references"
            / reference["state_id"]
            / reference["branch"]
        )
        for filename, expected in reference["file_sha256"].items():
            actual = sha256_file(reference_root / filename)
            if actual != expected:
                reference_file_mismatches.append(
                    {"reference_id": reference["reference_id"], "file": filename}
                )
    check(
        "stage3_nine_reference_files",
        stage3_manifest.get("reference_count") == 9
        and len(stage3_manifest["references"]) == 9
        and not reference_file_mismatches,
        {"mismatches": reference_file_mismatches},
    )

    input_manifest_path = stage4_root / "input_manifest.json"
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    plan = build_generation_plan(stage3_manifest, frozen)
    planned_rows = [asdict(row) for row in plan]
    generation_plan_path = stage4_root / "generation_plan.json"
    saved_plan = json.loads(generation_plan_path.read_text(encoding="utf-8"))
    check(
        "generation_plan_exact_15",
        input_manifest["generation_plan"] == planned_rows
        and saved_plan == planned_rows
        and len(planned_rows) == 15
        and sum(row["set_kind"] == "base" for row in planned_rows) == 9
        and sum(row["set_kind"] == "matched_seed_extra" for row in planned_rows) == 6,
        {
            "runs": len(planned_rows),
            "seeds": sorted({row["generation_seed"] for row in planned_rows}),
            "matched_state": frozen["selection"]["matched_state_id"],
        },
    )

    p01, p99 = load_state_pose_stats(Path(frozen["artifacts"]["stat_json"]))
    input_failures = []
    references_by_id = {
        row["reference_id"]: row for row in input_manifest["references"]
    }
    decoded_histories: dict[str, list[str]] = {}
    for reference_id, reference in references_by_id.items():
        try:
            conditioning_path = stage4_root / reference["conditioning"]
            metadata_path = stage4_root / reference["metadata"]
            history_path = stage4_root / reference["history_video"]
            reference_path = stage4_root / reference["reference_video"]
            if sha256_file(conditioning_path) != reference["conditioning_sha256"]:
                raise ValueError("conditioning hash mismatch")
            if sha256_file(metadata_path) != reference["metadata_sha256"]:
                raise ValueError("metadata hash mismatch")
            if sha256_file(history_path) != reference["history_video_sha256"]:
                raise ValueError("history hash mismatch")
            if sha256_file(reference_path) != reference["reference_video_sha256"]:
                raise ValueError("reference video hash mismatch")
            matrix = read_parquet_matrix(conditioning_path)
            if array_sha256(matrix) != reference["conditioning_raw_eef14_sha256"]:
                raise ValueError("raw EEF14 hash mismatch")
            normalised, clipped, rates = normalise_eef14_from_state_stats(
                matrix, p01, p99
            )
            if (
                array_sha256(normalised)
                != reference["conditioning_normalised_eef14_sha256"]
                or int(np.count_nonzero(clipped))
                != int(reference["normalisation_clipped_values"])
                or not np.allclose(
                    rates,
                    reference["normalisation_clipping_rate_per_dimension"],
                    atol=0.0,
                    rtol=0.0,
                )
            ):
                raise ValueError("normalisation evidence mismatch")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not (
                len(metadata) == 1
                and metadata[0]["length"] == 141
                and metadata[0]["start_frame"] == 0
                and metadata[0]["end_frame"] == 140
            ):
                raise ValueError("metadata inclusive-range mismatch")
            if reference["state_id"] not in decoded_histories:
                history_frames, history_metadata = decoded_video(history_path)
                decoded_hashes = [array_sha256(frame) for frame in history_frames]
                expected_history = input_manifest["histories"][reference["state_id"]]
                if not (
                    len(history_frames) == 9
                    and abs(float(history_metadata["fps"]) - 30.0) <= 1e-9
                    and decoded_hashes == expected_history["decoded_frame_sha256"]
                ):
                    raise ValueError("nine-real-frame history mismatch")
                decoded_histories[reference["state_id"]] = decoded_hashes
            reference_frames, _ = decoded_video(reference_path)
            if len(reference_frames) != 141 or 141 % 4 != 1:
                raise ValueError("reference 4n+1/inclusive-end mismatch")
            if reference["branch"] == "A0":
                source_root = Path(reference["source_reference_root"])
                source_metadata = json.loads(
                    (source_root / "metadata.json").read_text(encoding="utf-8")
                )
                held_commands = []
                with (source_root / "commands.jsonl").open(encoding="utf-8") as stream:
                    for line in stream:
                        command = json.loads(line)
                        if "mode" in command:
                            held_commands.append(command)
                held_command_contract = bool(held_commands) and all(
                    command.get("mode")
                    == "hold_realised_eef_with_preserved_gripper_drive_target"
                    and command.get("left_arm_position") is not None
                    and command.get("right_arm_position") is not None
                    and command.get("left_gripper_normalized") is not None
                    and command.get("right_gripper_normalized") is not None
                    and float(command.get("left_gripper_step_limit", -1.0)) == 0.0
                    and float(command.get("right_gripper_step_limit", -1.0)) == 0.0
                    for command in held_commands
                )
                if not (
                    not np.all(matrix == 0.0)
                    and source_metadata.get("gripper_hold_mode")
                    == "preserve_drive_target"
                    and source_metadata.get("preserved_gripper_drive_target_source")
                    == "precontact_tb"
                    and source_metadata.get("intervention", {}).get("branch_value")
                    is None
                    and held_command_contract
                ):
                    raise ValueError(
                        "A0 realised hold command/trajectory contract failed"
                    )
        except Exception as error:
            input_failures.append({"reference_id": reference_id, "error": repr(error)})
    check(
        "stage4_nine_inputs",
        len(references_by_id) == 9
        and len(decoded_histories) == 3
        and not input_failures,
        {"failures": input_failures},
    )

    check(
        "project_commit",
        git(REPOSITORY_ROOT, "rev-parse", "HEAD")
        == frozen["provenance"]["project_commit"],
        git(REPOSITORY_ROOT, "rev-parse", "HEAD"),
    )
    check(
        "bwm_commit",
        git(bwm_root, "rev-parse", "HEAD") == frozen["provenance"]["bwm_commit"],
        git(bwm_root, "rev-parse", "HEAD"),
    )
    reverse_patch = subprocess.run(
        [
            "git",
            "-C",
            str(bwm_root),
            "apply",
            "--reverse",
            "--check",
            str(REPOSITORY_ROOT / frozen["history_adapter"]["upstream_patch"]),
        ],
        capture_output=True,
        text=True,
    )
    check(
        "bwm_nine_history_patch",
        reverse_patch.returncode == 0,
        reverse_patch.stderr.strip(),
    )
    checkpoint = Path(frozen["artifacts"]["checkpoint"])
    stat_json = Path(frozen["artifacts"]["stat_json"])
    check(
        "checkpoint_and_stat_hashes",
        sha256_file(checkpoint) == frozen["provenance"]["bwm_checkpoint_sha256"]
        and sha256_file(stat_json)
        == frozen["provenance"]["normalisation_stat_sha256"],
        {"checkpoint_size_bytes": checkpoint.stat().st_size},
    )
    existing_outputs = list((stage4_root / "runs").glob("**/*.mp4")) if (stage4_root / "runs").exists() else []
    check("no_pre_gate_bwm_outputs", not existing_outputs, [str(path) for path in existing_outputs])

    overall_pass = all(row["passed"] for row in checks.values())
    report = {
        "schema_version": "1.0.0",
        "gate": "stage4_pre_inference",
        "overall_pass": overall_pass,
        "frozen_protocol_sha256": sha256_file(frozen_path),
        "input_manifest_sha256": sha256_file(input_manifest_path),
        "generation_plan_sha256": sha256_file(generation_plan_path),
        "checks": checks,
    }
    write_new_json(args.output, report)
    print(
        f"stage4 pre-inference gate {'passed' if overall_pass else 'failed'} "
        f"report={args.output}"
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
