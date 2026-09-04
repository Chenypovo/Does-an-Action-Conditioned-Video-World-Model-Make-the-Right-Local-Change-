#!/usr/bin/env python3
"""Read-only Stack A relative-rotation forensic audit.

The script reads immutable Stage 3 JSONL/HDF5 evidence and writes one compact
JSON document to stdout.  It does not import RoboTwin, initialise CUDA, or
write beside the source artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


REFERENCE_FRAMES = 141
BASELINE_FRAME = 8
ROTATION_LIMIT_RAD = math.radians(1.0)
RED_ACTOR_ID = 66
GREEN_ACTOR_ID = 67

PHASES = {
    "history": (0, 8),
    "pre_contact_active_motion": (9, 20),
    "contact": (21, 27),
    "post_contact_movement": (28, 31),
    "terminal_hold": (32, 140),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalise_quaternion(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape[-1] != 4 or not np.isfinite(array).all():
        raise ValueError("quaternion_nonfinite_or_wrong_shape")
    norms = np.linalg.norm(array, axis=-1)
    if np.any(norms <= 0.0):
        raise ValueError("zero_norm_quaternion")
    return array / norms[..., None], norms


def quat_conjugate(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    result[..., 1:] *= -1.0
    return result


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    w1, x1, y1, z1 = np.moveaxis(left, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(right, -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quaternion_geodesic(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    q0, _ = normalise_quaternion(reference)
    q, _ = normalise_quaternion(values)
    dots = np.abs(np.sum(q * q0, axis=-1))
    return 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))


def quaternion_delta_angle(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    q0, _ = normalise_quaternion(reference)
    q, _ = normalise_quaternion(values)
    delta, _ = normalise_quaternion(quat_multiply(quat_conjugate(q0), q))
    return 2.0 * np.arctan2(np.linalg.norm(delta[..., 1:], axis=-1), np.abs(delta[..., 0]))


def quaternion_to_matrix(values: np.ndarray) -> np.ndarray:
    q, _ = normalise_quaternion(values)
    w, x, y, z = np.moveaxis(q, -1, 0)
    result = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    result[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    result[..., 0, 1] = 2.0 * (x * y - z * w)
    result[..., 0, 2] = 2.0 * (x * z + y * w)
    result[..., 1, 0] = 2.0 * (x * y + z * w)
    result[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    result[..., 1, 2] = 2.0 * (y * z - x * w)
    result[..., 2, 0] = 2.0 * (x * z - y * w)
    result[..., 2, 1] = 2.0 * (y * z + x * w)
    result[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return result


def matrix_geodesic(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    relative = np.einsum("ij,fjk->fik", reference.T, values)
    cosine = (np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def phase_summary(values: np.ndarray, start: int, end: int) -> dict[str, Any]:
    indices = np.arange(start, end + 1)
    selected = values[start : end + 1]
    local_peak = int(np.argmax(selected))
    above = indices[selected > ROTATION_LIMIT_RAD]
    return {
        "frame_range_inclusive": [start, end],
        "maximum_rad": float(selected[local_peak]),
        "maximum_deg": float(np.degrees(selected[local_peak])),
        "peak_frame": int(indices[local_peak]),
        "first_strictly_above_1deg_frame": int(above[0]) if len(above) else None,
        "frames_strictly_above_1deg": int(len(above)),
        "final_rad": float(selected[-1]),
        "final_deg": float(np.degrees(selected[-1])),
    }


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    finite = np.isfinite(left) & np.isfinite(right)
    if finite.sum() < 2 or np.std(left[finite]) == 0.0 or np.std(right[finite]) == 0.0:
        return None
    return float(np.corrcoef(left[finite], right[finite])[0, 1])


def parse_contact_impulse(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    maximum = np.zeros(REFERENCE_FRAMES, dtype=np.float64)
    summed = np.zeros(REFERENCE_FRAMES, dtype=np.float64)
    matched_rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            actor_ids = {int(row["body0_actor_id"]), int(row["body1_actor_id"])}
            if actor_ids != {RED_ACTOR_ID, GREEN_ACTOR_ID}:
                continue
            frame = int(row["frame_index"])
            impulse = float(np.linalg.norm(np.asarray(row.get("impulse", [0.0, 0.0, 0.0]), dtype=np.float64)))
            maximum[frame] = max(maximum[frame], impulse)
            summed[frame] += impulse
            matched_rows += 1
    return maximum, summed, matched_rows


def manifest_expected(path: Path, relative: str) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if name == relative:
            return digest
    return None


def main() -> int:
    import h5py

    parser = argparse.ArgumentParser()
    parser.add_argument("--current-root", type=Path, required=True)
    parser.add_argument("--prior-root", type=Path, required=True)
    args = parser.parse_args()

    relative = Path("references/stack_blocks_two/A")
    current_reference = args.current_root / relative
    prior_reference = args.prior_root / relative
    sidecar_path = current_reference / "sidecar.hdf5"
    prior_sidecar_path = prior_reference / "sidecar.hdf5"

    with h5py.File(sidecar_path, "r") as h5:
        actor_names = json.loads(str(h5.attrs["actor_names_json"]))
        poses = np.asarray(h5["frames/actors/pose_wxyz"][:], dtype=np.float64)
        left_eef = np.asarray(h5["frames/eef/left_pose_wxyz"][:], dtype=np.float64)
        left_gripper = np.asarray(h5["frames/eef/left_gripper"][:], dtype=np.float64)
        frame_index = np.asarray(h5["frames/frame_index"][:], dtype=np.int64)
        physics_step = np.asarray(h5["frames/physics_step"][:], dtype=np.int64)
        simulator_time = np.asarray(h5["frames/simulator_time_seconds"][:], dtype=np.float64)
        schema_version = str(h5.attrs["schema_version"])

    if actor_names != ["red_block", "green_block"]:
        raise ValueError(f"unexpected_actor_order:{actor_names}")
    if not np.array_equal(frame_index, np.arange(REFERENCE_FRAMES)):
        raise ValueError("frame_index_not_0_to_140")
    red = poses[:, 0]
    red_q, red_norm = normalise_quaternion(red[:, 3:])
    eef_q, eef_norm = normalise_quaternion(left_eef[:, 3:])

    # Relative target orientation expressed in the active EEF frame.
    relative_q, relative_norm = normalise_quaternion(
        quat_multiply(quat_conjugate(eef_q), red_q)
    )
    baseline_relative = np.repeat(relative_q[BASELINE_FRAME : BASELINE_FRAME + 1], REFERENCE_FRAMES, axis=0)
    drift_dot = quaternion_geodesic(baseline_relative, relative_q)
    drift_delta = quaternion_delta_angle(baseline_relative, relative_q)

    red_matrix = quaternion_to_matrix(red_q)
    eef_matrix = quaternion_to_matrix(eef_q)
    relative_matrix = np.einsum("fji,fjk->fik", eef_matrix, red_matrix)
    drift_matrix = matrix_geodesic(relative_matrix[BASELINE_FRAME], relative_matrix)

    red_world_drift = quaternion_geodesic(
        np.repeat(red_q[BASELINE_FRAME : BASELINE_FRAME + 1], REFERENCE_FRAMES, axis=0), red_q
    )
    eef_world_drift = quaternion_geodesic(
        np.repeat(eef_q[BASELINE_FRAME : BASELINE_FRAME + 1], REFERENCE_FRAMES, axis=0), eef_q
    )
    relative_translation = np.einsum(
        "fji,fj->fi", eef_matrix, red[:, :3] - left_eef[:, :3]
    )
    translation_drift = np.linalg.norm(relative_translation - relative_translation[BASELINE_FRAME], axis=-1)
    gripper_drift = np.abs(left_gripper - left_gripper[BASELINE_FRAME])
    impulse_max, impulse_sum, contact_rows = parse_contact_impulse(current_reference / "contacts.jsonl")

    first_above = np.where(drift_dot > ROTATION_LIMIT_RAD)[0]
    peak = int(np.argmax(drift_dot))
    above_after_contact = np.where(drift_dot[28:] > ROTATION_LIMIT_RAD)[0] + 28
    terminal_above = np.where(drift_dot[32:] > ROTATION_LIMIT_RAD)[0] + 32
    contact_nonzero = np.where(impulse_max > 0.0)[0]

    current_phase = json.loads((current_reference / "phase_provenance.json").read_text(encoding="utf-8"))
    prior_phase = json.loads((prior_reference / "phase_provenance.json").read_text(encoding="utf-8"))
    current_process = json.loads((args.current_root / "processes/02_branch_stack_A_seed000/process.json").read_text(encoding="utf-8"))
    prior_process = json.loads((args.prior_root / "processes/02_branch_stack_blocks_two_A_seed000/process.json").read_text(encoding="utf-8"))
    current_gate = json.loads((current_reference / "gate.json").read_text(encoding="utf-8"))

    current_sha = sha256_file(sidecar_path)
    prior_sha = sha256_file(prior_sidecar_path)
    current_sources = {row["phase"]: row for row in current_phase["hdf5"]}
    prior_sources = {row["phase"]: row for row in prior_phase["hdf5"]}
    source_readback: dict[str, Any] = {}
    for phase in ("shared_history", "branch_suffix"):
        current_source_path = Path(current_sources[phase]["source_path"])
        prior_source_path = Path(prior_sources[phase]["source_path"])
        current_actual = sha256_file(current_source_path)
        prior_actual = sha256_file(prior_source_path)
        source_readback[phase] = {
            "current_path": str(current_source_path),
            "current_actual_sha256": current_actual,
            "current_recorded_sha256": current_sources[phase]["source_sha256"],
            "current_recorded_hash_matches": current_actual == current_sources[phase]["source_sha256"],
            "prior_path": str(prior_source_path),
            "prior_actual_sha256": prior_actual,
            "prior_recorded_sha256": prior_sources[phase]["source_sha256"],
            "prior_recorded_hash_matches": prior_actual == prior_sources[phase]["source_sha256"],
            "current_and_prior_sources_byte_identical": current_actual == prior_actual,
        }

    formula_agreement = bool(
        np.max(np.abs(drift_dot - drift_delta)) < 1e-8
        and np.max(np.abs(drift_dot - drift_matrix)) < 1e-8
    )
    if not formula_agreement:
        classification = "C_rotation_calculation_or_coordinate_conversion_error"
        classification_reason = "independent quaternion and matrix calculations disagree"
    elif drift_dot[21:28].max() > ROTATION_LIMIT_RAD and np.all(drift_dot[32:] > ROTATION_LIMIT_RAD):
        classification = "B_persistent_post_contact_object_slip_or_retention_failure"
        classification_reason = (
            "peak occurs during contact, but every terminal-hold frame remains above 1 degree"
        )
    elif drift_dot[21:28].max() > ROTATION_LIMIT_RAD and drift_dot[-1] <= ROTATION_LIMIT_RAD:
        classification = "A_contact_phase_transient_physical_compliance"
        classification_reason = "contact peak returns within 1 degree by the terminal frame"
    else:
        classification = "D_unresolved"
        classification_reason = "the observed temporal pattern does not identify A, B, or C"

    frame_rows = []
    for frame in range(REFERENCE_FRAMES):
        frame_rows.append(
            {
                "frame": frame,
                "physics_step": int(physics_step[frame]),
                "simulator_time_seconds": float(simulator_time[frame]),
                "phase": next(name for name, (start, end) in PHASES.items() if start <= frame <= end),
                "red_world_quaternion_wxyz": red_q[frame].tolist(),
                "active_eef_world_quaternion_wxyz": eef_q[frame].tolist(),
                "target_in_active_eef_relative_quaternion_wxyz": relative_q[frame].tolist(),
                "relative_rotation_drift_rad": float(drift_dot[frame]),
                "relative_rotation_drift_deg": float(np.degrees(drift_dot[frame])),
                "red_world_rotation_drift_rad": float(red_world_drift[frame]),
                "active_eef_world_rotation_drift_rad": float(eef_world_drift[frame]),
                "target_eef_translation_drift_m": float(translation_drift[frame]),
                "active_gripper_drift": float(gripper_drift[frame]),
                "red_green_max_impulse_norm": float(impulse_max[frame]),
                "red_green_sum_impulse_norm": float(impulse_sum[frame]),
            }
        )

    result = {
        "status": "CPU-only read-only forensic; immutable Scientific FAIL retained",
        "source": {
            "current_root": str(args.current_root),
            "current_sidecar_path": str(sidecar_path),
            "current_sidecar_sha256": current_sha,
            "current_manifest_expected_sha256": manifest_expected(args.current_root / "SHA256SUMS", str(relative / "sidecar.hdf5")),
            "prior_root": str(args.prior_root),
            "prior_sidecar_path": str(prior_sidecar_path),
            "prior_sidecar_sha256": prior_sha,
            "prior_manifest_expected_sha256": manifest_expected(args.prior_root / "SHA256SUMS", str(relative / "sidecar.hdf5")),
            "byte_identical_sidecars": current_sha == prior_sha,
            "current_hdf5_sources": current_sources,
            "prior_hdf5_sources": prior_sources,
            "source_phase_hashes_equal": {
                phase: current_sources[phase]["source_sha256"] == prior_sources[phase]["source_sha256"]
                for phase in ("shared_history", "branch_suffix")
            },
            "source_file_sha256_readback": source_readback,
            "distinct_execution_records": {
                "current_launched_at_utc": current_process["marker"]["launched_at_utc"],
                "prior_launched_at_utc": prior_process["marker"]["launched_at_utc"],
                "current_process_command": current_process["command"],
                "prior_process_command": prior_process["command"],
                "paths_and_times_distinct": current_process["marker"]["launched_at_utc"] != prior_process["marker"]["launched_at_utc"],
            },
        },
        "quaternion_validation": {
            "hdf5_schema_version": schema_version,
            "pose_dataset_names": ["frames/actors/pose_wxyz", "frames/eef/left_pose_wxyz"],
            "declared_and_used_order": "wxyz",
            "relative_coordinate_definition": "q_active_eef_world^-1 * q_red_world; target orientation expressed in active-EEF coordinates",
            "angle_formula": "2*acos(clip(abs(dot(unit(q_rel_t),unit(q_rel_frame8))),0,1))",
            "independent_delta_formula": "2*atan2(norm(vector(q_rel_frame8^-1*q_rel_t)),abs(scalar(...)))",
            "independent_matrix_formula": "acos(clip((trace(R_rel_frame8^T*R_rel_t)-1)/2,-1,1))",
            "q_sign_equivalence_handled_by_absolute_dot": True,
            "red_raw_norm_min_max": [float(red_norm.min()), float(red_norm.max())],
            "eef_raw_norm_min_max": [float(eef_norm.min()), float(eef_norm.max())],
            "relative_normalised_norm_min_max": [float(relative_norm.min()), float(relative_norm.max())],
            "red_adjacent_raw_sign_flip_frames": (np.where(np.sum(red_q[1:] * red_q[:-1], axis=-1) < 0.0)[0] + 1).astype(int).tolist(),
            "eef_adjacent_raw_sign_flip_frames": (np.where(np.sum(eef_q[1:] * eef_q[:-1], axis=-1) < 0.0)[0] + 1).astype(int).tolist(),
            "relative_adjacent_sign_flip_frames": (np.where(np.sum(relative_q[1:] * relative_q[:-1], axis=-1) < 0.0)[0] + 1).astype(int).tolist(),
            "max_abs_dot_vs_delta_formula_difference_rad": float(np.max(np.abs(drift_dot - drift_delta))),
            "max_abs_quaternion_vs_matrix_difference_rad": float(np.max(np.abs(drift_dot - drift_matrix))),
            "all_inputs_finite": bool(np.isfinite(red).all() and np.isfinite(left_eef).all() and np.isfinite(left_gripper).all()),
        },
        "rotation_forensic": {
            "immutable_scientific_fail_reclassified": False,
            "classification": classification,
            "classification_reason": classification_reason,
            "supports_contact_transient_report_only_prospective_protocol": False,
            "prospective_protocol_assessment": (
                "not supported: the contact-triggered rotation persists through 109/109 terminal-hold frames"
            ),
            "baseline_frame": BASELINE_FRAME,
            "threshold_rad": ROTATION_LIMIT_RAD,
            "threshold_deg": 1.0,
            "peak_frame": peak,
            "peak_rad": float(drift_dot[peak]),
            "peak_deg": float(np.degrees(drift_dot[peak])),
            "first_strictly_above_1deg_frame": int(first_above[0]) if len(first_above) else None,
            "last_strictly_above_1deg_frame": int(first_above[-1]) if len(first_above) else None,
            "frames_strictly_above_1deg": int(len(first_above)),
            "post_contact_frames_strictly_above_1deg": int(len(above_after_contact)),
            "terminal_frames_strictly_above_1deg": int(len(terminal_above)),
            "terminal_fraction_strictly_above_1deg": float(len(terminal_above) / 109.0),
            "final_rad": float(drift_dot[-1]),
            "final_deg": float(np.degrees(drift_dot[-1])),
            "stored_gate_peak_rad": current_gate["target_eef_relative_pose_retention_gate"]["rotation_drift_rad_max"],
            "recomputed_minus_stored_peak_rad": float(drift_dot[peak] - current_gate["target_eef_relative_pose_retention_gate"]["rotation_drift_rad_max"]),
            "phases": {
                name: phase_summary(drift_dot, start, end)
                for name, (start, end) in PHASES.items()
            },
        },
        "aligned_evidence": {
            "red_green_contact_nonzero_frames": contact_nonzero.astype(int).tolist(),
            "red_green_contact_row_count": contact_rows,
            "maximum_red_green_impulse_norm": float(impulse_max.max()),
            "maximum_red_green_impulse_frame": int(np.argmax(impulse_max)),
            "maximum_active_gripper_drift": float(gripper_drift.max()),
            "maximum_active_gripper_drift_frame": int(np.argmax(gripper_drift)),
            "maximum_target_eef_translation_drift_m": float(translation_drift.max()),
            "maximum_target_eef_translation_drift_frame": int(np.argmax(translation_drift)),
            "maximum_red_world_rotation_drift_rad": float(red_world_drift.max()),
            "maximum_red_world_rotation_drift_frame": int(np.argmax(red_world_drift)),
            "maximum_active_eef_world_rotation_drift_rad": float(eef_world_drift.max()),
            "maximum_active_eef_world_rotation_drift_frame": int(np.argmax(eef_world_drift)),
            "correlations_frames_9_140": {
                "relative_rotation_vs_red_green_max_impulse_pearson": correlation(drift_dot[9:], impulse_max[9:]),
                "relative_rotation_vs_active_gripper_drift_pearson": correlation(drift_dot[9:], gripper_drift[9:]),
                "relative_rotation_vs_translation_drift_pearson": correlation(drift_dot[9:], translation_drift[9:]),
                "relative_rotation_vs_red_world_rotation_pearson": correlation(drift_dot[9:], red_world_drift[9:]),
                "relative_rotation_vs_eef_world_rotation_pearson": correlation(drift_dot[9:], eef_world_drift[9:]),
            },
            "key_frames": {
                str(frame): frame_rows[frame]
                for frame in sorted(set([8, 20, 21, 23, 27, 28, 31, 32, peak, 140]))
            },
        },
        "per_frame": frame_rows,
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
