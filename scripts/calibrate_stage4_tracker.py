#!/usr/bin/env python3
"""Freeze centroid-tracking thresholds from simulator-only evidence."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from math import ceil, hypot
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bwm_smoke.simulator_sidecar import sha256_file
from bwm_smoke.stage4 import write_new_json
from bwm_smoke.stage4_tracking import (
    KLTProtocol,
    actor_mask,
    reinitialised_klt_centroid_track,
    raw_mask_centroid_track,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=REPOSITORY_ROOT / "configs/stage4_bwm.yaml"
    )
    return parser.parse_args()


def _resize_video(frames: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.stack(
        [cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR) for frame in frames]
    )


def _resize_masks(masks: np.ndarray, width: int, height: int) -> np.ndarray:
    resized = [
        cv2.resize(
            np.asarray(mask, dtype=np.int32),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        for mask in masks
    ]
    return np.asarray(resized, dtype=np.uint32)


def main() -> int:
    args = parse_args()
    protocol = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage3_root = Path(protocol["artifacts"]["stage3_root"])
    stage4_root = Path(protocol["artifacts"]["stage4_root"])
    input_manifest_path = stage4_root / "input_manifest.json"
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    tracker_config = protocol["tracking"]
    inference = protocol["inference"]
    width, height = int(inference["width"]), int(inference["height"])
    reinitialised_klt = KLTProtocol(
        max_corners=int(tracker_config["max_corners"]),
        quality_level=float(tracker_config["quality_level"]),
        min_distance_pixels=float(tracker_config["min_distance_pixels"]),
        block_size=int(tracker_config["block_size"]),
        window_pixels=tuple(int(value) for value in tracker_config["window_pixels"]),
        max_level=int(tracker_config["max_level"]),
        forward_backward_error_pixels_max=float(
            tracker_config["forward_backward_error_pixels_max"]
        ),
        minimum_surviving_points=int(tracker_config["minimum_surviving_points"]),
    )
    rows = []
    task_errors: dict[str, list[float]] = {}
    a0_displacements = []
    terminal_truth: dict[str, dict[str, np.ndarray]] = {}
    all_passed = True
    for reference in input_manifest["references"]:
        sidecar = Path(reference["source_reference_root"]) / "sidecar.hdf5"
        with h5py.File(sidecar, "r") as source:
            global_frames = source["frames/frame_index"][:]
            # Stage 4 windows are always t_b-8 through inclusive t_e.
            metadata = json.loads(
                (Path(reference["source_reference_root"]) / "metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            start_global = int(metadata["tb_global"]) - 8
            stop_global = int(metadata["te_global"]) + 1
            if not np.array_equal(global_frames[start_global:stop_global], np.arange(start_global, stop_global)):
                raise ValueError(f"Non-contiguous sidecar frames for {reference['reference_id']}")
            rgb = source["frames/rgb/head_camera"][start_global:stop_global]
            raw_masks = source["frames/actor_id_mask/head_camera"][start_global:stop_global]
        resized_rgb = _resize_video(rgb, width, height)
        resized_masks = _resize_masks(raw_masks, width, height)
        target_ids = reference["target_actor_ids"]
        truth = raw_mask_centroid_track(resized_masks, target_ids)
        initial_mask = actor_mask(resized_masks[8], target_ids)
        tracked = reinitialised_klt_centroid_track(
            resized_rgb,
            initial_mask,
            initial_frame=int(tracker_config["initialisation_frame"]),
            protocol=reinitialised_klt,
        )
        centroids = tracked["centroids_xy"]
        errors = np.linalg.norm(centroids[8:] - truth[8:], axis=1)
        finite = errors[np.isfinite(errors)]
        complete = bool(tracked["complete"] and len(finite) == len(errors))
        all_passed = all_passed and complete
        task_errors.setdefault(reference["task"], []).extend(finite.tolist())
        terminal_truth.setdefault(reference["state_id"], {})[reference["branch"]] = truth[-1]
        if reference["branch"] == "A0":
            a0_displacements.append(float(np.linalg.norm(truth[-1] - truth[8])))
        rows.append(
            {
                "reference_id": reference["reference_id"],
                "task": reference["task"],
                "branch": reference["branch"],
                "complete": complete,
                "tracked_frames": int(len(finite)),
                "required_frames": int(len(errors)),
                "terminal_surviving_points": int(tracked["surviving_points"][-1]),
                "terminal_forward_backward_error_median_pixels": (
                    float(tracked["forward_backward_error_median_pixels"][-1])
                    if np.isfinite(tracked["forward_backward_error_median_pixels"][-1])
                    else None
                ),
                "centroid_error_pixels_p50": float(np.percentile(finite, 50)) if len(finite) else None,
                "centroid_error_pixels_p95": float(np.percentile(finite, 95)) if len(finite) else None,
                "centroid_error_pixels_max": float(np.max(finite)) if len(finite) else None,
                "failure_records": tracked["failures"],
            }
        )

    task_p95 = {
        task: float(np.percentile(values, 95)) for task, values in sorted(task_errors.items())
    }
    maximum_task_p95 = max(task_p95.values())
    terminal_effects = {
        state_id: float(np.linalg.norm(branches["A"] - branches["A_prime"]))
        for state_id, branches in sorted(terminal_truth.items())
    }
    minimum_terminal_effect = min(terminal_effects.values())
    maximum_error_fraction = float(
        tracker_config["tracker_acceptance"][
            "maximum_taskwise_p95_fraction_of_minimum_terminal_A_A_prime_effect"
        ]
    )
    acceptance_limit = minimum_terminal_effect * maximum_error_fraction
    all_passed = all_passed and maximum_task_p95 <= acceptance_limit
    diagonal = hypot(width, height)
    epsilon = maximum_task_p95 / diagonal
    stationary = max(a0_displacements) / diagonal + epsilon
    report = {
        "schema_version": "1.0.0",
        "status": "passed" if all_passed else "failed",
        "custom_bwm_outputs_viewed": False,
        "method": tracker_config["generated_video_method"],
        "resolution": [width, height],
        "references": rows,
        "taskwise_p95_pixels": task_p95,
        "terminal_A_A_prime_effect_pixels": terminal_effects,
        "acceptance": {
            "maximum_taskwise_p95_pixels": maximum_task_p95,
            "minimum_terminal_A_A_prime_effect_pixels": minimum_terminal_effect,
            "maximum_allowed_fraction": maximum_error_fraction,
            "maximum_allowed_p95_pixels": acceptance_limit,
            "passed": bool(maximum_task_p95 <= acceptance_limit),
        },
        "derived": {
            "tracking_epsilon_normalized": epsilon,
            "stationary_motion_threshold_normalized": stationary,
            "swept_mask_dilation_pixels": int(ceil(maximum_task_p95)),
            "negative_correction_policy": protocol["metrics"]["negative_correction_policy"],
        },
    }
    protocol_dir = stage4_root / "protocol"
    report_path = protocol_dir / "tracker_calibration_reinitialised_klt.json"
    write_new_json(report_path, report)
    if not all_passed:
        print("tracker calibration failed before custom BWM output", file=sys.stderr)
        return 1
    frozen = deepcopy(protocol)
    frozen["status"] = "frozen_and_calibrated_before_custom_bwm_output"
    frozen["tracking"]["calibration_report"] = (
        "protocol/tracker_calibration_reinitialised_klt.json"
    )
    frozen["tracking"]["calibration_report_sha256"] = sha256_file(
        report_path
    )
    frozen["metrics"]["tracking_epsilon_normalized"] = epsilon
    frozen["metrics"]["stationary_motion_threshold_normalized"] = stationary
    frozen["metrics"]["swept_mask_dilation_pixels"] = int(ceil(maximum_task_p95))
    write_new_json(protocol_dir / "frozen_protocol.json", frozen)
    print(
        f"tracker calibration passed p95_max={maximum_task_p95:.3f}px "
        f"epsilon={epsilon:.8f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
