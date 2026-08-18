#!/usr/bin/env python3
"""Freeze SAM 2 output-video tracking from simulator-only references."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from math import ceil, hypot
from pathlib import Path
import sys
import tempfile

import h5py
import numpy as np
from PIL import Image
import torch
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bwm_smoke.simulator_sidecar import sha256_file
from bwm_smoke.stage4 import write_new_json
from bwm_smoke.stage4_tracking import actor_mask, mask_centroid_xy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=REPOSITORY_ROOT / "configs/stage4_bwm.yaml"
    )
    parser.add_argument("--diagnostic-reference")
    parser.add_argument("--diagnostic-dir", type=Path)
    return parser.parse_args()


def resize_actor_masks(masks: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.stack(
        [
            np.asarray(
                Image.fromarray(np.asarray(mask, dtype=np.int32), mode="I").resize(
                    (width, height), resample=Image.Resampling.NEAREST
                ),
                dtype=np.uint32,
            )
            for mask in masks
        ]
    )


def extract_jpegs(
    video_path: Path, destination: Path, *, width: int, height: int
) -> None:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    frame_index = 0
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        if bgr.shape[:2] != (height, width):
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
        output = destination / f"{frame_index:05d}.jpg"
        if not cv2.imwrite(
            str(output), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise ValueError(f"Could not write decoded frame: {output}")
        frame_index += 1
    capture.release()
    if frame_index == 0:
        raise ValueError(f"Decoded zero frames from: {video_path}")


def main() -> int:
    args = parse_args()
    protocol = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage4_root = Path(protocol["artifacts"]["stage4_root"])
    input_manifest = json.loads(
        (stage4_root / "input_manifest.json").read_text(encoding="utf-8")
    )
    tracker_config = protocol["tracking"]
    inference = protocol["inference"]
    width, height = int(inference["width"]), int(inference["height"])

    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(
        tracker_config["sam2_model_config"],
        tracker_config["sam2_checkpoint"],
        device="cuda",
        apply_postprocessing=True,
        vos_optimized=False,
    )
    rows = []
    task_errors: dict[str, list[float]] = {}
    terminal_truth: dict[str, dict[str, np.ndarray]] = {}
    a0_displacements = []
    all_complete = True
    for reference in input_manifest["references"]:
        if (
            args.diagnostic_reference is not None
            and reference["reference_id"] != args.diagnostic_reference
        ):
            continue
        sidecar = Path(reference["source_reference_root"]) / "sidecar.hdf5"
        metadata = json.loads(
            (Path(reference["source_reference_root"]) / "metadata.json").read_text(
                encoding="utf-8"
            )
        )
        start_global = int(metadata["tb_global"]) - 8
        stop_global = int(metadata["te_global"]) + 1
        with h5py.File(sidecar, "r") as source:
            global_frames = source["frames/frame_index"][:]
            if not np.array_equal(
                global_frames[start_global:stop_global],
                np.arange(start_global, stop_global),
            ):
                raise ValueError(
                    f"Non-contiguous sidecar frames for {reference['reference_id']}"
                )
            raw_masks = source["frames/actor_id_mask/head_camera"][
                start_global:stop_global
            ]
        resized_masks = resize_actor_masks(raw_masks, width, height)
        target_ids = reference["target_actor_ids"]
        truth = np.stack(
            [mask_centroid_xy(actor_mask(mask, target_ids)) for mask in resized_masks]
        )
        initial_mask = actor_mask(resized_masks[8], target_ids)
        reference_video = stage4_root / reference["reference_video"]
        diagnostic_rgb: dict[int, np.ndarray] = {}
        with tempfile.TemporaryDirectory(prefix="stage4-sam2-") as temporary:
            frame_dir = Path(temporary)
            extract_jpegs(reference_video, frame_dir, width=width, height=height)
            if len(list(frame_dir.glob("*.jpg"))) != len(resized_masks):
                raise ValueError(
                    f"Decoded frame count mismatch for {reference['reference_id']}"
                )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = predictor.init_state(
                    video_path=str(frame_dir),
                    offload_video_to_cpu=True,
                    offload_state_to_cpu=False,
                    async_loading_frames=False,
                )
                predictor.add_new_mask(
                    inference_state=state,
                    frame_idx=8,
                    obj_id=1,
                    mask=initial_mask,
                )
                predicted: dict[int, np.ndarray] = {}
                for frame_idx, object_ids, mask_logits in predictor.propagate_in_video(
                    state,
                    start_frame_idx=8,
                    max_frame_num_to_track=len(resized_masks) - 8,
                    reverse=False,
                ):
                    object_ids = [int(value) for value in object_ids]
                    object_index = object_ids.index(1)
                    predicted[int(frame_idx)] = (
                        mask_logits[object_index, 0] > 0.0
                    ).detach().cpu().numpy()
                predictor.reset_state(state)
                del state
            if args.diagnostic_reference is not None:
                for frame_index in (8, 32, 80, 140):
                    diagnostic_rgb[frame_index] = np.asarray(
                        Image.open(frame_dir / f"{frame_index:05d}.jpg").convert(
                            "RGB"
                        )
                    )
        torch.cuda.empty_cache()
        failures = []
        centroids = np.full((len(resized_masks), 2), np.nan, dtype=np.float64)
        for frame_index in range(8, len(resized_masks)):
            mask = predicted.get(frame_index)
            if mask is None:
                failures.append({"frame": frame_index, "reason": "missing_mask"})
            elif mask.shape != (height, width):
                failures.append(
                    {
                        "frame": frame_index,
                        "reason": "mask_resolution_mismatch",
                        "shape": list(mask.shape),
                    }
                )
            elif not np.any(mask):
                failures.append({"frame": frame_index, "reason": "empty_mask"})
            else:
                centroids[frame_index] = mask_centroid_xy(mask)
        errors = np.linalg.norm(centroids[8:] - truth[8:], axis=1)
        finite = errors[np.isfinite(errors)]
        complete = len(finite) == len(errors)
        all_complete = all_complete and complete
        task_errors.setdefault(reference["task"], []).extend(finite.tolist())
        terminal_truth.setdefault(reference["state_id"], {})[
            reference["branch"]
        ] = truth[-1]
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
                "centroid_error_pixels_p50": (
                    float(np.percentile(finite, 50)) if len(finite) else None
                ),
                "centroid_error_pixels_p95": (
                    float(np.percentile(finite, 95)) if len(finite) else None
                ),
                "centroid_error_pixels_max": (
                    float(np.max(finite)) if len(finite) else None
                ),
                "failure_records": failures,
            }
        )
        print(
            f"calibrated {reference['reference_id']} complete={complete} "
            f"p95={rows[-1]['centroid_error_pixels_p95']:.3f}px",
            flush=True,
        )
        if args.diagnostic_reference is not None:
            if args.diagnostic_dir is None:
                raise ValueError("--diagnostic-dir is required with --diagnostic-reference")
            args.diagnostic_dir.mkdir(parents=True, exist_ok=False)
            selected_rows = []
            for frame_index, rgb in diagnostic_rgb.items():
                truth_mask = actor_mask(resized_masks[frame_index], target_ids)
                predicted_mask = predicted[frame_index]
                overlay = rgb.astype(np.float32)
                truth_only = truth_mask & ~predicted_mask
                predicted_only = predicted_mask & ~truth_mask
                overlap = truth_mask & predicted_mask
                overlay[truth_only] = 0.45 * overlay[truth_only] + 0.55 * np.asarray(
                    [0, 255, 0], dtype=np.float32
                )
                overlay[predicted_only] = 0.45 * overlay[predicted_only] + 0.55 * np.asarray(
                    [255, 0, 255], dtype=np.float32
                )
                overlay[overlap] = 0.45 * overlay[overlap] + 0.55 * np.asarray(
                    [255, 255, 0], dtype=np.float32
                )
                Image.fromarray(overlay.astype(np.uint8)).save(
                    args.diagnostic_dir / f"frame_{frame_index:03d}.png"
                )
                selected_rows.append(
                    {
                        "frame": frame_index,
                        "truth_pixels": int(truth_mask.sum()),
                        "predicted_pixels": int(predicted_mask.sum()),
                        "intersection_pixels": int(overlap.sum()),
                        "truth_centroid_xy": truth[frame_index].tolist(),
                        "predicted_centroid_xy": centroids[frame_index].tolist(),
                        "centroid_error_pixels": float(errors[frame_index - 8]),
                    }
                )
            write_new_json(
                args.diagnostic_dir / "diagnostic.json",
                {
                    "reference_id": reference["reference_id"],
                    "legend": {
                        "green": "raw_actor_id_truth_only",
                        "magenta": "sam2_prediction_only",
                        "yellow": "overlap",
                    },
                    "selected_frames": selected_rows,
                    "p95_centroid_error_pixels": float(np.percentile(finite, 95)),
                    "maximum_centroid_error_pixels": float(np.max(finite)),
                },
            )
            print(f"diagnostic saved to {args.diagnostic_dir}")
            return 0

    task_p95 = {
        task: float(np.percentile(values, 95))
        for task, values in sorted(task_errors.items())
    }
    maximum_task_p95 = max(task_p95.values())
    terminal_effects = {
        state_id: float(np.linalg.norm(branches["A"] - branches["A_prime"]))
        for state_id, branches in sorted(terminal_truth.items())
    }
    minimum_terminal_effect = min(terminal_effects.values())
    maximum_fraction = float(
        tracker_config["tracker_acceptance"][
            "maximum_taskwise_p95_fraction_of_minimum_terminal_A_A_prime_effect"
        ]
    )
    acceptance_limit = minimum_terminal_effect * maximum_fraction
    passed = bool(all_complete and maximum_task_p95 <= acceptance_limit)
    diagonal = hypot(width, height)
    epsilon = maximum_task_p95 / diagonal
    stationary = max(a0_displacements) / diagonal + epsilon
    report = {
        "schema_version": "1.0.0",
        "status": "passed" if passed else "failed",
        "custom_bwm_outputs_viewed": False,
        "method": tracker_config["generated_video_method"],
        "resolution": [width, height],
        "sam2": {
            "source_commit": tracker_config["sam2_source_commit"],
            "source_archive_sha256": tracker_config["sam2_source_archive_sha256"],
            "model_config": tracker_config["sam2_model_config"],
            "checkpoint": tracker_config["sam2_checkpoint"],
            "checkpoint_sha256": tracker_config["sam2_checkpoint_sha256"],
            "mask_logit_threshold": float(tracker_config["sam2_mask_logit_threshold"]),
            "video_bridge": tracker_config["sam2_video_bridge"],
        },
        "references": rows,
        "taskwise_p95_pixels": task_p95,
        "terminal_A_A_prime_effect_pixels": terminal_effects,
        "acceptance": {
            "maximum_taskwise_p95_pixels": maximum_task_p95,
            "minimum_terminal_A_A_prime_effect_pixels": minimum_terminal_effect,
            "maximum_allowed_fraction": maximum_fraction,
            "maximum_allowed_p95_pixels": acceptance_limit,
            "passed": passed,
        },
        "derived": {
            "tracking_epsilon_normalized": epsilon,
            "stationary_motion_threshold_normalized": stationary,
            "swept_mask_dilation_pixels": int(ceil(maximum_task_p95)),
            "negative_correction_policy": protocol["metrics"][
                "negative_correction_policy"
            ],
        },
    }
    protocol_dir = stage4_root / "protocol"
    report_path = protocol_dir / "tracker_calibration_sam2_1_base_plus.json"
    write_new_json(report_path, report)
    if not passed:
        print("SAM 2 calibration failed before custom BWM output", file=sys.stderr)
        return 1
    frozen = deepcopy(protocol)
    frozen["status"] = "frozen_and_calibrated_before_custom_bwm_output"
    frozen["tracking"]["calibration_report"] = (
        "protocol/tracker_calibration_sam2_1_base_plus.json"
    )
    frozen["tracking"]["calibration_report_sha256"] = sha256_file(report_path)
    frozen["metrics"]["tracking_epsilon_normalized"] = epsilon
    frozen["metrics"]["stationary_motion_threshold_normalized"] = stationary
    frozen["metrics"]["swept_mask_dilation_pixels"] = int(ceil(maximum_task_p95))
    write_new_json(protocol_dir / "frozen_protocol.json", frozen)
    print(
        f"SAM 2 calibration passed p95_max={maximum_task_p95:.3f}px "
        f"epsilon={epsilon:.8f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
