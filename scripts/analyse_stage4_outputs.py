#!/usr/bin/env python3
"""Analyse the frozen Stage 4 outputs without changing the protocol.

The preservation distance is the repository's pre-existing normalised RGB
masked mean absolute distance.  It is reported as provisional and is kept
separate for pairwise non-local preservation and per-branch common drift.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from math import hypot
from pathlib import Path
import sys
import tempfile
import traceback

import cv2
import h5py
import numpy as np
from PIL import Image
import torch
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bwm_smoke.metrics import (  # noqa: E402
    action_effect_error,
    centroid_displacement,
    common_drift_preservation,
    displacement_direction_agreement,
    pairwise_nonlocal_preservation,
    permutation_control_action_effect,
    three_seed_ratio,
)
from bwm_smoke.simulator_sidecar import sha256_file  # noqa: E402
from bwm_smoke.stage4 import write_new_json  # noqa: E402
from bwm_smoke.stage4_tracking import actor_mask, mask_centroid_xy  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=REPOSITORY_ROOT / "configs/stage4_bwm.yaml"
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def read_video(path: Path, *, width: int, height: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")
    frames = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        if bgr.shape[:2] != (height, width):
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    capture.release()
    array = np.asarray(frames, dtype=np.uint8)
    if array.shape != (141, height, width, 3):
        raise ValueError(f"Unexpected decoded video shape {array.shape}: {path}")
    return array


def write_jpegs(frames: np.ndarray, destination: Path) -> None:
    for frame_index, rgb in enumerate(frames):
        output = destination / f"{frame_index:05d}.jpg"
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(output), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise ValueError(f"Could not write SAM 2 bridge frame: {output}")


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


def load_reference(reference: dict, *, width: int, height: int, dilation: int) -> dict:
    source_root = Path(reference["source_reference_root"])
    metadata = json.loads((source_root / "metadata.json").read_text(encoding="utf-8"))
    start_global = int(metadata["tb_global"]) - 8
    stop_global = int(metadata["te_global"]) + 1
    with h5py.File(source_root / "sidecar.hdf5", "r") as source:
        global_frames = source["frames/frame_index"][start_global:stop_global]
        if not np.array_equal(global_frames, np.arange(start_global, stop_global)):
            raise ValueError(f"Non-contiguous sidecar for {reference['reference_id']}")
        raw_masks = source["frames/actor_id_mask/head_camera"][start_global:stop_global]
    masks = resize_actor_masks(raw_masks, width, height)
    target_ids = [int(value) for value in reference["target_actor_ids"]]
    target_masks = np.stack([actor_mask(mask, target_ids) for mask in masks])
    centroids = np.stack([mask_centroid_xy(mask) for mask in target_masks])
    roi_ids = [int(value) for value in metadata["robot_body_actor_ids"]] + target_ids
    swept_roi = np.any(
        np.stack([actor_mask(mask, roi_ids) for mask in masks[8:]]), axis=0
    ).astype(np.uint8)
    if dilation:
        kernel = np.ones((2 * dilation + 1, 2 * dilation + 1), dtype=np.uint8)
        swept_roi = cv2.dilate(swept_roi, kernel, iterations=1)
    return {
        "frames": None,
        "initial_target_mask": target_masks[8],
        "centroids_xy": centroids,
        "swept_roi": swept_roi.astype(bool),
        "metadata_sha256": sha256_file(source_root / "metadata.json"),
        "sidecar_sha256": sha256_file(source_root / "sidecar.hdf5"),
    }


def sam2_centroids(predictor, frames: np.ndarray, initial_mask: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    centroids = np.full((len(frames), 2), np.nan, dtype=np.float64)
    failures = []
    with tempfile.TemporaryDirectory(prefix="stage4-output-sam2-") as temporary:
        frame_dir = Path(temporary)
        write_jpegs(frames, frame_dir)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = predictor.init_state(
                video_path=str(frame_dir),
                offload_video_to_cpu=True,
                offload_state_to_cpu=False,
                async_loading_frames=False,
            )
            predictor.add_new_mask(
                inference_state=state, frame_idx=8, obj_id=1, mask=initial_mask
            )
            predicted = {}
            for frame_idx, object_ids, mask_logits in predictor.propagate_in_video(
                state,
                start_frame_idx=8,
                max_frame_num_to_track=len(frames) - 8,
                reverse=False,
            ):
                ids = [int(value) for value in object_ids]
                object_index = ids.index(1)
                predicted[int(frame_idx)] = (
                    mask_logits[object_index, 0] > 0.0
                ).detach().cpu().numpy()
            predictor.reset_state(state)
            del state
    torch.cuda.empty_cache()
    for frame_index in range(8, len(frames)):
        mask = predicted.get(frame_index)
        if mask is None:
            failures.append({"frame": frame_index, "reason": "missing_mask"})
        elif mask.shape != initial_mask.shape:
            failures.append(
                {"frame": frame_index, "reason": "mask_shape", "shape": list(mask.shape)}
            )
        elif not np.any(mask):
            failures.append({"frame": frame_index, "reason": "empty_mask"})
        else:
            centroids[frame_index] = mask_centroid_xy(mask)
    return centroids, failures


def framewise_pairwise(first, second, sim_first, sim_second, outside) -> dict:
    rows = []
    for frame_index in range(9, 141):
        value = pairwise_nonlocal_preservation(
            first[frame_index].astype(np.float32) / 255.0,
            second[frame_index].astype(np.float32) / 255.0,
            sim_first[frame_index].astype(np.float32) / 255.0,
            sim_second[frame_index].astype(np.float32) / 255.0,
            outside,
            negative_policy="preserve",
        )
        rows.append({"frame": frame_index, **value})
    corrected = [row["corrected_pairwise_distance"] for row in rows]
    return {
        "distance": "normalised_rgb_masked_mean_absolute_distance",
        "future_frame_count": len(rows),
        "median_corrected_pairwise_distance": float(np.median(corrected)),
        "terminal": rows[-1],
        "per_frame": rows,
    }


def framewise_common(frames, boundary, sim_frames, sim_boundary, outside) -> dict:
    rows = []
    for frame_index in range(9, 141):
        value = common_drift_preservation(
            frames[frame_index].astype(np.float32) / 255.0,
            boundary.astype(np.float32) / 255.0,
            sim_frames[frame_index].astype(np.float32) / 255.0,
            sim_boundary.astype(np.float32) / 255.0,
            outside,
            negative_policy="preserve",
        )
        rows.append({"frame": frame_index, **value})
    corrected = [row["corrected_common_drift"] for row in rows]
    return {
        "distance": "normalised_rgb_masked_mean_absolute_distance",
        "future_frame_count": len(rows),
        "median_corrected_common_drift": float(np.median(corrected)),
        "terminal": rows[-1],
        "per_frame": rows,
    }


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage4_root = Path(config["artifacts"]["stage4_root"])
    metrics_root = stage4_root / "metrics"
    metrics_root.mkdir(parents=True, exist_ok=True)
    attempt_number = len(list(metrics_root.glob("attempt_*"))) + 1
    attempt_root = metrics_root / f"attempt_{attempt_number:02d}"
    attempt_root.mkdir(parents=True, exist_ok=False)
    started_at = utc_now()
    try:
        frozen_path = stage4_root / "protocol/frozen_protocol.json"
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        execution_path = stage4_root / "execution_manifest.json"
        execution = json.loads(execution_path.read_text(encoding="utf-8"))
        input_manifest = json.loads(
            (stage4_root / "input_manifest.json").read_text(encoding="utf-8")
        )
        if execution.get("status") != "all_15_unique_bwm_outputs_complete":
            raise RuntimeError("Execution manifest is not complete")
        if len(execution.get("runs", [])) != 15:
            raise RuntimeError("Expected exactly 15 successful outputs")
        if execution["frozen_protocol_sha256"] != sha256_file(frozen_path):
            raise RuntimeError("Frozen protocol hash changed")
        width, height = int(frozen["inference"]["width"]), int(frozen["inference"]["height"])
        diagonal = hypot(width, height)
        epsilon = float(frozen["metrics"]["tracking_epsilon_normalized"])
        stationary = float(frozen["metrics"]["stationary_motion_threshold_normalized"])
        dilation = int(frozen["metrics"]["swept_mask_dilation_pixels"])
        references_by_id = {
            row["reference_id"]: row for row in input_manifest["references"]
        }
        reference_data = {
            reference_id: load_reference(
                reference, width=width, height=height, dilation=dilation
            )
            for reference_id, reference in references_by_id.items()
        }

        from sam2.build_sam import build_sam2_video_predictor

        predictor = build_sam2_video_predictor(
            frozen["tracking"]["sam2_model_config"],
            frozen["tracking"]["sam2_checkpoint"],
            device="cuda",
            apply_postprocessing=True,
            vos_optimized=False,
        )
        tracks = {}
        generated_frames = {}
        run_by_key = {}
        tracking_failures = []
        for index, success in enumerate(sorted(execution["runs"], key=lambda row: row["run"]["run_id"]), 1):
            run = success["run"]
            run_id = run["run_id"]
            output = Path(success["output"]["path"])
            if sha256_file(output) != success["output"]["sha256"]:
                raise RuntimeError(f"Output hash changed: {run_id}")
            frames = read_video(output, width=width, height=height)
            reference = reference_data[run["reference_id"]]
            centroids, failures = sam2_centroids(
                predictor, frames, reference["initial_target_mask"]
            )
            complete = not failures and np.all(np.isfinite(centroids[8:]))
            if not complete:
                tracking_failures.append({"run_id": run_id, "failures": failures})
            tracks[run_id] = {
                "run": run,
                "complete": bool(complete),
                "failure_records": failures,
                "centroids_xy_frames_8_to_140": centroids[8:].tolist(),
                "terminal_displacement_normalized_xy": (
                    centroid_displacement(
                        centroids[8], centroids[140], width=width, height=height
                    ).tolist()
                    if complete
                    else None
                ),
            }
            generated_frames[run_id] = frames
            run_by_key[(run["state_id"], int(run["generation_seed"]), run["branch"])] = run_id
            print(f"tracked {index}/15 {run_id} complete={complete}", flush=True)

        write_new_json(attempt_root / "centroid_tracks.json", jsonable({
            "schema_version": "1.0.0",
            "method": frozen["tracking"]["generated_video_method"],
            "tracking_epsilon_normalized": epsilon,
            "runs": tracks,
        }))
        if tracking_failures:
            raise RuntimeError(
                f"Generated tracking incomplete; no imputation: {tracking_failures}"
            )

        simulator_frames = {}
        simulator_displacements = {}
        for reference_id, reference in references_by_id.items():
            frames = read_video(
                stage4_root / reference["reference_video"], width=width, height=height
            )
            simulator_frames[reference_id] = frames
            centroids = reference_data[reference_id]["centroids_xy"]
            simulator_displacements[reference_id] = centroid_displacement(
                centroids[8], centroids[140], width=width, height=height
            )

        state_seeds = sorted({(state, seed) for state, seed, _ in run_by_key})
        action_rows = []
        permutation_rows = []
        pairwise_rows = []
        noop_rows = []
        common_rows = []
        for state_id, generation_seed in state_seeds:
            ids = {
                branch: run_by_key[(state_id, generation_seed, branch)]
                for branch in ("A", "A_prime", "A0")
            }
            refs = {
                branch: tracks[ids[branch]]["run"]["reference_id"]
                for branch in ids
            }
            bwm_displacements = {
                branch: np.asarray(
                    tracks[ids[branch]]["terminal_displacement_normalized_xy"],
                    dtype=np.float64,
                )
                for branch in ids
            }
            sim_displacements = {
                branch: simulator_displacements[refs[branch]] for branch in ids
            }
            action = action_effect_error(
                bwm_displacements["A"], bwm_displacements["A_prime"],
                sim_displacements["A"], sim_displacements["A_prime"],
                epsilon=epsilon,
            )
            action["direction_agreement"] = displacement_direction_agreement(
                action["predicted_delta"], action["reference_delta"],
                minimum_norm=stationary,
            )
            action_rows.append({
                "state_id": state_id,
                "generation_seed": generation_seed,
                "set_kind": tracks[ids["A"]]["run"]["set_kind"],
                **jsonable(action),
            })
            permutation_rows.append({
                "state_id": state_id,
                "generation_seed": generation_seed,
                **jsonable(permutation_control_action_effect(
                    bwm_displacements["A"], bwm_displacements["A_prime"],
                    sim_displacements["A"], sim_displacements["A_prime"],
                    epsilon=epsilon,
                )),
            })
            outside_pair = ~(
                reference_data[refs["A"]]["swept_roi"]
                | reference_data[refs["A_prime"]]["swept_roi"]
            )
            pairwise_rows.append({
                "state_id": state_id,
                "generation_seed": generation_seed,
                "outside_roi_pixels": int(outside_pair.sum()),
                **framewise_pairwise(
                    generated_frames[ids["A"]], generated_frames[ids["A_prime"]],
                    simulator_frames[refs["A"]], simulator_frames[refs["A_prime"]],
                    outside_pair,
                ),
            })
            a0_norm = float(np.linalg.norm(bwm_displacements["A0"]))
            noop_rows.append({
                "state_id": state_id,
                "generation_seed": generation_seed,
                "bwm_A0_terminal_displacement_normalized_xy": bwm_displacements["A0"].tolist(),
                "bwm_A0_terminal_displacement_norm": a0_norm,
                "simulator_A0_terminal_displacement_normalized_xy": sim_displacements["A0"].tolist(),
                "stationary_motion_threshold_normalized": stationary,
                "within_stationary_threshold": bool(a0_norm <= stationary),
            })
            for branch in ("A", "A_prime", "A0"):
                outside = ~reference_data[refs[branch]]["swept_roi"]
                common_rows.append({
                    "state_id": state_id,
                    "generation_seed": generation_seed,
                    "branch": branch,
                    "outside_roi_pixels": int(outside.sum()),
                    **framewise_common(
                        generated_frames[ids[branch]], generated_frames[ids[branch]][8],
                        simulator_frames[refs[branch]], simulator_frames[refs[branch]][8],
                        outside,
                    ),
                })

        matched_state = str(frozen["selection"]["matched_state_id"])
        matched_seeds = [int(seed) for seed in frozen["selection"]["matched_generation_seeds"]]
        three_seed_inputs = {
            branch: {
                seed: tracks[run_by_key[(matched_state, seed, branch)]][
                    "terminal_displacement_normalized_xy"
                ]
                for seed in matched_seeds
            }
            for branch in ("A", "A_prime", "A0")
        }
        three_seed = three_seed_ratio(three_seed_inputs, epsilon=epsilon)
        base_actions = [row for row in action_rows if row["generation_seed"] == int(frozen["selection"]["base_generation_seed"])]
        base_noops = [row for row in noop_rows if row["generation_seed"] == int(frozen["selection"]["base_generation_seed"])]
        report = {
            "schema_version": "1.0.0",
            "status": "complete_provisional_smoke_test_metrics",
            "started_at_utc": started_at,
            "ended_at_utc": utc_now(),
            "frozen_protocol_sha256": sha256_file(frozen_path),
            "execution_manifest_sha256": sha256_file(execution_path),
            "scope": {
                "unique_outputs": 15,
                "base_outputs": 9,
                "matched_seed_extras": 6,
                "states": 3,
                "generated_tracks_complete": 15,
            },
            "metric_status": "provisional_three_state_smoke_test_only",
            "preservation_distance": {
                "name": "normalised_rgb_masked_mean_absolute_distance",
                "source": "pre_output_repository_metric_primitive",
                "final_temporal_lpips": False,
                "negative_correction_policy": "preserve",
                "temporal_aggregation": "median_over_future_frames_and_terminal_separate",
            },
            "action_effect": action_rows,
            "action_effect_base_summary": {
                "median_error": float(np.median([row["action_effect_error"] for row in base_actions])),
                "direction_agreement_count": int(sum(row["direction_agreement"] is True for row in base_actions)),
                "direction_evaluable_count": int(sum(row["direction_agreement"] is not None for row in base_actions)),
            },
            "permutation_control": permutation_rows,
            "pairwise_non_local_preservation": pairwise_rows,
            "common_drift_preservation": common_rows,
            "no_op": noop_rows,
            "no_op_base_summary": {
                "within_stationary_threshold_count": int(sum(row["within_stationary_threshold"] for row in base_noops)),
                "evaluated_count": len(base_noops),
            },
            "three_seed": {"state_id": matched_state, **jsonable(three_seed)},
            "tracking_failures": tracking_failures,
        }
        report_path = attempt_root / "metrics_report.json"
        write_new_json(report_path, jsonable(report))
        write_new_json(attempt_root / "success.json", {
            "schema_version": "1.0.0",
            "status": "success",
            "started_at_utc": started_at,
            "ended_at_utc": utc_now(),
            "metrics_report": str(report_path),
            "metrics_report_sha256": sha256_file(report_path),
            "centroid_tracks": str(attempt_root / "centroid_tracks.json"),
            "centroid_tracks_sha256": sha256_file(attempt_root / "centroid_tracks.json"),
        })
        print(f"metrics complete report={report_path}")
        return 0
    except BaseException as error:
        failure_path = attempt_root / "failure.json"
        if not failure_path.exists():
            write_new_json(failure_path, {
                "schema_version": "1.0.0",
                "status": "failed",
                "started_at_utc": started_at,
                "ended_at_utc": utc_now(),
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            })
        raise


if __name__ == "__main__":
    raise SystemExit(main())
