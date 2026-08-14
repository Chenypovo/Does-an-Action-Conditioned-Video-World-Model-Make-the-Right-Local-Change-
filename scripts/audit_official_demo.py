#!/usr/bin/env python3
"""Create a static, hash-addressed inventory of the pinned BWM demo.

This script never loads model weights or runs inference.  It validates the
small public videos, Parquet rows, EEF14 extraction, p01/p99 normalisation, and
official autoregressive window plan.  It cannot validate the missing paired
RoboTwin quaternion/Euler golden frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict

import numpy as np
import pyarrow.parquet as pq
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from bwm_smoke.alignment import align_4n_plus_1, official_autoregressive_plan  # noqa: E402
from bwm_smoke.conversion import (  # noqa: E402
    extract_eef14_from_state26,
    normalise_p01_p99,
    state_pose_stats_to_eef14,
)


PINNED_BWM_COMMIT = "44acfd1b06f35f365f02f7bb2fc5da6beafcd6bc"
INFERENCE_LOGIC_FILES = [
    "requirements.txt",
    "scripts/infer.py",
    "scripts/infer_example.sh",
    "scripts/local.example.sh",
    "configs/infer/infer.yaml",
    "configs/model/wan2_2_ti2v_5b.yaml",
    "wan_video_action/data/operators.py",
    "wan_video_action/parsers.py",
    "wan_video_action/pipelines/wan_video_action.py",
    "wan_video_action/utils.py",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_float32(array: np.ndarray) -> str:
    data = np.asarray(array, dtype="<f4")
    return hashlib.sha256(data.tobytes(order="C")).hexdigest()


def git_output(repository: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments], text=True
    ).strip()


def ffprobe_video(path: Path) -> Dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_read_frames,duration",
        "-of",
        "json",
        str(path),
    ]
    payload = json.loads(subprocess.check_output(command, text=True))
    stream = payload["streams"][0]
    numerator, denominator = stream["avg_frame_rate"].split("/")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps_fraction": stream["avg_frame_rate"],
        "fps": float(numerator) / float(denominator),
        "duration_seconds": float(stream["duration"]),
        "decoded_frames": int(stream["nb_read_frames"]),
    }


def load_json_lines(path: Path) -> list[Dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bwm-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-commit", default=PINNED_BWM_COMMIT)
    arguments = parser.parse_args()

    bwm_repo = arguments.bwm_repo.resolve()
    commit = git_output(bwm_repo, "rev-parse", "HEAD")
    if commit != arguments.expected_commit:
        raise SystemExit(
            f"Refusing to audit BWM commit {commit}; expected {arguments.expected_commit}"
        )
    worktree_status = git_output(bwm_repo, "status", "--porcelain")
    if worktree_status:
        raise SystemExit("Refusing to audit a dirty BWM working tree")

    demo_root = bwm_repo / "demo"
    metadata_path = demo_root / "demo.jsonl"
    statistics_path = demo_root / "stat.json"
    config_path = bwm_repo / "configs/infer/infer.yaml"
    metadata = load_json_lines(metadata_path)
    statistics = json.loads(statistics_path.read_text(encoding="utf-8"))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    p01 = state_pose_stats_to_eef14(statistics["state_pose"]["p01"])
    p99 = state_pose_stats_to_eef14(statistics["state_pose"]["p99"])
    episodes = []
    all_length_checks = []
    for item in metadata:
        video_path = demo_root / item["video"]
        parquet_path = demo_root / item["action"]
        video = ffprobe_video(video_path)
        table = pq.read_table(
            parquet_path, columns=["observation.state", "action"]
        )
        # Match the pinned LoadCobotAction `_read_slice` dtype exactly.
        state26 = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action26 = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        eef14 = extract_eef14_from_state26(state26)
        normalised, clipped, clipping_rates = normalise_p01_p99(eef14, p01, p99)
        raw_length = int(item["length"])
        effective_length = align_4n_plus_1(raw_length)
        raw_asset_length_check = (
            raw_length
            == video["decoded_frames"]
            == state26.shape[0]
            == action26.shape[0]
        )
        all_length_checks.append(raw_asset_length_check)
        # Pinned LoadVideoChunk treats metadata end_frame as exclusive, while
        # LoadCobotAction uses end-start+1. The official entry point requests
        # only one source video frame, so this does not change its first-frame
        # demo input, but it blocks reuse as a full aligned history loader.
        video_loader_clip_frames = max(
            0,
            min(video["decoded_frames"], int(item["end_frame"]))
            - int(item["start_frame"]),
        )
        action_loader_rows = int(item["end_frame"]) - int(item["start_frame"]) + 1
        plan = official_autoregressive_plan(
            effective_length,
            chunk_frames=int(config["video"]["num_frames"]),
            history_frames=int(config["video"]["num_history_frames"]),
        )
        first_window_indices = plan[0]["history_indices"] if plan else []
        episodes.append(
            {
                "episode_index": int(item["episode_index"]),
                "task": item.get("task"),
                "metadata_length": raw_length,
                "metadata_start_frame": int(item["start_frame"]),
                "metadata_end_frame": int(item["end_frame"]),
                "video": {
                    "relative_path": item["video"],
                    "size_bytes": video_path.stat().st_size,
                    "sha256": sha256_file(video_path),
                    **video,
                },
                "parquet": {
                    "relative_path": item["action"],
                    "size_bytes": parquet_path.stat().st_size,
                    "sha256": sha256_file(parquet_path),
                    "rows": int(table.num_rows),
                    "observation_state_width": int(state26.shape[1]),
                    "action_width": int(action26.shape[1]),
                    "eef14_ordered_width": int(eef14.shape[1]),
                    "first_20_eef14_float32_sha256": sha256_float32(eef14[:20]),
                    "first_20_normalised_eef14_float32_sha256": sha256_float32(
                        normalised[:20]
                    ),
                    "clipping_rate_per_dimension": clipping_rates.tolist(),
                    "clipped_value_count": int(clipped.sum()),
                },
                "effective_4n_plus_1_frames": effective_length,
                "raw_asset_lengths_match_metadata": raw_asset_length_check,
                "pinned_video_loader_clip_frames_if_full_clip_requested": video_loader_clip_frames,
                "pinned_action_loader_rows_requested": action_loader_rows,
                "full_clip_loader_video_action_lengths_match": video_loader_clip_frames
                == action_loader_rows,
                "official_window_count": len(plan),
                "official_window_generation_seeds": [
                    int(config["training"]["seed"]) + int(window["window"])
                    for window in plan
                ],
                "official_first_window_history_indices": first_window_indices,
                "official_first_window_real_history_frames": len(
                    set(first_window_indices)
                ),
            }
        )

    first_history_indices = (
        episodes[0]["official_first_window_history_indices"] if episodes else []
    )
    result = {
        "schema_version": "0.1.0",
        "audit_type": "static_public_demo_no_inference",
        "bwm_commit": commit,
        "bwm_commit_time": git_output(bwm_repo, "show", "-s", "--format=%cI", "HEAD"),
        "source_files": {
            "demo_jsonl_sha256": sha256_file(metadata_path),
            "state_pose_statistics_sha256": sha256_file(statistics_path),
            "inference_config_sha256": sha256_file(config_path),
            "inference_logic_sha256": {
                relative_path: sha256_file(bwm_repo / relative_path)
                for relative_path in INFERENCE_LOGIC_FILES
            },
        },
        "official_config": {
            "height": int(config["video"]["height"]),
            "width": int(config["video"]["width"]),
            "chunk_frames": int(config["video"]["num_frames"]),
            "history_slots": int(config["video"]["num_history_frames"]),
            "output_fps": int(config["infer"]["fps"]),
            "sampling_steps": int(config["infer"]["num_inference_steps"]),
            "base_seed": int(config["training"]["seed"]),
            "per_window_seed_policy": "base_seed_plus_zero_based_window_index",
            "dtype": config["training"]["mixed_precision"],
            "action_type": config["action"]["action_type"],
            "action_dim": int(config["action"]["action_dim"]),
        },
        "state_pose_statistics": {
            "loader_dtype": "float32",
            "p01": p01.tolist(),
            "p99": p99.tolist(),
        },
        "episodes": episodes,
        "checks": {
            "three_demo_episodes_present": len(episodes) == 3,
            "all_raw_metadata_video_parquet_lengths_match": all(all_length_checks),
            "full_clip_video_and_action_loader_lengths_match": all(
                episode["full_clip_loader_video_action_lengths_match"]
                for episode in episodes
            ),
            "all_source_videos_640x480_30fps": all(
                episode["video"]["width"] == 640
                and episode["video"]["height"] == 480
                and episode["video"]["fps"] == 30.0
                for episode in episodes
            ),
            "config_has_nine_history_slots": int(
                config["video"]["num_history_frames"]
            )
            == 9,
            "official_first_window_uses_nine_distinct_real_frames": len(
                set(first_history_indices)
            )
            == 9,
            "source_and_output_fps_match": all(
                episode["video"]["fps"] == float(config["infer"]["fps"])
                for episode in episodes
            ),
            "twenty_frame_robotwin_quaternion_euler_golden_available": False,
        },
        "limitations": [
            "No model weight was loaded and no BWM output was generated.",
            "The public demo provides BWM Euler states but no confirmed paired RoboTwin quaternion rows, so it cannot close the quaternion-to-Euler golden gate.",
            "The official first window repeats generated frame zero across all history slots; it does not satisfy the research requirement for nine real RGB history frames.",
            "The pinned video loader treats metadata end_frame as exclusive while the action loader uses an inclusive count; the official first-frame demo is unaffected, but a full real-history loader must fix and test this contract.",
            "The configured seed is a base seed; the pinned inference code increments it once per autoregressive window.",
            "The public source videos are 30 fps while the GitHub inference config writes 24 fps output; the smoke-test resampling/alignment policy remains unfrozen."
        ],
    }

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote static official-demo audit: {arguments.output}")
    print(json.dumps(result["checks"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
