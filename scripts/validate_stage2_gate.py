#!/usr/bin/env python3
"""Fail-closed CPU validation for the Stage 2 EEF and alignment gates."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterable, Sequence

import h5py
import imageio
import imageio.v2 as imageio_v2
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from transforms3d.euler import euler2mat, quat2euler
from transforms3d.quaternions import quat2mat


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from bwm_smoke.alignment import build_index_preserving_alignment  # noqa: E402
from bwm_smoke.conversion import (  # noqa: E402
    ConversionContract,
    convert_robotwin_eef14,
    normalise_eef14_from_state_stats,
    quaternion_wxyz_to_euler_sxyz,
)
from bwm_smoke.history import load_real_history_from_video  # noqa: E402
from bwm_smoke.rollout import (  # noqa: E402
    build_conditioned_rollout_input,
    history_rgb_to_bcthw,
    initialise_rollout_frames,
    materialise_condition_windows,
)


PINNED_BWM_COMMIT = "44acfd1b06f35f365f02f7bb2fc5da6beafcd6bc"
PINNED_ROBOTWIN_REVISION = "c15cc97be71e35244b6605d2d84c187f8565cc4d"
PINNED_ROBOTWIN_SOURCE_COMMIT = "cffb78057724c6899fbae7b71ec4cfb249fbc225"
STAT_SHA256 = "77bd14fad80f855a28bb6767e379aac44660a1a588568ed0a2f8f2806a68c06c"
RGB_OFFSET_CANDIDATES = (-2, -1, 0, 1, 2)
RGB_OFFSET_MIN_MARGIN_MAE = 0.05
CAMERA_IDENTITY_MIN_MARGIN_MAE = 1.0
HISTORY_BOUNDARY = 8
EXPECTED_TOTAL_FRAMES = 436
EXPECTED_TOTAL_QUATERNIONS = 872
IMPLEMENTATION_FILES = (
    "configs/smoke_test.yaml",
    "pyproject.toml",
    "scripts/validate_stage2_gate.py",
    "src/bwm_smoke/__init__.py",
    "src/bwm_smoke/alignment.py",
    "src/bwm_smoke/conversion.py",
    "src/bwm_smoke/history.py",
    "src/bwm_smoke/rollout.py",
    "tests/test_alignment.py",
    "tests/test_conversion.py",
    "tests/test_history.py",
    "tests/test_rollout.py",
)


EPISODES = {
    40: {
        "frames": 143,
        "hdf5_sha256": "a872ec1d6dc3b3b29a9ec707dbb968582e2d01eada2c7f37faef0a4c73722c12",
        "parquet_sha256": "529eee997f345a0b4321e48689027a442821480909c37177111623ffee36627b",
        "mp4_sha256": "9444fb238e9e17784f29ca4f0b03f8c127a54d2dbe3a5816c3c15e80f0d358e7",
        "raw_20_sha256": "9f096facc0a51a1879cb5388777f8c7aade1fdd7a8523d6b475711751e1a7d18",
        "normalised_20_sha256": "9e6a933ac131b87bb7f7369c8768f4945b3b164c9566455a4ad345da9debd3f9",
        "raw_full_sha256": "6aaa26d2cb0691d75684f5bee50ff8d45c922ab6696d6d7d288e83d793fd4f1a",
        "normalised_full_sha256": "dd9f16b72f88f4c78789e5b396a8d64cff6413b651825a61e9dedede24b24cc4",
        "zip_range": "236675344-242297646",
        "zip_member": "aloha-agilex_clean_50/data/episode40.hdf5",
    },
    41: {
        "frames": 150,
        "hdf5_sha256": "3724e586fdd07da0754c0848f850b00bc7f8575c51a20a855c1fdd67b4cbe70c",
        "parquet_sha256": "d867e122475614a54cacadf67f64676b7e430a4e94db19e98c81be47ff548a80",
        "mp4_sha256": "b144b5e0a8269ac83cf0d0e450a70f33969d8f2ba4a68e45ea7f436abe391406",
        "raw_20_sha256": "48339559efed823f9168f26735977822a1c3aa5c9e1372e2c2526d8f04d359f6",
        "normalised_20_sha256": "ae76129caac3f59c1547ed76ab5412e0d9889bbb2278b203f08329f829ef2642",
        "raw_full_sha256": "ca3d0d53e8eded9ae8cf888a150d092658bbab96f40f57b50bc1fa211cc5c2f8",
        "normalised_full_sha256": "e0f337aa3ae5827390ce551ef6cc150a7c1e27f5398150f925fd3b35fc351c39",
        "zip_range": "242297746-248350772",
        "zip_member": "aloha-agilex_clean_50/data/episode41.hdf5",
    },
    42: {
        "frames": 143,
        "hdf5_sha256": "97e4c841b6eaded301725c9100ce6d3b821d6746024c523e60f8760ea2768619",
        "parquet_sha256": "4e68a20c3c1cb9302d52bdf6e421bc0fc31c30259fec1f05a512201ec878dfa1",
        "mp4_sha256": "da297c185879151db54c58b3503919f9ca5a3216f79ab91c0d02b9b2ed1ae49f",
        "raw_20_sha256": "dd0d1f4d33fa8d8b7254e1a228ccab054ebc25e95bba45946ad2c98349d6f854",
        "normalised_20_sha256": "6aeb18b0977e1e5d70c68bd4157de8472780ab2d68dd9bc54f2687c090c8a07c",
        "raw_full_sha256": "6a73eab0f05cf70f31d431fdae5624236b62e177d24179eb7bc3d8ae8e1530cf",
        "normalised_full_sha256": "b63a2558c6eb7b42b0bad89e24ac010eb7b7d7007d3036108224507bdf691908",
        "zip_range": "248350872-254060004",
        "zip_member": "aloha-agilex_clean_50/data/episode42.hdf5",
    },
}

HDF5_FIELDS = {
    "left_pose": "endpose/left_endpose",
    "left_gripper": "endpose/left_gripper",
    "right_pose": "endpose/right_endpose",
    "right_gripper": "endpose/right_gripper",
    "left_joint": "joint_action/left_arm",
    "right_joint": "joint_action/right_arm",
}


class GateFailure(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_float32(array: np.ndarray) -> str:
    canonical = np.ascontiguousarray(array, dtype="<f4")
    return sha256(canonical.tobytes(order="C")).hexdigest()


def git_output(repository: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments],
        text=True,
    ).strip()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(json_safe(report), indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def require(
    report: Dict[str, Any],
    name: str,
    condition: bool,
    details: Any = None,
) -> None:
    passed = bool(condition)
    report["checks"][name] = {
        "passed": passed,
        "details": json_safe(details),
    }
    if not passed:
        raise GateFailure(f"Required check failed: {name}")


def matrix_from_list_column(
    report: Dict[str, Any],
    table: pa.Table,
    column_name: str,
    width: int,
    check_prefix: str,
) -> np.ndarray:
    require(
        report,
        f"{check_prefix}.column_present",
        column_name in table.column_names,
        table.column_names,
    )
    column = table[column_name].combine_chunks()
    require(
        report,
        f"{check_prefix}.no_null_rows",
        column.null_count == 0,
        {"null_count": column.null_count},
    )
    require(
        report,
        f"{check_prefix}.arrow_type",
        pa.types.is_list(column.type) and column.type.value_type == pa.float32(),
        str(column.type),
    )
    rows = column.to_pylist()
    require(
        report,
        f"{check_prefix}.row_width",
        all(row is not None and len(row) == width for row in rows),
        {"expected_width": width, "rows": len(rows)},
    )
    matrix = np.asarray(rows, dtype=np.float32)
    require(
        report,
        f"{check_prefix}.finite",
        matrix.shape == (table.num_rows, width) and np.all(np.isfinite(matrix)),
        {"shape": matrix.shape, "dtype": str(matrix.dtype)},
    )
    return matrix


def direct_bwm_normalise(
    target: np.ndarray, p01: np.ndarray, p99: np.ndarray
) -> np.ndarray:
    target_f4 = np.asarray(target, dtype=np.float32)
    lower = np.asarray(p01, dtype=np.float32)
    upper = np.asarray(p99, dtype=np.float32)
    result = 2.0 * (target_f4 - lower) / (upper - lower + 1e-8) - 1.0
    return np.asarray(np.clip(result, -1.0, 1.0), dtype="<f4")


def decode_jpeg(value: Any) -> np.ndarray:
    with Image.open(BytesIO(bytes(value))) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def mean_absolute_pixel_error(left: np.ndarray, right: np.ndarray) -> float:
    return float(
        np.mean(
            np.abs(
                left.astype(np.int16, copy=False) - right.astype(np.int16, copy=False)
            )
        )
    )


def decode_video_for_offset(
    path: Path,
    target_size: Sequence[int],
) -> tuple[np.ndarray, Dict[str, Any]]:
    reader = imageio_v2.get_reader(str(path), format="ffmpeg")
    frames = []
    try:
        metadata = reader.get_meta_data()
        for frame in reader.iter_data():
            rgb = np.asarray(frame)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise GateFailure(f"Invalid decoded RGB frame {rgb.shape} {rgb.dtype}")
            resized = Image.fromarray(rgb).resize(
                tuple(int(value) for value in target_size),
                Image.Resampling.BILINEAR,
            )
            frames.append(np.asarray(resized, dtype=np.uint8))
    finally:
        reader.close()
    if not frames:
        raise GateFailure(f"No frames decoded from {path}")
    return np.stack(frames), dict(metadata)


def offset_scores(
    video_frames: np.ndarray,
    hdf_frames: np.ndarray,
    offsets: Iterable[int],
    selected_video_indices: Sequence[int] | None = None,
) -> Dict[int, float]:
    if selected_video_indices is None:
        base_indices = range(video_frames.shape[0])
    else:
        base_indices = [int(index) for index in selected_video_indices]
    scores = {}
    for offset in offsets:
        errors = []
        for video_index in base_indices:
            hdf_index = video_index + int(offset)
            if (
                0 <= video_index < video_frames.shape[0]
                and 0 <= hdf_index < hdf_frames.shape[0]
            ):
                errors.append(
                    mean_absolute_pixel_error(
                        video_frames[video_index],
                        hdf_frames[hdf_index],
                    )
                )
        if not errors:
            raise GateFailure(f"No RGB pairs for offset {offset}")
        scores[int(offset)] = float(np.mean(errors))
    return scores


def score_camera_subset(
    video_frames: np.ndarray,
    hdf5: h5py.File,
    camera: str,
    indices: Sequence[int],
) -> float:
    dataset = hdf5[f"observation/{camera}/rgb"]
    errors = [
        mean_absolute_pixel_error(video_frames[index], decode_jpeg(dataset[index]))
        for index in indices
    ]
    return float(np.mean(errors))


def quaternion_oracle_metrics(
    quaternion: np.ndarray,
    target_euler: np.ndarray,
) -> Dict[str, float]:
    oracle_euler = np.asarray(
        [quat2euler(row, axes="sxyz") for row in quaternion],
        dtype=np.float64,
    )
    converter_euler = quaternion_wxyz_to_euler_sxyz(quaternion)
    oracle_error = np.max(np.abs(converter_euler - oracle_euler))
    target_error = np.max(np.abs(target_euler.astype(np.float64) - oracle_euler))
    rotation_errors = []
    for source_quaternion, target_angles in zip(quaternion, target_euler):
        source_matrix = quat2mat(source_quaternion)
        target_matrix = euler2mat(*target_angles, axes="sxyz")
        rotation_errors.append(np.linalg.norm(source_matrix - target_matrix))
    return {
        "converter_vs_transforms3d_max_abs_rad": float(oracle_error),
        "target_vs_transforms3d_max_abs_rad": float(target_error),
        "target_rotation_frobenius_max": float(np.max(rotation_errors)),
        "quaternion_norm_deviation_max": float(
            np.max(np.abs(np.linalg.norm(quaternion, axis=1) - 1.0))
        ),
        "distance_to_gimbal_lock_min_rad": float(
            np.min(np.abs(np.pi / 2 - np.abs(target_euler[:, 1])))
        ),
    }


def validate_episode(
    report: Dict[str, Any],
    episode: int,
    specification: Dict[str, Any],
    fixture_dir: Path,
    bwm_root: Path,
    p01: np.ndarray,
    p99: np.ndarray,
) -> Dict[str, Any]:
    prefix = f"episode_{episode}"
    hdf5_path = fixture_dir / f"episode{episode}.hdf5"
    parquet_path = (
        bwm_root
        / "demo"
        / "adjust_bottle"
        / "data"
        / "chunk-000"
        / f"episode_0000{episode}.parquet"
    )
    mp4_path = (
        bwm_root
        / "demo"
        / "adjust_bottle"
        / "videos"
        / "chunk-000"
        / f"episode_0000{episode}.mp4"
    )
    for kind, path in (
        ("hdf5", hdf5_path),
        ("parquet", parquet_path),
        ("mp4", mp4_path),
    ):
        require(
            report,
            f"{prefix}.{kind}.exists",
            path.is_file(),
            str(path),
        )
    file_hashes = {
        "hdf5": sha256_file(hdf5_path),
        "parquet": sha256_file(parquet_path),
        "mp4": sha256_file(mp4_path),
    }
    for kind in file_hashes:
        require(
            report,
            f"{prefix}.{kind}.sha256",
            file_hashes[kind] == specification[f"{kind}_sha256"],
            {
                "actual": file_hashes[kind],
                "expected": specification[f"{kind}_sha256"],
            },
        )

    table = pq.read_table(parquet_path)
    require(
        report,
        f"{prefix}.parquet.rows",
        table.num_rows == specification["frames"],
        {"rows": table.num_rows, "expected": specification["frames"]},
    )
    state26 = matrix_from_list_column(
        report,
        table,
        "observation.state",
        26,
        f"{prefix}.observation_state",
    )
    matrix_from_list_column(
        report,
        table,
        "action",
        26,
        f"{prefix}.action_schema_only_not_conditioning",
    )
    target = np.ascontiguousarray(
        np.column_stack(
            (
                state26[:, 7:13],
                state26[:, 6],
                state26[:, 20:26],
                state26[:, 19],
            )
        ),
        dtype=np.float32,
    )

    with h5py.File(hdf5_path, "r") as hdf5:
        arrays = {}
        for name, field in HDF5_FIELDS.items():
            require(
                report,
                f"{prefix}.hdf5_field.{name}",
                field in hdf5,
                field,
            )
            arrays[name] = np.asarray(hdf5[field])
        expected_shapes = {
            "left_pose": (specification["frames"], 7),
            "left_gripper": (specification["frames"],),
            "right_pose": (specification["frames"], 7),
            "right_gripper": (specification["frames"],),
            "left_joint": (specification["frames"], 6),
            "right_joint": (specification["frames"], 6),
        }
        require(
            report,
            f"{prefix}.hdf5_shapes",
            all(arrays[name].shape == shape for name, shape in expected_shapes.items()),
            {name: arrays[name].shape for name in arrays},
        )
        require(
            report,
            f"{prefix}.hdf5_numeric_dtype_and_finite",
            all(value.dtype == np.float64 for value in arrays.values())
            and all(np.all(np.isfinite(value)) for value in arrays.values()),
            {name: str(value.dtype) for name, value in arrays.items()},
        )

        source_pair_checks = {
            "left_joint": np.array_equal(
                arrays["left_joint"].astype(np.float32), state26[:, 0:6]
            ),
            "left_gripper": np.array_equal(
                arrays["left_gripper"].astype(np.float32), state26[:, 6]
            ),
            "left_xyz": np.array_equal(
                arrays["left_pose"][:, :3].astype(np.float32), state26[:, 7:10]
            ),
            "right_joint": np.array_equal(
                arrays["right_joint"].astype(np.float32), state26[:, 13:19]
            ),
            "right_gripper": np.array_equal(
                arrays["right_gripper"].astype(np.float32), state26[:, 19]
            ),
            "right_xyz": np.array_equal(
                arrays["right_pose"][:, :3].astype(np.float32), state26[:, 20:23]
            ),
        }
        require(
            report,
            f"{prefix}.independent_pair_identity",
            all(source_pair_checks.values()),
            source_pair_checks,
        )

        converted = convert_robotwin_eef14(
            arrays["left_pose"],
            arrays["left_gripper"],
            arrays["right_pose"],
            arrays["right_gripper"],
            contract=ConversionContract(),
        )
        require(
            report,
            f"{prefix}.raw_eef14_exact_float32",
            np.array_equal(converted, target),
            {
                "equal_elements": int(np.count_nonzero(converted == target)),
                "total_elements": int(target.size),
                "max_abs": float(
                    np.max(
                        np.abs(converted.astype(np.float64) - target.astype(np.float64))
                    )
                ),
            },
        )

        left_metrics = quaternion_oracle_metrics(
            arrays["left_pose"][:, 3:7],
            target[:, 3:6],
        )
        right_metrics = quaternion_oracle_metrics(
            arrays["right_pose"][:, 3:7],
            target[:, 10:13],
        )
        require(
            report,
            f"{prefix}.independent_transforms3d_oracle",
            max(
                left_metrics["converter_vs_transforms3d_max_abs_rad"],
                right_metrics["converter_vs_transforms3d_max_abs_rad"],
            )
            <= 1e-12
            and max(
                left_metrics["target_vs_transforms3d_max_abs_rad"],
                right_metrics["target_vs_transforms3d_max_abs_rad"],
            )
            <= 1e-6
            and max(
                left_metrics["target_rotation_frobenius_max"],
                right_metrics["target_rotation_frobenius_max"],
            )
            <= 1e-6,
            {"left": left_metrics, "right": right_metrics},
        )
        require(
            report,
            f"{prefix}.canonical_euler_ranges",
            bool(
                np.all(np.abs(target[:, [3, 5, 10, 12]]) <= np.pi + 1e-6)
                and np.all(np.abs(target[:, [4, 11]]) <= np.pi / 2 + 1e-6)
            ),
            {
                "max_abs_roll_yaw": float(np.max(np.abs(target[:, [3, 5, 10, 12]]))),
                "max_abs_pitch": float(np.max(np.abs(target[:, [4, 11]]))),
            },
        )

        expected_normalised = direct_bwm_normalise(target, p01, p99)
        actual_normalised, clipped_mask, clipping_rates = (
            normalise_eef14_from_state_stats(converted, p01, p99)
        )
        require(
            report,
            f"{prefix}.normalised_eef14_exact_float32",
            np.array_equal(actual_normalised, expected_normalised),
            {
                "max_abs": float(
                    np.max(
                        np.abs(
                            actual_normalised.astype(np.float64)
                            - expected_normalised.astype(np.float64)
                        )
                    )
                ),
                "clipped_values": int(np.count_nonzero(clipped_mask)),
            },
        )

        hashes = {
            "raw_20_sha256": sha256_float32(converted[:20]),
            "normalised_20_sha256": sha256_float32(actual_normalised[:20]),
            "raw_full_sha256": sha256_float32(converted),
            "normalised_full_sha256": sha256_float32(actual_normalised),
        }
        require(
            report,
            f"{prefix}.golden_hashes",
            all(hashes[name] == specification[name] for name in hashes),
            {
                name: {
                    "actual": hashes[name],
                    "expected": specification[name],
                }
                for name in hashes
            },
        )

        wrong_xyzw_left = arrays["left_pose"].copy()
        wrong_xyzw_right = arrays["right_pose"].copy()
        wrong_xyzw_left[:, 3:7] = arrays["left_pose"][:, [4, 5, 6, 3]]
        wrong_xyzw_right[:, 3:7] = arrays["right_pose"][:, [4, 5, 6, 3]]
        wrong_xyzw = convert_robotwin_eef14(
            wrong_xyzw_left,
            arrays["left_gripper"],
            wrong_xyzw_right,
            arrays["right_gripper"],
            contract=ConversionContract(),
        )
        wrong_unit = convert_robotwin_eef14(
            arrays["left_pose"],
            arrays["left_gripper"],
            arrays["right_pose"],
            arrays["right_gripper"],
            contract=ConversionContract(position_unit="millimetre"),
        )
        swapped = np.column_stack((target[:, 7:14], target[:, 0:7]))
        inverted_gripper = target.copy()
        inverted_gripper[:, [6, 13]] = 1.0 - inverted_gripper[:, [6, 13]]
        negative_controls = {
            "xyzw_misread_rejected_by_exact_match": not np.array_equal(
                wrong_xyzw, target
            ),
            "millimetre_misread_rejected_by_exact_match": not np.array_equal(
                wrong_unit, target
            ),
            "arm_swap_rejected_by_exact_match": not np.array_equal(swapped, target),
            "gripper_inversion_rejected_by_exact_match": not np.array_equal(
                inverted_gripper, target
            ),
        }
        require(
            report,
            f"{prefix}.negative_controls",
            all(negative_controls.values()),
            negative_controls,
        )

        hdf_rgb = np.stack(
            [decode_jpeg(value) for value in hdf5["observation/head_camera/rgb"]]
        )
        target_size = (hdf_rgb.shape[2], hdf_rgb.shape[1])
        video_rgb, video_metadata = decode_video_for_offset(mp4_path, target_size)
        require(
            report,
            f"{prefix}.video_state_equal_length",
            video_rgb.shape[0] == state26.shape[0] == hdf_rgb.shape[0],
            {
                "video_frames": video_rgb.shape[0],
                "state_rows": state26.shape[0],
                "hdf_rgb_frames": hdf_rgb.shape[0],
            },
        )
        source_fps = float(video_metadata.get("fps", float("nan")))
        require(
            report,
            f"{prefix}.source_fps_30_no_resampling",
            np.isfinite(source_fps) and abs(source_fps - 30.0) <= 1e-9,
            {"source_fps": source_fps, "output_fps": 24},
        )

        maximum_offset = max(abs(value) for value in RGB_OFFSET_CANDIDATES)
        common_indices = np.arange(
            maximum_offset,
            hdf_rgb.shape[0] - maximum_offset,
            dtype=np.int64,
        )
        full_offset_scores = offset_scores(
            video_rgb,
            hdf_rgb,
            RGB_OFFSET_CANDIDATES,
            common_indices,
        )
        common_motion = np.asarray(
            [
                mean_absolute_pixel_error(hdf_rgb[index], hdf_rgb[index - 1])
                for index in common_indices
            ]
        )
        motion_count = min(32, common_motion.shape[0])
        motion_indices = common_indices[np.argsort(common_motion)[-motion_count:]]
        motion_offset_scores = offset_scores(
            video_rgb,
            hdf_rgb,
            RGB_OFFSET_CANDIDATES,
            motion_indices,
        )
        best_full = min(full_offset_scores, key=full_offset_scores.get)
        best_motion = min(motion_offset_scores, key=motion_offset_scores.get)
        second_full = sorted(full_offset_scores.values())[1]
        second_motion = sorted(motion_offset_scores.values())[1]
        full_margin = second_full - full_offset_scores[0]
        motion_margin = second_motion - motion_offset_scores[0]
        require(
            report,
            f"{prefix}.rgb_state_offset_zero_unique",
            best_full == 0
            and best_motion == 0
            and full_margin >= RGB_OFFSET_MIN_MARGIN_MAE
            and motion_margin >= RGB_OFFSET_MIN_MARGIN_MAE,
            {
                "full_sequence_mae": full_offset_scores,
                "motion_subset_mae": motion_offset_scores,
                "motion_indices": motion_indices,
                "full_margin": full_margin,
                "motion_margin": motion_margin,
                "minimum_margin": RGB_OFFSET_MIN_MARGIN_MAE,
            },
        )

        camera_indices = np.linspace(
            0,
            specification["frames"] - 1,
            num=min(12, specification["frames"]),
            dtype=np.int64,
        )
        camera_scores = {
            camera: score_camera_subset(video_rgb, hdf5, camera, camera_indices)
            for camera in (
                "front_camera",
                "head_camera",
                "left_camera",
                "right_camera",
            )
        }
        camera_order = sorted(camera_scores, key=camera_scores.get)
        camera_margin = camera_scores[camera_order[1]] - camera_scores[camera_order[0]]
        require(
            report,
            f"{prefix}.mp4_is_head_camera",
            camera_order[0] == "head_camera"
            and camera_margin >= CAMERA_IDENTITY_MIN_MARGIN_MAE,
            {
                "scores_mae": camera_scores,
                "margin": camera_margin,
                "minimum_margin": CAMERA_IDENTITY_MIN_MARGIN_MAE,
                "indices": camera_indices,
            },
        )

    alignment = build_index_preserving_alignment(
        video_frames=specification["frames"],
        state_rows=state26.shape[0],
        start_frame=0,
        end_frame_inclusive=specification["frames"] - 1,
        rgb_state_offset=0,
        source_fps=source_fps,
        output_fps=24,
    )
    require(
        report,
        f"{prefix}.joint_4n_plus_1_alignment",
        alignment.video_indices == alignment.state_indices
        and alignment.effective_length % 4 == 1
        and alignment.raw_length == specification["frames"],
        {
            "raw_length": alignment.raw_length,
            "effective_length": alignment.effective_length,
            "kept_first": alignment.video_indices[0],
            "kept_last": alignment.video_indices[-1],
            "dropped_video_indices": alignment.dropped_video_indices,
            "dropped_state_indices": alignment.dropped_state_indices,
            "metadata_end_frame_inclusive": alignment.metadata_end_frame_inclusive,
            "resampling_policy": alignment.resampling_policy,
        },
    )

    history = load_real_history_from_video(
        mp4_path,
        actual_normalised,
        tb=HISTORY_BOUNDARY,
        history_frames=9,
        stride=1,
        rgb_state_offset=0,
    )
    prepared = build_conditioned_rollout_input(
        history,
        actual_normalised,
        end_frame_inclusive=specification["frames"] - 1,
        chunk_frames=57,
        output_fps=24,
    )
    input_bcthw = history_rgb_to_bcthw(history)
    rollout_frames = initialise_rollout_frames(input_bcthw)
    reconstructed_history = np.stack(rollout_frames, axis=2)
    condition_windows = materialise_condition_windows(
        prepared.conditions[None, ...],
        prepared.windows,
    )
    future_local_indices = [
        index for window in prepared.windows for index in window["future_indices"]
    ]
    require(
        report,
        f"{prefix}.real_nine_history_rollout_integration",
        history.video_indices == tuple(range(9))
        and history.state_indices == tuple(range(9))
        and np.array_equal(reconstructed_history, input_bcthw)
        and np.array_equal(history.states, actual_normalised[:9])
        and prepared.initial_generated_frames == 9
        and prepared.first_prediction_source_video_index == 9
        and prepared.first_prediction_source_state_index == 9
        and future_local_indices == list(range(9, prepared.alignment.effective_length))
        and all(
            window.shape[1] == prepared.windows[index]["infer_frames"]
            for index, window in enumerate(condition_windows)
        ),
        {
            "history_video_indices": history.video_indices,
            "history_state_indices": history.state_indices,
            "history_frame_sha256": history.frame_sha256,
            "history_frame_times_seconds": history.frame_times_seconds,
            "history_frame_shape": history.frames.shape,
            "history_frame_dtype": str(history.frames.dtype),
            "history_state_sha256": sha256_float32(history.states),
            "source_fps": history.source_fps,
            "first_prediction_source_video_index": (
                prepared.first_prediction_source_video_index
            ),
            "first_prediction_source_state_index": (
                prepared.first_prediction_source_state_index
            ),
            "initial_generated_frames": prepared.initial_generated_frames,
            "window_condition_source_video_indices": [
                window["condition_source_video_indices"] for window in prepared.windows
            ],
            "window_condition_source_state_indices": [
                window["condition_source_state_indices"] for window in prepared.windows
            ],
        },
    )

    return {
        "episode": episode,
        "rows": int(state26.shape[0]),
        "quaternions": int(state26.shape[0] * 2),
        "files": {
            "hdf5": str(hdf5_path),
            "parquet": str(parquet_path),
            "mp4": str(mp4_path),
            "sha256": file_hashes,
            "zip_range": specification["zip_range"],
            "zip_member": specification["zip_member"],
        },
        "conditioning_column": "observation.state",
        "target_order": [
            "L_xyz",
            "L_euler_sxyz",
            "L_gripper_open",
            "R_xyz",
            "R_euler_sxyz",
            "R_gripper_open",
        ],
        "raw_dtype": str(converted.dtype),
        "normalised_dtype": str(actual_normalised.dtype),
        "hashes": hashes,
        "clipping_rates_per_dimension": clipping_rates,
        "rgb_alignment": {
            "camera": "head_camera",
            "offset": 0,
            "full_sequence_scores_mae": full_offset_scores,
            "motion_subset_scores_mae": motion_offset_scores,
            "source_fps": source_fps,
            "output_fps": 24,
            "resampling": "none_index_preserving",
        },
        "effective_length": alignment.effective_length,
        "dropped_indices": alignment.dropped_video_indices,
        "history_frame_sha256": history.frame_sha256,
        "history_state_sha256": sha256_float32(history.states),
        "decoder": {
            "imageio_version": imageio.__version__,
            "ffmpeg_version": video_metadata.get("ffmpeg_version"),
            "codec": video_metadata.get("codec"),
            "pixel_format": video_metadata.get("pix_fmt"),
            "source_size": video_metadata.get("source_size"),
        },
    }


def run_validation(
    report: Dict[str, Any],
    fixture_dir: Path,
    bwm_root: Path,
) -> None:
    require(
        report,
        "bwm_root.exists",
        bwm_root.is_dir(),
        str(bwm_root),
    )
    require(
        report,
        "robotwin_fixture_dir.exists",
        fixture_dir.is_dir(),
        str(fixture_dir),
    )
    bwm_commit = git_output(bwm_root, "rev-parse", "HEAD")
    require(
        report,
        "bwm_commit.pinned",
        bwm_commit == PINNED_BWM_COMMIT,
        {"actual": bwm_commit, "expected": PINNED_BWM_COMMIT},
    )
    stat_path = bwm_root / "demo" / "stat.json"
    require(report, "stat.exists", stat_path.is_file(), str(stat_path))
    stat_hash = sha256_file(stat_path)
    require(
        report,
        "stat.sha256",
        stat_hash == STAT_SHA256,
        {"actual": stat_hash, "expected": STAT_SHA256},
    )
    stat = json.loads(stat_path.read_text(encoding="utf-8"))
    require(
        report,
        "stat.state_pose_present",
        "state_pose" in stat,
        sorted(stat),
    )
    p01 = np.asarray(stat["state_pose"]["p01"], dtype=np.float32)
    p99 = np.asarray(stat["state_pose"]["p99"], dtype=np.float32)
    require(
        report,
        "stat.state_pose_shape",
        p01.shape == (14,)
        and p99.shape == (14,)
        and np.all(np.isfinite(p01))
        and np.all(np.isfinite(p99))
        and np.all(p99 > p01),
        {"p01_shape": p01.shape, "p99_shape": p99.shape},
    )

    episode_reports = []
    for episode, specification in EPISODES.items():
        print(f"Validating official paired episode {episode}...", flush=True)
        episode_reports.append(
            validate_episode(
                report,
                episode,
                specification,
                fixture_dir,
                bwm_root,
                p01,
                p99,
            )
        )
    total_frames = sum(item["rows"] for item in episode_reports)
    total_quaternions = sum(item["quaternions"] for item in episode_reports)
    require(
        report,
        "golden.total_coverage",
        total_frames == EXPECTED_TOTAL_FRAMES
        and total_quaternions == EXPECTED_TOTAL_QUATERNIONS,
        {
            "frames": total_frames,
            "quaternions": total_quaternions,
            "expected_frames": EXPECTED_TOTAL_FRAMES,
            "expected_quaternions": EXPECTED_TOTAL_QUATERNIONS,
        },
    )
    report["episodes"] = episode_reports
    report["summary"] = {
        "episodes": len(episode_reports),
        "frames": total_frames,
        "quaternions": total_quaternions,
        "raw_float32_exact_all": True,
        "normalised_float32_exact_all": True,
        "rgb_state_offset": 0,
        "history_frames": 9,
        "first_prediction_policy": "tb_plus_1",
        "metadata_end_semantics": "inclusive",
        "length_policy": "joint_tail_floor_to_4n_plus_1",
        "source_fps": 30,
        "output_fps": 24,
        "resampling": "none_index_preserving",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin-fixture-dir", type=Path, required=True)
    parser.add_argument("--bwm-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "gate": "stage2_eef_conversion_alignment",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_pass": False,
        "checks": {},
        "provenance": {
            "bwm_commit": PINNED_BWM_COMMIT,
            "robotwin_dataset_revision": PINNED_ROBOTWIN_REVISION,
            "robotwin_source_commit": PINNED_ROBOTWIN_SOURCE_COMMIT,
            "robotwin_dataset_url": (
                "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/"
                "blob/main/dataset/adjust_bottle/aloha-agilex_clean_50.zip"
            ),
            "project_commit": git_output(REPOSITORY_ROOT, "rev-parse", "HEAD"),
            "project_branch": git_output(
                REPOSITORY_ROOT,
                "branch",
                "--show-current",
            ),
            "python": sys.version,
            "project_worktree_dirty": bool(
                git_output(REPOSITORY_ROOT, "status", "--porcelain")
            ),
            "implementation_files_sha256": {
                relative_path: sha256_file(REPOSITORY_ROOT / relative_path)
                for relative_path in IMPLEMENTATION_FILES
            },
            "numpy": np.__version__,
            "h5py": h5py.__version__,
            "pyarrow": pa.__version__,
        },
    }
    exit_code = 1
    try:
        run_validation(
            report,
            args.robotwin_fixture_dir.resolve(),
            args.bwm_root.resolve(),
        )
        report["overall_pass"] = all(
            item["passed"] for item in report["checks"].values()
        )
        if not report["overall_pass"]:
            raise GateFailure("Not every required check passed")
        exit_code = 0
    except Exception as error:
        report["overall_pass"] = False
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        print(f"Stage 2 gate FAILED: {type(error).__name__}: {error}", file=sys.stderr)
    finally:
        write_report(args.output.resolve(), report)
    if exit_code == 0:
        print(
            f"Stage 2 gate PASSED: {len(report['checks'])} required checks; "
            f"report={args.output.resolve()}",
            flush=True,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
