"""Stage 4 input, generation-plan, and artifact invariants.

This module never starts BWM itself.  It prepares the frozen nine-reference
inputs and a deterministic 9-base plus 6-extra generation plan before any
custom BWM output can exist.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .conversion import ConversionContract, normalise_eef14_from_state_stats
from .simulator_sidecar import sha256_file
from .stage3_reference import load_reference_window


BRANCHES = ("A", "A_prime", "A0")
TARGET_ACTOR_KEYS = {
    "adjust_bottle": "bottle",
    "stack_blocks_two": "red_block",
    "move_can_pot": "can",
}


@dataclass(frozen=True)
class GenerationSpec:
    run_id: str
    reference_id: str
    state_id: str
    task: str
    branch: str
    simulator_seed: int
    generation_seed: int
    set_kind: str
    input_metadata: str


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_new_json(path: Path, value: Any) -> None:
    """Publish JSON without overwriting prior evidence."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_bytes(value)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    return sha256(array.view(np.uint8)).hexdigest()


def load_state_pose_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    stat = json.loads(Path(path).read_text(encoding="utf-8"))
    entry = stat.get("state_pose")
    if not isinstance(entry, Mapping):
        raise KeyError("stat.json is missing state_pose")
    p01 = np.asarray(entry.get("p01"), dtype=np.float32)
    p99 = np.asarray(entry.get("p99"), dtype=np.float32)
    if p01.shape not in {(14,), (26,)} or p99.shape != p01.shape:
        raise ValueError(f"Unexpected state_pose p01/p99 shapes: {p01.shape}, {p99.shape}")
    return p01, p99


def build_generation_plan(
    manifest: Mapping[str, Any], protocol: Mapping[str, Any]
) -> tuple[GenerationSpec, ...]:
    references = list(manifest.get("references", []))
    if len(references) != 9 or int(manifest.get("reference_count", -1)) != 9:
        raise ValueError("Stage 4 requires exactly nine Stage 3 references")
    pairs = {(str(row["task"]), str(row["branch"])) for row in references}
    expected = {(task, branch) for task in TARGET_ACTOR_KEYS for branch in BRANCHES}
    if pairs != expected:
        raise ValueError(f"Unexpected task/branch references: {sorted(pairs)}")

    selection = protocol["selection"]
    base_seed = int(selection["base_generation_seed"])
    matched_state = str(selection["matched_state_id"])
    matched_seeds = tuple(int(seed) for seed in selection["matched_generation_seeds"])
    if len(matched_seeds) != 3 or len(set(matched_seeds)) != 3:
        raise ValueError("matched_generation_seeds must contain three unique values")
    if base_seed not in matched_seeds:
        raise ValueError("The base generation seed must be one matched seed")
    if sum(str(row["state_id"]) == matched_state for row in references) != 3:
        raise ValueError("matched_state_id must identify exactly three branch references")

    rows: list[GenerationSpec] = []
    for reference in references:
        state_id = str(reference["state_id"])
        branch = str(reference["branch"])
        reference_id = str(reference["reference_id"])
        metadata = f"inputs/metadata/{reference_id}.json"
        rows.append(
            GenerationSpec(
                run_id=f"{reference_id}__gseed_{base_seed:010d}",
                reference_id=reference_id,
                state_id=state_id,
                task=str(reference["task"]),
                branch=branch,
                simulator_seed=int(reference["seed"]),
                generation_seed=base_seed,
                set_kind="base",
                input_metadata=metadata,
            )
        )
    for reference in references:
        if str(reference["state_id"]) != matched_state:
            continue
        for seed in matched_seeds:
            if seed == base_seed:
                continue
            reference_id = str(reference["reference_id"])
            rows.append(
                GenerationSpec(
                    run_id=f"{reference_id}__gseed_{seed:010d}",
                    reference_id=reference_id,
                    state_id=str(reference["state_id"]),
                    task=str(reference["task"]),
                    branch=str(reference["branch"]),
                    simulator_seed=int(reference["seed"]),
                    generation_seed=seed,
                    set_kind="matched_seed_extra",
                    input_metadata=f"inputs/metadata/{reference_id}.json",
                )
            )
    if len(rows) != 15 or len({row.run_id for row in rows}) != 15:
        raise ValueError("Generation plan must contain exactly 15 unique runs")
    if sum(row.set_kind == "base" for row in rows) != 9:
        raise ValueError("Generation plan must contain nine base runs")
    if sum(row.set_kind == "matched_seed_extra" for row in rows) != 6:
        raise ValueError("Generation plan must contain six matched-seed extras")
    return tuple(rows)


def generation_plan_json(rows: Sequence[GenerationSpec]) -> list[dict[str, Any]]:
    return [asdict(row) for row in rows]


def _write_video_new(path: Path, frames: np.ndarray, *, fps: int) -> None:
    import imageio.v2 as imageio

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(
        path,
        np.asarray(frames, dtype=np.uint8),
        fps=int(fps),
        codec="libx264",
        quality=5,
        macro_block_size=None,
        ffmpeg_log_level="error",
    )


def _decoded_video_evidence(path: Path) -> Mapping[str, Any]:
    import imageio.v2 as imageio

    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
        metadata = reader.get_meta_data()
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"Encoded video has no frames: {path}")
    return {
        "frame_count": len(frames),
        "fps": float(metadata.get("fps")),
        "decoded_frame_sha256": [array_sha256(frame) for frame in frames],
        "shape": list(frames[0].shape),
    }


def _write_eef14_parquet_new(path: Path, eef14: np.ndarray) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    array = np.asarray(eef14, dtype=np.float32)
    if array.shape != (141, 14) or not np.all(np.isfinite(array)):
        raise ValueError(f"Expected finite float32 EEF14 (141,14), got {array.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    column = pa.array(array.tolist(), type=pa.list_(pa.float32(), 14))
    pq.write_table(pa.table({"observation.state": column}), path)


def prepare_stage4_inputs(
    *,
    stage3_root: Path,
    stage4_root: Path,
    stat_json: Path,
    protocol: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Create immutable Stage 4 inputs from the frozen Stage 3 references."""

    stage3_root = Path(stage3_root)
    stage4_root = Path(stage4_root)
    if stage4_root.exists() and any(stage4_root.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty Stage 4 root: {stage4_root}")
    stage4_root.mkdir(parents=True, exist_ok=True)
    manifest_path = stage3_root / "stage3_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan = build_generation_plan(manifest, protocol)
    p01, p99 = load_state_pose_stats(stat_json)
    evidence_rows: list[dict[str, Any]] = []
    state_history_paths: dict[str, Path] = {}

    for episode_index, reference in enumerate(manifest["references"]):
        reference_id = str(reference["reference_id"])
        state_id = str(reference["state_id"])
        branch = str(reference["branch"])
        task = str(reference["task"])
        source_root = stage3_root / "references" / state_id / branch
        window = load_reference_window(
            source_root,
            tb_global=int(reference["tb_global"]),
            te_global=int(reference["te_global"]),
            contract=ConversionContract(),
        )
        if array_sha256(window.eef14) != reference["normalisation"]["raw_eef14_sha256"]:
            raise ValueError(f"Raw EEF14 hash mismatch for {reference_id}")
        normalised, clipped, rates = normalise_eef14_from_state_stats(window.eef14, p01, p99)
        if array_sha256(normalised) != reference["normalisation"]["normalized_eef14_sha256"]:
            raise ValueError(f"Normalised EEF14 hash mismatch for {reference_id}")

        history_path = stage4_root / "inputs" / "histories" / f"{state_id}.mp4"
        if state_id not in state_history_paths:
            _write_video_new(history_path, window.rgb[:9], fps=30)
            state_history_paths[state_id] = history_path
        elif state_history_paths[state_id] != history_path:
            raise AssertionError("State history path changed")

        conditioning_path = (
            stage4_root / "inputs" / "conditioning" / f"{reference_id}.parquet"
        )
        _write_eef14_parquet_new(conditioning_path, window.eef14)
        reference_video = (
            stage4_root / "inputs" / "references" / f"{reference_id}.mp4"
        )
        _write_video_new(reference_video, window.rgb, fps=30)

        metadata_path = stage4_root / "inputs" / "metadata" / f"{reference_id}.json"
        metadata = [
            {
                "episode_index": episode_index,
                "length": 141,
                "start_frame": 0,
                "end_frame": 140,
                "video": str(history_path.relative_to(stage4_root)),
                "action": str(conditioning_path.relative_to(stage4_root)),
            }
        ]
        write_new_json(metadata_path, metadata)
        source_metadata = json.loads((source_root / "metadata.json").read_text(encoding="utf-8"))
        target_key = TARGET_ACTOR_KEYS[task]
        target_actor_ids = list(source_metadata["related_actor_ids"][target_key])
        if not target_actor_ids:
            raise ValueError(f"No target actor IDs for {reference_id}")
        evidence_rows.append(
            {
                "reference_id": reference_id,
                "state_id": state_id,
                "task": task,
                "branch": branch,
                "simulator_seed": int(reference["seed"]),
                "target_actor_key": target_key,
                "target_actor_ids": target_actor_ids,
                "source_reference_root": str(source_root),
                "source_sidecar_sha256": sha256_file(source_root / "sidecar.hdf5"),
                "history_video": str(history_path.relative_to(stage4_root)),
                "history_video_sha256": sha256_file(history_path),
                "conditioning": str(conditioning_path.relative_to(stage4_root)),
                "conditioning_sha256": sha256_file(conditioning_path),
                "conditioning_raw_eef14_sha256": array_sha256(window.eef14),
                "conditioning_normalised_eef14_sha256": array_sha256(normalised),
                "normalisation_clipped_values": int(np.count_nonzero(clipped)),
                "normalisation_clipping_rate_per_dimension": rates.tolist(),
                "reference_video": str(reference_video.relative_to(stage4_root)),
                "reference_video_sha256": sha256_file(reference_video),
                "metadata": str(metadata_path.relative_to(stage4_root)),
                "metadata_sha256": sha256_file(metadata_path),
                "history_raw_rgb_sha256": list(window.history_rgb_sha256),
                "tb_local": window.tb_local,
                "te_local": window.te_local,
                "effective_frames": len(window.rgb),
            }
        )

    history_evidence = {
        state_id: _decoded_video_evidence(path)
        for state_id, path in sorted(state_history_paths.items())
    }
    if any(row["frame_count"] != 9 for row in history_evidence.values()):
        raise ValueError("Every encoded history input must contain exactly nine frames")
    result = {
        "schema_version": "1.0.0",
        "status": "stage4_inputs_prepared_no_custom_bwm_output_viewed",
        "stage3_manifest": str(manifest_path),
        "stage3_manifest_sha256": sha256_file(manifest_path),
        "stat_json": str(stat_json),
        "stat_json_sha256": sha256_file(stat_json),
        "references": evidence_rows,
        "histories": history_evidence,
        "generation_plan": generation_plan_json(plan),
    }
    write_new_json(stage4_root / "input_manifest.json", result)
    write_new_json(stage4_root / "generation_plan.json", generation_plan_json(plan))
    return result
