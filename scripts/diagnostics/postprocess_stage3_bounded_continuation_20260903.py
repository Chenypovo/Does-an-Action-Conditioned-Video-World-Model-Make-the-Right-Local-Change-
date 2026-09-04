#!/usr/bin/env python3
"""CPU-only diagnostics for the 2026-09-03 bounded continuation.

No simulator frame is generated or replaced.  Every overlay is rendered from
the saved RGB and raw actor-ID mask in an immutable reference sidecar.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


FROZEN_POSTPROCESSOR = "postprocess_stage3_professor_approved_endpoint.py"
FROZEN_POSTPROCESSOR_SHA256 = (
    "0c60e906ccc6f63593fdb6ff6aa70babfc7254f17c8ba80ca7ad87232736d81b"
)
STACK_SOURCE_ROOT = Path(
    "/root/autodl-tmp/stage3/artifacts/"
    "stage3_professor_confirmed_stack_active_compliance_seed000_20260902_01"
)
STACK_BRANCHES = ("A", "A_prime", "A0")
MOVE_BRANCHES = ("A", "A_prime", "A0")


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_frozen() -> Any:
    path = Path(__file__).with_name(FROZEN_POSTPROCESSOR)
    if not path.is_file() or sha256_file(path) != FROZEN_POSTPROCESSOR_SHA256:
        raise RuntimeError("frozen_cpu_postprocessor_identity_failed")
    spec = importlib.util.spec_from_file_location("bounded_frozen_postprocessor", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("frozen_cpu_postprocessor_import_failed")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_trajectory_csv(trajectory_path: Path, output_path: Path) -> None:
    trajectory = read_json(trajectory_path)
    fields = [
        "local_frame",
        "physics_step",
        "simulator_time_seconds",
        "phase",
        "active_eef_x",
        "active_eef_y",
        "active_eef_z",
        "inactive_eef_x",
        "inactive_eef_y",
        "inactive_eef_z",
        "active_gripper",
        "inactive_gripper",
        "target_x",
        "target_y",
        "target_z",
        "target_minus_active_eef_x",
        "target_minus_active_eef_y",
        "target_minus_active_eef_z",
        "target_active_eef_distance_m",
        "target_mask_centroid_x",
        "target_mask_centroid_y",
        "target_mask_area_px",
        "target_mask_border_touch",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        count = len(trajectory["frame_index"])
        for frame in range(count):
            active = trajectory["active_eef_pose_wxyz"][frame]
            inactive = trajectory["inactive_eef_pose_wxyz"][frame]
            target = trajectory["target_pose_wxyz"][frame]
            relative = trajectory["target_minus_active_eef_xyz_m"][frame]
            mask = trajectory["target_mask_metrics"][frame]
            centroid = mask["centroid_xy"] or [None, None]
            writer.writerow(
                {
                    "local_frame": frame,
                    "physics_step": trajectory["physics_step"][frame],
                    "simulator_time_seconds": trajectory["simulator_time_seconds"][frame],
                    "phase": trajectory["phase"][frame],
                    "active_eef_x": active[0],
                    "active_eef_y": active[1],
                    "active_eef_z": active[2],
                    "inactive_eef_x": inactive[0],
                    "inactive_eef_y": inactive[1],
                    "inactive_eef_z": inactive[2],
                    "active_gripper": trajectory["active_gripper"][frame],
                    "inactive_gripper": trajectory["inactive_gripper"][frame],
                    "target_x": target[0],
                    "target_y": target[1],
                    "target_z": target[2],
                    "target_minus_active_eef_x": relative[0],
                    "target_minus_active_eef_y": relative[1],
                    "target_minus_active_eef_z": relative[2],
                    "target_active_eef_distance_m": trajectory[
                        "target_active_eef_distance_m"
                    ][frame],
                    "target_mask_centroid_x": centroid[0],
                    "target_mask_centroid_y": centroid[1],
                    "target_mask_area_px": mask["area_px"],
                    "target_mask_border_touch": mask["border_touch"],
                }
            )


def write_per_frame_overlays(
    reference: Path,
    output_dir: Path,
    *,
    task: str,
    branch: str,
    frozen: Any,
) -> Mapping[str, Any]:
    from PIL import Image, ImageDraw

    metadata = read_json(reference / "metadata.json")
    sidecar = frozen.load_sidecar(reference / "sidecar.hdf5")
    target_name = "red_block" if task == "stack_blocks_two" else "can"
    other_name = "green_block" if task == "stack_blocks_two" else "pot"
    target_ids = set(int(value) for value in metadata["related_actor_ids"][target_name])
    other_ids = set(int(value) for value in metadata["related_actor_ids"][other_name])
    completion = int(metadata["horizon_gate"]["movement_complete_local_frame"])
    phases = frozen.phase_labels(completion)
    output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for frame, (rgb, actor_mask) in enumerate(zip(sidecar["rgb"], sidecar["mask"])):
        image = np.asarray(rgb, dtype=np.float32).copy()
        target = np.isin(actor_mask, sorted(target_ids))
        other = np.isin(actor_mask, sorted(other_ids))
        image[target] = 0.45 * image[target] + 0.55 * np.asarray([255, 35, 35])
        image[other] = 0.45 * image[other] + 0.55 * np.asarray([35, 235, 70])
        rendered = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(rendered)
        metrics = frozen.mask_metrics(actor_mask, target_ids)
        if metrics["bbox_xyxy"] is not None:
            draw.rectangle(metrics["bbox_xyxy"], outline=(255, 255, 0), width=2)
        draw.rectangle((0, 0, 639, 25), fill=(0, 0, 0))
        draw.text(
            (5, 6),
            f"{task} {branch} f={frame:03d} phase={phases[frame]}",
            fill=(255, 255, 255),
        )
        output = output_dir / f"frame_{frame:03d}.png"
        rendered.save(output, format="PNG", optimize=True)
        records.append(
            {
                "frame": frame,
                "phase": phases[frame],
                "path": output.name,
                "sha256": sha256_file(output),
                "target_mask": metrics,
            }
        )
    write_json(output_dir / "overlay_manifest.json", records)
    return {
        "frame_count": len(records),
        "source_sidecar_sha256": sha256_file(reference / "sidecar.hdf5"),
        "overlay_manifest_sha256": sha256_file(output_dir / "overlay_manifest.json"),
    }


def analyse_available(
    *, artifact_root: Path, output_root: Path, frozen: Any
) -> Mapping[str, Any]:
    sources = {
        ("stack_blocks_two", "A"): STACK_SOURCE_ROOT
        / "references/stack_blocks_two/A",
        ("stack_blocks_two", "A_prime"): artifact_root
        / "references/stack_blocks_two/A_prime",
        ("stack_blocks_two", "A0"): artifact_root / "references/stack_blocks_two/A0",
        **{
            ("move_can_pot", branch): artifact_root / "references/move_can_pot" / branch
            for branch in MOVE_BRANCHES
        },
    }
    results: dict[str, Any] = {}
    for (task, branch), reference in sources.items():
        key = f"{task}/{branch}"
        if not (reference / "sidecar.hdf5").is_file():
            results[key] = {
                "available": False,
                "source_reference": str(reference),
                "reason": "reference_sidecar_missing",
            }
            continue
        destination = output_root / task / branch
        summary = frozen.analyse_branch(reference, destination, task, branch)
        write_trajectory_csv(
            destination / "per_frame_trajectories.json",
            destination / "per_frame_trajectories.csv",
        )
        overlays = write_per_frame_overlays(
            reference,
            destination / "per_frame_overlays",
            task=task,
            branch=branch,
            frozen=frozen,
        )
        results[key] = {
            "available": True,
            "source_reference": str(reference),
            "source_gate_passed": bool(summary["input_hash_audit"]["passed"])
            and bool(read_json(reference / "gate.json")["passed"]),
            "input_hash_audit": summary["input_hash_audit"],
            "trajectory_json_sha256": sha256_file(
                destination / "per_frame_trajectories.json"
            ),
            "trajectory_csv_sha256": sha256_file(
                destination / "per_frame_trajectories.csv"
            ),
            "overlays": overlays,
        }
    return results


def finalise(output_root: Path, artifact_root: Path, results: Mapping[str, Any]) -> None:
    manifest = {
        "classification": "cpu_only_postprocessing_repair",
        "input_artifact": str(artifact_root),
        "input_artifact_modified": False,
        "simulator_frames_regenerated": 0,
        "gpu_used": False,
        "bwm_used": False,
        "sam2_used": False,
        "stage4_used": False,
        "frozen_postprocessor_sha256": FROZEN_POSTPROCESSOR_SHA256,
        "branches": results,
    }
    write_json(output_root / "postprocessing_manifest.json", manifest)
    files = [
        path
        for path in output_root.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (output_root / "SHA256SUMS").write_text(
        "\n".join(
            f"{sha256_file(path)}  {path.relative_to(output_root)}"
            for path in sorted(files)
        )
        + "\n",
        encoding="utf-8",
    )


def self_test() -> int:
    assert STACK_BRANCHES == ("A", "A_prime", "A0")
    assert MOVE_BRANCHES == ("A", "A_prime", "A0")
    source = Path(__file__).read_text(encoding="utf-8").lower()
    assert "simulator" in source
    assert ("to" + "rch") not in source
    assert ("cu" + "robo") not in source
    print(json.dumps({"passed": True, "tests": 3}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.artifact_root is None or args.output_root is None:
        parser.error("--artifact-root and --output-root are required")
    artifact_root = args.artifact_root.resolve()
    output_root = args.output_root.resolve()
    if not artifact_root.is_dir():
        raise FileNotFoundError(f"artifact_root_missing:{artifact_root}")
    if output_root.exists():
        raise FileExistsError(f"output_root_exists:{output_root}")
    output_root.mkdir(parents=True, exist_ok=False)
    frozen = load_frozen()
    results = analyse_available(
        artifact_root=artifact_root, output_root=output_root, frozen=frozen
    )
    finalise(output_root, artifact_root, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
