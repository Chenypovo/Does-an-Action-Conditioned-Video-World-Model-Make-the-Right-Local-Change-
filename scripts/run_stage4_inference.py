#!/usr/bin/env python3
"""Run the frozen 15-output Stage 4 plan, one fresh profiled process per output."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import imageio.v2 as imageio
import numpy as np
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bwm_smoke.simulator_sidecar import sha256_file
from bwm_smoke.stage4 import array_sha256, write_new_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=REPOSITORY_ROOT / "configs/stage4_bwm.yaml"
    )
    parser.add_argument("--gate-report", type=Path, required=True)
    parser.add_argument(
        "--max-new-runs",
        type=int,
        default=0,
        help="Zero runs all remaining outputs; positive values bound this invocation.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def decoded_video_evidence(path: Path) -> dict:
    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
        metadata = dict(reader.get_meta_data())
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"Output video has no frames: {path}")
    shapes = {tuple(frame.shape) for frame in frames}
    if shapes != {(672, 896, 3)} or len(frames) != 141:
        raise ValueError(
            f"Expected 141 decoded 896x672 RGB frames, got {len(frames)} {shapes}"
        )
    return {
        "frame_count": len(frames),
        "shape": [672, 896, 3],
        "fps": float(metadata["fps"]),
        "decoded_frame_sha256": [array_sha256(frame) for frame in frames],
    }


def classify_failure(log_text: str, returncode: int) -> str:
    lower = log_text.lower()
    if "out of memory" in lower or "cuda oom" in lower:
        return "cuda_out_of_memory"
    if returncode < 0:
        return f"signal_{-returncode}"
    return "inference_error"


def main() -> int:
    args = parse_args()
    if args.max_new_runs < 0:
        raise ValueError("--max-new-runs must be non-negative")
    protocol = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage4_root = Path(protocol["artifacts"]["stage4_root"])
    frozen_path = stage4_root / "protocol" / "frozen_protocol.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    gate = json.loads(args.gate_report.read_text(encoding="utf-8"))
    if gate.get("overall_pass") is not True:
        raise RuntimeError("Stage 4 pre-inference gate did not pass")
    if gate["frozen_protocol_sha256"] != sha256_file(frozen_path):
        raise RuntimeError("Frozen protocol changed after the Stage 4 gate")

    plan_path = stage4_root / "generation_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    input_manifest = json.loads(
        (stage4_root / "input_manifest.json").read_text(encoding="utf-8")
    )
    if len(plan) != 15 or len({row["run_id"] for row in plan}) != 15:
        raise ValueError("Refusing to run a plan other than 15 unique outputs")
    references = {row["reference_id"]: row for row in input_manifest["references"]}
    bwm_root = Path(frozen["artifacts"]["bwm_root"])
    python = Path(frozen["artifacts"]["python"])
    runs_root = stage4_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    new_runs = 0

    for specification in plan:
        run_id = specification["run_id"]
        run_root = runs_root / run_id
        success_files = sorted(run_root.glob("attempt_*/success.json"))
        if success_files:
            if len(success_files) != 1:
                raise RuntimeError(f"Multiple successful attempts for {run_id}")
            success = json.loads(success_files[0].read_text(encoding="utf-8"))
            output = Path(success["output"]["path"])
            if not output.is_file() or sha256_file(output) != success["output"]["sha256"]:
                raise RuntimeError(f"Successful output evidence changed for {run_id}")
            print(f"skip verified success {run_id}", flush=True)
            continue
        if args.max_new_runs and new_runs >= args.max_new_runs:
            break

        previous_failures = sorted(run_root.glob("attempt_*/failure.json"))
        failure_classes = [
            json.loads(path.read_text(encoding="utf-8"))["failure_class"]
            for path in previous_failures
        ]
        if any(failure_classes.count(value) >= 2 for value in set(failure_classes)):
            raise RuntimeError(f"Repeated failure limit reached for {run_id}: {failure_classes}")

        attempt_number = len(list(run_root.glob("attempt_*"))) + 1 if run_root.exists() else 1
        attempt_root = run_root / f"attempt_{attempt_number:02d}"
        attempt_root.mkdir(parents=True, exist_ok=False)
        output_dir = attempt_root / "output"
        output_dir.mkdir()
        profile_path = attempt_root / "profile.json"
        log_path = attempt_root / "inference.log"
        reference = references[specification["reference_id"]]
        metadata_path = stage4_root / specification["input_metadata"]
        command = [
            str(python),
            str(REPOSITORY_ROOT / "scripts" / "profiled_python.py"),
            str(bwm_root / "scripts" / "infer.py"),
            "--config",
            "configs/infer/infer.yaml",
            "--model_paths",
            frozen["artifacts"]["model_root"],
            "--ckpt_path",
            frozen["artifacts"]["checkpoint"],
            "--dataset_base_path",
            str(stage4_root),
            "--dataset_metadata_path",
            str(metadata_path),
            "--action_stat_path",
            frozen["artifacts"]["stat_json"],
            "--output_path",
            str(output_dir),
            "--max_samples",
            "1",
            "--seed",
            str(specification["generation_seed"]),
        ]
        invocation = {
            "schema_version": "1.0.0",
            "run": specification,
            "attempt": attempt_number,
            "command": command,
            "working_directory": str(bwm_root),
            "profile_output": str(profile_path),
            "frozen_protocol_sha256": sha256_file(frozen_path),
            "gate_report_sha256": sha256_file(args.gate_report),
            "input_hashes": {
                "metadata": reference["metadata_sha256"],
                "conditioning": reference["conditioning_sha256"],
                "history_video": reference["history_video_sha256"],
                "reference_video": reference["reference_video_sha256"],
            },
            "provenance": frozen["provenance"],
        }
        write_new_json(attempt_root / "invocation.json", invocation)
        environment = os.environ.copy()
        environment["BWM_PROFILE_OUTPUT"] = str(profile_path)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        started_at = utc_now()
        started = monotonic()
        print(f"start {run_id} attempt={attempt_number} at={started_at}", flush=True)
        with log_path.open("xb") as log_stream:
            completed = subprocess.run(
                command,
                cwd=bwm_root,
                env=environment,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
            )
        ended_at = utc_now()
        wall_seconds = monotonic() - started
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if completed.returncode != 0:
            failure = {
                "schema_version": "1.0.0",
                "run": specification,
                "attempt": attempt_number,
                "started_at_utc": started_at,
                "ended_at_utc": ended_at,
                "wall_seconds": wall_seconds,
                "returncode": completed.returncode,
                "failure_class": classify_failure(log_text, completed.returncode),
                "log_path": str(log_path),
                "log_sha256": sha256_file(log_path),
                "log_tail": log_text[-8000:],
            }
            write_new_json(attempt_root / "failure.json", failure)
            print(
                f"failed {run_id} class={failure['failure_class']} returncode={completed.returncode}",
                file=sys.stderr,
            )
            return 1

        outputs = sorted(output_dir.glob("*.mp4"))
        if len(outputs) != 1 or not profile_path.is_file():
            raise RuntimeError(
                f"Expected one MP4 and one profile for {run_id}, got {outputs}"
            )
        output = outputs[0]
        decoded = decoded_video_evidence(output)
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        success = {
            "schema_version": "1.0.0",
            "status": "success",
            "run": specification,
            "attempt": attempt_number,
            "started_at_utc": started_at,
            "ended_at_utc": ended_at,
            "wall_seconds_external": wall_seconds,
            "command": command,
            "input_hashes": invocation["input_hashes"],
            "profile": profile,
            "output": {
                "path": str(output),
                "size_bytes": output.stat().st_size,
                "sha256": sha256_file(output),
                **decoded,
            },
            "log_path": str(log_path),
            "log_sha256": sha256_file(log_path),
        }
        write_new_json(attempt_root / "success.json", success)
        new_runs += 1
        print(
            f"success {run_id} wall={wall_seconds:.1f}s output={output}", flush=True
        )

    success_files = sorted(runs_root.glob("*/attempt_*/success.json"))
    if len(success_files) == 15:
        successes = [json.loads(path.read_text(encoding="utf-8")) for path in success_files]
        run_ids = {row["run"]["run_id"] for row in successes}
        if run_ids != {row["run_id"] for row in plan}:
            raise RuntimeError("15 success records do not match the frozen plan")
        execution_manifest = {
            "schema_version": "1.0.0",
            "status": "all_15_unique_bwm_outputs_complete",
            "frozen_protocol_sha256": sha256_file(frozen_path),
            "gate_report_sha256": sha256_file(args.gate_report),
            "runs": successes,
        }
        manifest_path = stage4_root / "execution_manifest.json"
        if not manifest_path.exists():
            write_new_json(manifest_path, execution_manifest)
        print(f"all 15 outputs complete manifest={manifest_path}")
    else:
        print(f"bounded invocation complete successes={len(success_files)}/15")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
