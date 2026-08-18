#!/usr/bin/env python3
"""Validate and package the completed Stage 4 smoke-test evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bwm_smoke.simulator_sidecar import sha256_file  # noqa: E402
from bwm_smoke.stage4 import write_new_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=REPOSITORY_ROOT / "configs/stage4_bwm.yaml"
    )
    parser.add_argument("--reproduction-report", type=Path, required=True)
    return parser.parse_args()


def write_new_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments], text=True
    ).strip()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage4_root = Path(config["artifacts"]["stage4_root"])
    final_root = stage4_root / "final_attempt_03"
    final_root.mkdir(parents=True, exist_ok=False)
    frozen_path = stage4_root / "protocol/frozen_protocol.json"
    gate_path = stage4_root / "protocol/stage4_pre_inference_gate.json"
    input_path = stage4_root / "input_manifest.json"
    plan_path = stage4_root / "generation_plan.json"
    execution_path = stage4_root / "execution_manifest.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    reproduction = json.loads(args.reproduction_report.read_text(encoding="utf-8"))

    metric_successes = sorted((stage4_root / "metrics").glob("attempt_*/success.json"))
    if len(metric_successes) != 1:
        raise RuntimeError(f"Expected one successful metric attempt, got {metric_successes}")
    metric_success_path = metric_successes[0]
    metric_success = json.loads(metric_success_path.read_text(encoding="utf-8"))
    metrics_path = Path(metric_success["metrics_report"])
    tracks_path = Path(metric_success["centroid_tracks"])
    if sha256_file(metrics_path) != metric_success["metrics_report_sha256"]:
        raise RuntimeError("Metrics report hash mismatch")
    if sha256_file(tracks_path) != metric_success["centroid_tracks_sha256"]:
        raise RuntimeError("Centroid-track hash mismatch")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    tracks = json.loads(tracks_path.read_text(encoding="utf-8"))

    runs = execution.get("runs", [])
    if execution.get("status") != "all_15_unique_bwm_outputs_complete":
        raise RuntimeError("Execution manifest status is incomplete")
    if len(runs) != 15 or len({row["run"]["run_id"] for row in runs}) != 15:
        raise RuntimeError("Execution manifest does not contain 15 unique runs")
    if len(plan) != 15 or {row["run_id"] for row in plan} != {
        row["run"]["run_id"] for row in runs
    }:
        raise RuntimeError("Frozen plan and completed run IDs differ")
    if sum(row["set_kind"] == "base" for row in plan) != 9:
        raise RuntimeError("Expected nine base outputs")
    if sum(row["set_kind"] == "matched_seed_extra" for row in plan) != 6:
        raise RuntimeError("Expected six matched-seed extras")
    if len(tracks.get("runs", {})) != 15 or any(
        not row["complete"] for row in tracks["runs"].values()
    ):
        raise RuntimeError("Expected 15 complete generated tracks")
    if gate.get("overall_pass") is not True:
        raise RuntimeError("Stage 4 gate did not pass")
    if gate["frozen_protocol_sha256"] != sha256_file(frozen_path):
        raise RuntimeError("Frozen protocol changed after the gate")
    if reproduction.get("overall_pass") is not True:
        raise RuntimeError("Fresh-baseline reproduction checks did not pass")

    output_rows = []
    for row in sorted(runs, key=lambda value: value["run"]["run_id"]):
        output = Path(row["output"]["path"])
        if not output.is_file() or sha256_file(output) != row["output"]["sha256"]:
            raise RuntimeError(f"Output hash mismatch: {output}")
        output_rows.append(
            {
                "run": row["run"],
                "attempt": row["attempt"],
                "wall_seconds_external": row["wall_seconds_external"],
                "runtime_seconds_profiled": row["profile"]["runtime_seconds"],
                "peak_memory_allocated_gib": row["profile"]["peak_memory_allocated_gib"],
                "peak_memory_reserved_gib": row["profile"]["peak_memory_reserved_gib"],
                "output": row["output"],
                "input_hashes": row["input_hashes"],
                "log_sha256": row["log_sha256"],
            }
        )

    runtime = [row["runtime_seconds_profiled"] for row in output_rows]
    wall = [row["wall_seconds_external"] for row in output_rows]
    allocated = [row["peak_memory_allocated_gib"] for row in output_rows]
    reserved = [row["peak_memory_reserved_gib"] for row in output_rows]
    runtime_summary = {
        "profiled_seconds_min": min(runtime),
        "profiled_seconds_median": statistics.median(runtime),
        "profiled_seconds_max": max(runtime),
        "external_wall_seconds_min": min(wall),
        "external_wall_seconds_median": statistics.median(wall),
        "external_wall_seconds_max": max(wall),
        "external_wall_seconds_total": sum(wall),
        "peak_allocated_gib_max": max(allocated),
        "peak_reserved_gib_max": max(reserved),
    }

    base_seed = int(frozen["selection"]["base_generation_seed"])
    base_actions = [
        row for row in metrics["action_effect"] if row["generation_seed"] == base_seed
    ]
    base_pairs = [
        row
        for row in metrics["pairwise_non_local_preservation"]
        if row["generation_seed"] == base_seed
    ]
    base_common = [
        row
        for row in metrics["common_drift_preservation"]
        if row["generation_seed"] == base_seed
    ]
    base_noops = [row for row in metrics["no_op"] if row["generation_seed"] == base_seed]
    metric_summary = {
        "base_action_effect_error_by_state": {
            row["state_id"]: row["action_effect_error"] for row in base_actions
        },
        "base_action_insensitive_null_error_by_state": {
            row["state_id"]: row["action_insensitive_null_error"] for row in base_actions
        },
        "base_action_effect_median_error": float(
            np.median([row["action_effect_error"] for row in base_actions])
        ),
        "base_direction_agreement_evaluable": sum(
            row["direction_agreement"] is not None for row in base_actions
        ),
        "base_direction_agreement_true": sum(
            row["direction_agreement"] is True for row in base_actions
        ),
        "base_pairwise_corrected_median_of_state_medians": float(
            np.median([row["median_corrected_pairwise_distance"] for row in base_pairs])
        ),
        "base_common_drift_corrected_median_of_branch_medians": float(
            np.median([row["median_corrected_common_drift"] for row in base_common])
        ),
        "base_A0_within_stationary_threshold": sum(
            row["within_stationary_threshold"] for row in base_noops
        ),
        "base_A0_evaluated": len(base_noops),
        "three_seed_state_id": metrics["three_seed"]["state_id"],
        "three_seed_r_seed": metrics["three_seed"]["r_seed"],
    }

    protocol_failures = set()
    for path in (stage4_root / "protocol").glob("*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") == "failed" or value.get("overall_pass") is False:
            protocol_failures.add(path)
    for path in (stage4_root / "protocol").glob("*.log"):
        if "failed" in path.name or "invalid" in path.name:
            protocol_failures.add(path)
            return_code = path.with_suffix(".rc")
            if return_code.is_file():
                protocol_failures.add(return_code)
    failure_paths = sorted(
        protocol_failures
        | set((stage4_root / "runs").glob("*/attempt_*/failure.json"))
        | set((stage4_root / "metrics").glob("attempt_*/failure.json"))
    )
    failures = [
        {"path": str(path), "sha256": sha256_file(path)} for path in failure_paths
    ]
    inference_failure_count = len(
        list((stage4_root / "runs").glob("*/attempt_*/failure.json"))
    )

    status_lines = git("status", "--short").splitlines()
    code_paths = []
    for line in status_lines:
        relative = line[3:]
        path = REPOSITORY_ROOT / relative
        if path.is_file():
            code_paths.append(
                {"path": relative, "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            )

    summary_path = final_root / "short_results_summary.md"
    state_errors = ", ".join(
        f"{row['state_id']}={row['action_effect_error']:.4f}"
        for row in sorted(base_actions, key=lambda value: value["state_id"])
    )
    summary = f"""# Stage 4 smoke-test results

Exactly 15 unique custom BWM outputs were generated from realised absolute EEF state trajectory conditioning: nine base-seed outputs and six matched-seed extras. All outputs completed on their first attempt, and all 15 frozen-SAM2 centroid tracks were complete.

Across the three base-seed states, the median normalised action-effect error was {metric_summary['base_action_effect_median_error']:.4f} ({state_errors}). Direction agreed with the simulator reference in {metric_summary['base_direction_agreement_true']} of {metric_summary['base_direction_agreement_evaluable']} evaluable states. The A0 terminal target displacement remained within the frozen stationary threshold in {metric_summary['base_A0_within_stationary_threshold']} of {metric_summary['base_A0_evaluated']} base-seed states. For the preregistered matched state `{metric_summary['three_seed_state_id']}`, the three-seed ratio was {metric_summary['three_seed_r_seed']:.4f}.

The median provisional simulator-corrected pairwise non-local distance across the three base pairs was {metric_summary['base_pairwise_corrected_median_of_state_medians']:.6f}; the median per-branch common-drift value was {metric_summary['base_common_drift_corrected_median_of_branch_medians']:.6f}. These preservation results use the pre-output repository primitive (normalised RGB masked mean absolute distance), preserve negative corrections, and are reported separately. They are descriptive provisional smoke-test measures, not final temporal LPIPS results, and no post-output acceptance threshold was introduced.

Median profiled runtime was {runtime_summary['profiled_seconds_median']:.2f} seconds per output (maximum {runtime_summary['profiled_seconds_max']:.2f} seconds). Maximum PyTorch peak allocated and reserved GPU memory were {runtime_summary['peak_allocated_gib_max']:.2f} GiB and {runtime_summary['peak_reserved_gib_max']:.2f} GiB, respectively, on the NVIDIA H800 PCIe. These three accepted simulator states support only provisional findings; they do not constitute the full evaluation.
"""
    write_new_text(summary_path, summary)

    artifact_paths = {
        "frozen_protocol": frozen_path,
        "stage2_gate_rerun": stage4_root / "protocol/stage2_gate_rerun.json",
        "stage4_pre_inference_gate": gate_path,
        "input_manifest": input_path,
        "generation_plan": plan_path,
        "execution_manifest": execution_path,
        "metrics_report": metrics_path,
        "centroid_tracks": tracks_path,
        "metric_success": metric_success_path,
        "reproduction_report": args.reproduction_report,
        "short_results_summary": summary_path,
    }
    final_manifest = {
        "schema_version": "1.0.0",
        "status": "stage4_smoke_test_complete_waiting_commit_push_approval",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "accepted_states": 3,
            "simulator_references": 9,
            "unique_bwm_outputs": 15,
            "base_outputs": 9,
            "matched_seed_extras": 6,
            "wan22_run": False,
            "full_evaluation_run": False,
            "bootstrap_run": False,
        },
        "provenance": frozen["provenance"],
        "selection": frozen["selection"],
        "artifacts": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in artifact_paths.items()
        },
        "outputs": output_rows,
        "runtime_and_memory_summary": runtime_summary,
        "provisional_metric_summary": metric_summary,
        "tracking": {
            "method": frozen["tracking"]["generated_video_method"],
            "complete_tracks": 15,
            "failed_tracks": 0,
        },
        "failure_evidence": {
            "inference_failures": inference_failure_count,
            "preserved_records": failures,
            "expected_post_run_gate_revalidation_failure": {
                "path": reproduction["gate_revalidation"]["fresh_post_run_revalidation_path"],
                "sha256": reproduction["gate_revalidation"]["fresh_post_run_revalidation_sha256"],
                "only_failed_check": reproduction["gate_revalidation"]["expected_nonrepeatable_check"],
                "classification": "expected_once_outputs_exist",
            },
        },
        "reproduction": reproduction,
        "uncommitted_code": {
            "repository_head": git("rev-parse", "HEAD"),
            "git_status_short": status_lines,
            "files": code_paths,
            "clean_checkout_after_commit": "pending_user_approval_for_commit",
        },
    }
    manifest_path = final_root / "stage4_final_manifest.json"
    write_new_json(manifest_path, final_manifest)
    print(f"packaged manifest={manifest_path} sha256={sha256_file(manifest_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
