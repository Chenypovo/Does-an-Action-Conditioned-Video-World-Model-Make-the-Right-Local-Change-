#!/usr/bin/env python3
"""Run one frozen Stage 3 RoboTwin process; never invokes BWM."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bwm_smoke.robotwin_sidecar_adapter import GRIPPER_HOLD_MODES  # noqa: E402
from bwm_smoke.stage3_execution import (  # noqa: E402
    BRANCHES,
    TASKS,
    execute_one,
    frozen_candidate_specs,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--robotwin-root",
        type=Path,
        default=Path("/root/autodl-tmp/stage3/upstreams/RoboTwin"),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    listing = subparsers.add_parser("list-candidates")
    listing.add_argument("--task", choices=TASKS)

    run = subparsers.add_parser("run-one")
    run.add_argument("--task", required=True, choices=TASKS)
    run.add_argument("--seed", required=True, type=int)
    run.add_argument("--branch", choices=BRANCHES, default="A")
    run.add_argument("--candidate-id")
    run.add_argument("--common-prefix-only", action="store_true")
    run.add_argument("--approach-probe-only", action="store_true")
    run.add_argument("--approach-probe-dir", type=Path)
    run.add_argument("--canonical-prefix-dir", type=Path)
    run.add_argument("--shared-command-source-dir", type=Path)
    run.add_argument("--output-dir", required=True, type=Path)
    run.add_argument("--gripper-hold-mode", choices=GRIPPER_HOLD_MODES)
    return parser


def main() -> int:
    args = _parser().parse_args()
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "stage3_simulator.yaml").read_text(encoding="utf-8")
    )
    if args.command == "list-candidates":
        tasks = [args.task] if args.task else list(TASKS)
        payload = {
            task: [
                {
                    "candidate_id": spec.candidate_id,
                    "variable": spec.variable,
                    "A": spec.a_value,
                    "A_prime": spec.a_prime_value,
                }
                for spec in frozen_candidate_specs(config, task)
            ]
            for task in tasks
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    candidates = {
        spec.candidate_id: spec for spec in frozen_candidate_specs(config, args.task)
    }
    candidate = None
    if not args.common_prefix_only and not args.approach_probe_only:
        if args.candidate_id not in candidates:
            raise SystemExit(
                f"--candidate-id must be one of {sorted(candidates)} for {args.task}"
            )
        candidate = candidates[args.candidate_id]
    previous_cwd = Path.cwd()
    os.chdir(args.robotwin_root)
    try:
        result = execute_one(
            robotwin_root=args.robotwin_root,
            project_root=PROJECT_ROOT,
            output_dir=args.output_dir,
            task_name=args.task,
            seed=args.seed,
            branch=args.branch,
            candidate=candidate,
            common_prefix_only=args.common_prefix_only,
            approach_probe_only=args.approach_probe_only,
            approach_probe_dir=args.approach_probe_dir,
            canonical_prefix_dir=args.canonical_prefix_dir,
            shared_command_source_dir=args.shared_command_source_dir,
            gripper_hold_mode=args.gripper_hold_mode,
        )
    finally:
        os.chdir(previous_cwd)
    result_path = args.output_dir / "run_result.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
