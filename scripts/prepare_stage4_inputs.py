#!/usr/bin/env python3
"""Prepare frozen Stage 4 inputs without starting custom BWM inference."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bwm_smoke.stage4 import prepare_stage4_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=REPOSITORY_ROOT / "configs/stage4_bwm.yaml",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    artifacts = protocol["artifacts"]
    result = prepare_stage4_inputs(
        stage3_root=Path(artifacts["stage3_root"]),
        stage4_root=Path(artifacts["stage4_root"]),
        stat_json=Path(artifacts["stat_json"]),
        protocol=protocol,
    )
    print(
        f"prepared references={len(result['references'])} "
        f"generation_runs={len(result['generation_plan'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
