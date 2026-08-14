#!/usr/bin/env python3
"""Capture a privacy-safe readiness report for the official BWM CUDA demo."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, Optional


REQUIRED_PYTHON = (3, 10, 20)
MINIMUM_DISK_BYTES = 150 * 1024**3
TARGET_MEMORY_BYTES = 120 * 1024**3
PACKAGE_REQUIREMENTS = {
    "torch": "2.8.0",
    "torchvision": "0.23.0",
    "torchaudio": "2.8.0",
    "diffsynth": "2.0.11",
    "numpy": "1.26.4",
    "omegaconf": "2.3.0",
    "imageio": "2.37.3",
    "imageio-ffmpeg": "0.6.0",
    "pyarrow": "23.0.1",
    "Pillow": "12.1.1",
    "einops": "0.8.2",
    "tqdm": "4.67.3",
    "safetensors": "0.7.0",
}


def physical_memory_bytes() -> Optional[int]:
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        return pages * page_size
    except (ValueError, OSError, AttributeError):
        pass
    if platform.system() == "Darwin" and shutil.which("system_profiler"):
        try:
            output = subprocess.check_output(
                ["system_profiler", "SPHardwareDataType"],
                text=True,
                timeout=20,
                stderr=subprocess.DEVNULL,
            )
            match = re.search(r"^\s*Memory:\s*([0-9.]+)\s*(GB|TB)\s*$", output, re.MULTILINE)
            if match:
                multiplier = 1024**3 if match.group(2) == "GB" else 1024**4
                return int(float(match.group(1)) * multiplier)
        except (subprocess.SubprocessError, OSError):
            pass
    return None


def installed_version(distribution: str) -> Optional[str]:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def nvidia_inventory() -> Dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "gpus": []}
    command = [
        executable,
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        lines = subprocess.check_output(command, text=True, timeout=15).splitlines()
    except (subprocess.SubprocessError, OSError) as error:
        return {"available": False, "gpus": [], "error": type(error).__name__}
    gpus = []
    for line in lines:
        name, memory_mib, driver = [part.strip() for part in line.split(",", 2)]
        gpus.append(
            {"name": name, "memory_mib": int(memory_mib), "driver": driver}
        )
    return {"available": bool(gpus), "gpus": gpus}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    disk = shutil.disk_usage(arguments.path)
    memory = physical_memory_bytes()
    nvidia = nvidia_inventory()
    packages = {
        distribution: {
            "required": required,
            "installed": installed_version(distribution),
        }
        for distribution, required in PACKAGE_REQUIREMENTS.items()
    }
    exact_python = sys.version_info[:3] == REQUIRED_PYTHON
    packages_match = all(
        item["installed"] == item["required"] for item in packages.values()
    )
    suitable_gpu = any(gpu["memory_mib"] >= 75 * 1024 for gpu in nvidia["gpus"])
    sufficient_memory = memory is not None and memory >= TARGET_MEMORY_BYTES
    sufficient_disk = disk.free >= MINIMUM_DISK_BYTES

    report = {
        "schema_version": "0.1.0",
        "privacy": "No host name, serial number, UUID, user name, token, or environment variable values are captured.",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "required": ".".join(str(value) for value in REQUIRED_PYTHON),
            "exact_match": exact_python,
        },
        "packages": packages,
        "packages_exactly_match_candidate_spec": packages_match,
        "nvidia": nvidia,
        "suitable_80gb_class_gpu": suitable_gpu,
        "physical_memory_bytes": memory,
        "target_physical_memory_bytes": TARGET_MEMORY_BYTES,
        "target_memory_met": sufficient_memory,
        "disk_measurement_target": "requested_workspace_path",
        "disk_free_bytes": disk.free,
        "minimum_disk_free_bytes": MINIMUM_DISK_BYTES,
        "minimum_disk_met": sufficient_disk,
        "ready_for_official_cuda_demo": bool(
            exact_python
            and packages_match
            and suitable_gpu
            and sufficient_memory
            and sufficient_disk
        ),
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote readiness report: {arguments.output}")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
