#!/usr/bin/env python3
"""Run a Python entrypoint with same-process BWM CUDA profiling.

Use this executable as the pinned BWM ``infer_example.sh`` ``PYTHON_BIN``.
The first positional argument is the upstream Python script and every
remaining argument is forwarded unchanged.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import runpy
import sys
from typing import Any, Callable, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from bwm_smoke.runtime_profile import profile_cuda_call


PROFILE_OUTPUT_ENV = "BWM_PROFILE_OUTPUT"


def execute_target_in_current_process(
    target_script: Path,
    target_arguments: Sequence[str],
    *,
    runner: Callable[..., Any] = runpy.run_path,
) -> Any:
    """Execute a script as ``__main__`` while preserving the caller's argv."""

    original_argv = sys.argv
    sys.argv = [str(target_script), *target_arguments]
    try:
        return runner(str(target_script), run_name="__main__")
    finally:
        sys.argv = original_argv


def main(arguments: Sequence[str] | None = None) -> int:
    forwarded = list(sys.argv[1:] if arguments is None else arguments)
    if not forwarded:
        raise ValueError("Expected a target Python script followed by its arguments")

    profile_output_value = os.environ.get(PROFILE_OUTPUT_ENV)
    if not profile_output_value:
        raise RuntimeError(f"{PROFILE_OUTPUT_ENV} must name the metrics JSON path")
    profile_output = Path(profile_output_value)
    if not profile_output.is_absolute():
        raise ValueError(f"{PROFILE_OUTPUT_ENV} must be an absolute path")

    target_script = Path(forwarded[0]).resolve()
    if not target_script.is_file():
        raise FileNotFoundError(f"Target Python script does not exist: {target_script}")
    target_arguments = forwarded[1:]

    torch = importlib.import_module("torch")
    metadata = {
        "profiler": "scripts/profiled_python.py",
        "target_script": str(target_script),
        "target_arguments": target_arguments,
        "working_directory": str(Path.cwd().resolve()),
        "torch_version": str(torch.__version__),
        "torch_cuda_runtime_version": getattr(torch.version, "cuda", None),
    }

    profile_cuda_call(
        lambda: execute_target_in_current_process(
            target_script,
            target_arguments,
        ),
        cuda=torch.cuda,
        output_path=profile_output,
        device_index=0,
        metadata=metadata,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
