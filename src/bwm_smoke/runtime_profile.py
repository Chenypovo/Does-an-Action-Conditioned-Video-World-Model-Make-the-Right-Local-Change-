"""Same-process runtime and PyTorch CUDA allocator profiling.

The profiler deliberately accepts an injected CUDA backend.  Production uses
``torch.cuda`` while unit tests use a CPU-only fake, so importing this module
does not require PyTorch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import TracebackType
from typing import Any, TypeVar


T = TypeVar("T")
GIB = 2**30
RUNTIME_SCOPE = (
    "From immediately before executing the target Python entrypoint through "
    "the final CUDA synchronization. This includes entrypoint execution, "
    "uncached target imports, dataset construction, model loading, all "
    "inference windows, CPU transfer, and video saving; it excludes profiler "
    "startup, the profiler's torch import, and the initial CUDA probe."
)
MEMORY_SCOPE = (
    "Peak bytes reported by the PyTorch CUDA caching allocator in this "
    "process. This excludes CUDA driver/context and non-PyTorch allocations."
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _partial_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".partial")


def _write_json(handle: Any, payload: Mapping[str, Any]) -> None:
    json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())


def _exclusive_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically claim ``path`` and write an explicitly incomplete record."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, mode="w", encoding="utf-8") as handle:
            descriptor = -1
            _write_json(handle, payload)
    except BaseException:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _publish_json_no_overwrite(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish complete JSON atomically while refusing to replace evidence."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            _write_json(handle, payload)
        # A same-directory hard link publishes the already-fsynced inode only
        # when the destination is absent. Unlike os.replace(), it never
        # overwrites evidence produced by another run.
        os.link(temporary_path, path)
        temporary_path.unlink()
        temporary_path = None
    except BaseException:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _base_report(
    *,
    status: str,
    measurement_valid: bool,
    process_id: int,
    device_index: int,
    visible_device_count: int,
    device_name: str,
    started_at: datetime,
    ended_at: datetime | None,
    runtime_ns: int | None,
    allocated_bytes: int | None,
    reserved_bytes: int | None,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "0.1.0",
        "status": status,
        "measurement_valid": measurement_valid,
        "process_id": process_id,
        "device": {
            "logical_index": device_index,
            "name": device_name,
            "visible_device_count": visible_device_count,
        },
        "started_at_utc": started_at.isoformat(),
        "ended_at_utc": None if ended_at is None else ended_at.isoformat(),
        "runtime_ns": runtime_ns,
        "runtime_seconds": None if runtime_ns is None else runtime_ns / 1_000_000_000,
        "runtime_scope": RUNTIME_SCOPE,
        "peak_memory_allocated_bytes": allocated_bytes,
        "peak_memory_reserved_bytes": reserved_bytes,
        "peak_memory_allocated_gib": (
            None if allocated_bytes is None else allocated_bytes / GIB
        ),
        "peak_memory_reserved_gib": (
            None if reserved_bytes is None else reserved_bytes / GIB
        ),
        "memory_metric_scope": MEMORY_SCOPE,
        "metadata": dict(metadata),
    }


def profile_cuda_call(
    target: Callable[[], T],
    *,
    cuda: Any,
    output_path: Path,
    device_index: int = 0,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
    utc_now: Callable[[], datetime] = _utc_now,
    metadata: Mapping[str, Any] | None = None,
) -> T:
    """Execute ``target`` and atomically record same-process CUDA peaks.

    Exactly one CUDA device must be visible.  A completed JSON report is
    published for both successful target execution and caught Python errors;
    the original target error is always re-raised, except that ``SystemExit(0)``
    is converted to a non-zero profiler failure. Abrupt termination can leave
    no report, an incomplete ``<output>.partial``, or both a final report and a
    stale partial. Only a final report with ``status=success`` and
    ``measurement_valid=true`` is valid evidence.
    """

    if not callable(target):
        raise TypeError("target must be callable")
    if type(device_index) is not int or device_index < 0:
        raise ValueError("device_index must be a non-negative integer")

    output_path = Path(output_path)
    partial_path = _partial_path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite metrics report: {output_path}")
    if partial_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite incomplete metrics report: {partial_path}"
        )

    # A strict JSON round trip both validates and freezes nested metadata
    # before starting an expensive target run.
    report_metadata = json.loads(
        json.dumps(dict(metadata or {}), sort_keys=True, allow_nan=False)
    )

    if not bool(cuda.is_available()):
        raise RuntimeError("CUDA is unavailable; refusing to emit zero-memory evidence")
    visible_device_count = int(cuda.device_count())
    if visible_device_count != 1:
        raise RuntimeError(
            "Exactly one CUDA device must be visible for an unambiguous official-demo profile"
        )
    if device_index >= visible_device_count:
        raise ValueError(
            f"device_index={device_index} is outside visible device count={visible_device_count}"
        )

    cuda.set_device(device_index)
    device_name = str(cuda.get_device_name(device_index))
    cuda.synchronize(device_index)
    cuda.reset_peak_memory_stats(device_index)

    process_id = os.getpid()
    started_at = utc_now()
    running_report = _base_report(
        status="running",
        measurement_valid=False,
        process_id=process_id,
        device_index=device_index,
        visible_device_count=visible_device_count,
        device_name=device_name,
        started_at=started_at,
        ended_at=None,
        runtime_ns=None,
        allocated_bytes=None,
        reserved_bytes=None,
        metadata=report_metadata,
    )
    # O_EXCL closes the exists()-then-create race: only one concurrent run can
    # claim this evidence path and reach the expensive target execution.
    _exclusive_write_json(partial_path, running_report)
    if output_path.exists():
        try:
            partial_path.unlink(missing_ok=True)
        finally:
            raise FileExistsError(
                f"Metrics report appeared while claiming run: {output_path}"
            )

    start_ns = clock_ns()
    result: T | None = None
    target_error: BaseException | None = None
    target_traceback: TracebackType | None = None
    try:
        result = target()
    except BaseException as error:
        target_error = error
        target_traceback = error.__traceback__

    measurement_error: BaseException | None = None
    measurement_traceback: TracebackType | None = None
    end_ns: int | None = None
    allocated_bytes: int | None = None
    reserved_bytes: int | None = None
    try:
        cuda.synchronize(device_index)
        end_ns = clock_ns()
        allocated_bytes = int(cuda.max_memory_allocated(device_index))
        reserved_bytes = int(cuda.max_memory_reserved(device_index))
        if allocated_bytes < 0 or reserved_bytes < 0:
            raise RuntimeError("CUDA peak-memory counters must be non-negative")
        if reserved_bytes < allocated_bytes:
            raise RuntimeError(
                "CUDA peak reserved bytes cannot be smaller than peak allocated bytes"
            )
    except BaseException as error:
        measurement_error = error
        measurement_traceback = error.__traceback__
        if end_ns is None:
            end_ns = clock_ns()

    ended_at = utc_now()
    runtime_ns = end_ns - start_ns
    if runtime_ns < 0 and measurement_error is None:
        measurement_error = RuntimeError("Monotonic clock moved backwards")
        measurement_traceback = measurement_error.__traceback__

    successful = target_error is None and measurement_error is None
    final_report = _base_report(
        status="success" if successful else "failed",
        measurement_valid=successful,
        process_id=process_id,
        device_index=device_index,
        visible_device_count=visible_device_count,
        device_name=device_name,
        started_at=started_at,
        ended_at=ended_at,
        runtime_ns=runtime_ns,
        allocated_bytes=allocated_bytes,
        reserved_bytes=reserved_bytes,
        metadata=report_metadata,
    )
    if target_error is not None:
        final_report["target_error_type"] = type(target_error).__name__
        if isinstance(target_error, SystemExit):
            final_report["target_system_exit_code"] = target_error.code
    if measurement_error is not None:
        final_report["measurement_error_type"] = type(measurement_error).__name__

    report_write_error: BaseException | None = None
    try:
        _publish_json_no_overwrite(output_path, final_report)
    except BaseException as error:
        report_write_error = error
    else:
        try:
            partial_path.unlink(missing_ok=True)
        except OSError:
            pass

    if target_error is not None:
        if report_write_error is not None:
            print(
                "[profile] failed to publish metrics report while preserving "
                f"the target error ({type(report_write_error).__name__})",
                file=sys.stderr,
            )
        if isinstance(target_error, SystemExit) and target_error.code in (None, 0):
            raise RuntimeError(
                "Target raised SystemExit(0); a profiled entrypoint must return normally"
            ) from target_error
        raise target_error.with_traceback(target_traceback)
    if measurement_error is not None:
        if report_write_error is not None:
            print(
                "[profile] failed to publish metrics report while preserving "
                f"the measurement error ({type(report_write_error).__name__})",
                file=sys.stderr,
            )
        raise measurement_error.with_traceback(measurement_traceback)
    if report_write_error is not None:
        raise report_write_error
    return result  # type: ignore[return-value]
