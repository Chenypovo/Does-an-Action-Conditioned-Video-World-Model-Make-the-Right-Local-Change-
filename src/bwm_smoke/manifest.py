"""CSV manifest schema and invariant checks."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List


MANIFEST_FIELDS = [
    "task",
    "state_id",
    "sim_seed",
    "branch",
    "generation_seed",
    "tb",
    "t_delta",
    "tc",
    "te",
    "fps",
    "effective_frames",
    "input_hash",
    "output_hash",
    "status",
    "acceptance_reason",
    "runtime_seconds",
    "peak_allocated_gb",
    "peak_reserved_gb",
]

TASKS = {"adjust_bottle", "stack_blocks_two", "move_can_pot"}
BRANCHES = {"A", "A_prime", "A0"}


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != MANIFEST_FIELDS:
            raise ValueError(
                f"Manifest header mismatch. Expected {MANIFEST_FIELDS}, got {reader.fieldnames}"
            )
        return list(reader)


def validate_manifest_rows(rows: Iterable[Dict[str, str]]) -> None:
    for row_number, row in enumerate(rows, start=2):
        if row.get("task") not in TASKS:
            raise ValueError(f"Row {row_number}: invalid task {row.get('task')!r}")
        if row.get("branch") not in BRANCHES:
            raise ValueError(f"Row {row_number}: invalid branch {row.get('branch')!r}")
        if not row.get("state_id") or not row.get("status"):
            raise ValueError(f"Row {row_number}: state_id and status are required")
        for field in ("tb", "t_delta", "tc", "te", "effective_frames"):
            try:
                value = int(row[field])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Row {row_number}: {field} must be an integer") from error
            if value < 0:
                raise ValueError(f"Row {row_number}: {field} must be non-negative")
        tb, t_delta, tc, te, frames = (
            int(row["tb"]),
            int(row["t_delta"]),
            int(row["tc"]),
            int(row["te"]),
            int(row["effective_frames"]),
        )
        if not (tb < t_delta <= te < frames and tb < tc <= te):
            raise ValueError(f"Row {row_number}: invalid event ordering")
        if frames % 4 != 1:
            raise ValueError(f"Row {row_number}: effective_frames must satisfy 4n+1")
        if row["status"] == "complete" and (not row["input_hash"] or not row["output_hash"]):
            raise ValueError(f"Row {row_number}: completed outputs require input and output hashes")

