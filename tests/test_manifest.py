import csv

import pytest

from bwm_smoke.manifest import MANIFEST_FIELDS, read_manifest, validate_manifest_rows


def test_repository_manifest_header_is_valid():
    rows = read_manifest("artifacts/smoke_test/manifest.csv")
    assert rows == []
    validate_manifest_rows(rows)


def test_complete_manifest_row_requires_hashes_and_valid_timeline():
    row = {field: "" for field in MANIFEST_FIELDS}
    row.update(
        {
            "task": "adjust_bottle",
            "state_id": "ab-001",
            "sim_seed": "3",
            "branch": "A",
            "generation_seed": "42",
            "tb": "8",
            "t_delta": "10",
            "tc": "12",
            "te": "20",
            "fps": "24",
            "effective_frames": "21",
            "status": "complete",
        }
    )
    with pytest.raises(ValueError, match="require input and output hashes"):
        validate_manifest_rows([row])
    row["input_hash"] = "sha256:input"
    row["output_hash"] = "sha256:output"
    validate_manifest_rows([row])

