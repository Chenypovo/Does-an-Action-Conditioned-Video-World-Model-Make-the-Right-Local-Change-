#!/usr/bin/env python3
"""Validate the smoke-test CSV header and populated-row invariants."""

from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from bwm_smoke.manifest import read_manifest, validate_manifest_rows  # noqa: E402


def main() -> int:
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else REPOSITORY_ROOT / "artifacts/smoke_test/manifest.csv"
    )
    rows = read_manifest(path)
    validate_manifest_rows(rows)
    print(f"Manifest schema valid: {path} ({len(rows)} populated rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

