#!/usr/bin/env bash
set -Eeuo pipefail

export LC_ALL=C
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

DEFAULT_PYTHON="/root/autodl-tmp/stage3/envs/robotwin-venv/bin/python"
DEFAULT_STAGE4_ROOT="/root/autodl-tmp/stage4/artifacts/stage4_bwm_smoke_test"
DEFAULT_REPRODUCTION_REPORT="/root/autodl-tmp/stage4/reproduction/reproduction_report.json"

PUBLISHED_SUMMARY_SHA256="33342b34ac8cfb99f703dbe5a75c4faf8f728a4a65e032122e232d3eb1f15cae"
PUBLISHED_EXECUTION_SHA256="82ee8dda23c6a5364ce934d01189458f024bf400481e2f54b18bd4f1042f3d87"
PUBLISHED_FINAL_SHA256="8c87966dde253e1b521c7b348fdbcc5ef17280f815fd8b7e088fd5d25c6c9051"
PUBLISHED_METRICS_SHA256="4d32e752b308ec9900a4437384c7a08a37f596a3512da66fa5d275a4099b11a8"
PUBLISHED_TRACKS_SHA256="9c4d5ad69e955f0ea0d1ea0607f3ded0a478d5c10805cc5fafb570d04c29dd03"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PUBLISHED_ROOT="${REPO_ROOT}/artifacts/smoke_test/stage4"

PYTHON_BIN="${STAGE4_PYTHON:-${DEFAULT_PYTHON}}"
STAGE4_ROOT="${STAGE4_ARTIFACT_ROOT:-${DEFAULT_STAGE4_ROOT}}"
REPRODUCTION_REPORT="${STAGE4_REPRODUCTION_REPORT:-${DEFAULT_REPRODUCTION_REPORT}}"
OUTPUT_DIR=""
SKIP_TESTS=0
ALLOW_DIRTY=0

usage() {
  cat <<'EOF'
Usage: bash scripts/reproduce_stage4.sh [options]

Verify the completed Stage 4 smoke-test artifacts without rerunning inference.

Options:
  --python PATH               Python 3.10 with numpy, pytest and cv2
  --stage4-root PATH          Preserved Stage 4 artifact directory
  --reproduction-report PATH Preserved packaging-time reproduction report
  --output-dir PATH           New result directory (default: timestamped in /tmp)
  --skip-tests                Skip the 8 Stage 4-specific pytest cases
  --allow-dirty               Permit a dirty project checkout (development only)
  -h, --help                  Show this help

Environment equivalents:
  STAGE4_PYTHON, STAGE4_ARTIFACT_ROOT, STAGE4_REPRODUCTION_REPORT

This command is read-only with respect to the repository and preserved Stage 4
artifacts. It never calls run_stage4_inference.py, analyse_stage4_outputs.py,
SAM2, a simulator or model weights.
EOF
}

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

require_value() {
  local option="$1"
  local value="${2:-}"
  [[ -n "${value}" ]] || fail "${option} requires a value"
}

while (($#)); do
  case "$1" in
    --python)
      require_value "$1" "${2:-}"
      PYTHON_BIN="$2"
      shift 2
      ;;
    --stage4-root)
      require_value "$1" "${2:-}"
      STAGE4_ROOT="$2"
      shift 2
      ;;
    --reproduction-report)
      require_value "$1" "${2:-}"
      REPRODUCTION_REPORT="$2"
      shift 2
      ;;
    --output-dir)
      require_value "$1" "${2:-}"
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --allow-dirty)
      ALLOW_DIRTY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail "unknown option: $1"
      ;;
  esac
done

[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -d "${STAGE4_ROOT}" ]] || fail "Stage 4 artifact root is missing: ${STAGE4_ROOT}"
[[ -f "${REPRODUCTION_REPORT}" ]] || \
  fail "packaging-time reproduction report is missing: ${REPRODUCTION_REPORT}"

PYTHON_BIN="$(cd -- "$(dirname -- "${PYTHON_BIN}")" && pwd)/$(basename -- "${PYTHON_BIN}")"
STAGE4_ROOT="$(cd -- "${STAGE4_ROOT}" && pwd)"
REPRODUCTION_REPORT="$(cd -- "$(dirname -- "${REPRODUCTION_REPORT}")" && pwd)/$(basename -- "${REPRODUCTION_REPORT}")"

if [[ -z "${OUTPUT_DIR}" ]]; then
  OUTPUT_DIR="/tmp/stage4-reproduction-$(date -u +%Y%m%dT%H%M%SZ)-$$"
fi
OUTPUT_DIR="$(${PYTHON_BIN} -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "${OUTPUT_DIR}")"

case "${OUTPUT_DIR}/" in
  "${REPO_ROOT}/"*)
    fail "output must be outside the repository: ${OUTPUT_DIR}"
    ;;
  "${STAGE4_ROOT}/"*)
    fail "output must be outside the preserved Stage 4 artifacts: ${OUTPUT_DIR}"
    ;;
esac

if [[ -e "${OUTPUT_DIR}" ]]; then
  [[ -d "${OUTPUT_DIR}" ]] || fail "output path is not a directory: ${OUTPUT_DIR}"
  [[ -z "$(find "${OUTPUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]] || \
    fail "output directory is not empty: ${OUTPUT_DIR}"
fi

PROJECT_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
PROJECT_STATUS="$(git -C "${REPO_ROOT}" status --porcelain)"
PROJECT_CLEAN=true
if [[ -n "${PROJECT_STATUS}" ]]; then
  PROJECT_CLEAN=false
  ((ALLOW_DIRTY == 1)) || fail \
    "project checkout is dirty; commit/stash changes or use --allow-dirty for development"
fi

PYTHON_VERSION="$(${PYTHON_BIN} -c 'import platform; print(platform.python_version())')"
[[ "${PYTHON_VERSION}" == 3.10.* ]] || \
  fail "Python 3.10 is required; found ${PYTHON_VERSION}"
${PYTHON_BIN} -c 'import cv2, numpy, pytest' || \
  fail "Python dependencies are incomplete; numpy, pytest and cv2 are required"

check_sha256() {
  local expected="$1"
  local path="$2"
  [[ -f "${path}" ]] || fail "required published artifact is missing: ${path}"
  local actual
  actual="$(sha256sum -- "${path}" | awk '{print $1}')"
  [[ "${actual}" == "${expected}" ]] || \
    fail "SHA256 mismatch for ${path}: expected ${expected}, found ${actual}"
}

check_sha256 "${PUBLISHED_SUMMARY_SHA256}" "${PUBLISHED_ROOT}/SUMMARY.md"
check_sha256 "${PUBLISHED_EXECUTION_SHA256}" "${PUBLISHED_ROOT}/execution_manifest.json"
check_sha256 "${PUBLISHED_FINAL_SHA256}" "${PUBLISHED_ROOT}/stage4_final_manifest.json"
check_sha256 "${PUBLISHED_METRICS_SHA256}" "${PUBLISHED_ROOT}/metrics_report.json"
check_sha256 "${PUBLISHED_TRACKS_SHA256}" "${PUBLISHED_ROOT}/centroid_tracks.json"

mkdir -p -- "${OUTPUT_DIR}"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

{
  printf 'stage=stage4_completed_artifact_verification\n'
  printf 'started_at=%s\n' "${STARTED_AT}"
  printf 'project_root=%s\n' "${REPO_ROOT}"
  printf 'project_commit=%s\n' "${PROJECT_COMMIT}"
  printf 'project_clean=%s\n' "${PROJECT_CLEAN}"
  printf 'python=%s\n' "${PYTHON_BIN}"
  printf 'python_version=%s\n' "${PYTHON_VERSION}"
  printf 'stage4_root=%s\n' "${STAGE4_ROOT}"
  printf 'reproduction_report=%s\n' "${REPRODUCTION_REPORT}"
  printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES}"
  printf 'inference_rerun=false\n'
} >"${OUTPUT_DIR}/preflight.txt"

${PYTHON_BIN} -m pip freeze --all >"${OUTPUT_DIR}/packages.txt"

{
  printf 'bash scripts/reproduce_stage4.sh'
  printf ' --python %q' "${PYTHON_BIN}"
  printf ' --stage4-root %q' "${STAGE4_ROOT}"
  printf ' --reproduction-report %q' "${REPRODUCTION_REPORT}"
  printf ' --output-dir %q' "${OUTPUT_DIR}"
  ((SKIP_TESTS == 1)) && printf ' --skip-tests'
  ((ALLOW_DIRTY == 1)) && printf ' --allow-dirty'
  printf '\n'
} >"${OUTPUT_DIR}/command.txt"

cd -- "${REPO_ROOT}"

if ((SKIP_TESTS == 0)); then
  "${PYTHON_BIN}" -m pytest -q -p no:cacheprovider \
    tests/test_stage4.py \
    tests/test_stage4_tracking.py 2>&1 | tee "${OUTPUT_DIR}/pytest.log"
else
  printf 'Stage 4-specific tests skipped by explicit request.\n' \
    | tee "${OUTPUT_DIR}/pytest.log"
fi

VERIFICATION_REPORT="${OUTPUT_DIR}/stage4_verification_report.json"
"${PYTHON_BIN}" - \
  "${REPO_ROOT}" \
  "${PUBLISHED_ROOT}" \
  "${STAGE4_ROOT}" \
  "${REPRODUCTION_REPORT}" \
  "${VERIFICATION_REPORT}" <<'PY' 2>&1 | tee "${OUTPUT_DIR}/verification.log"
import hashlib
import json
from pathlib import Path
import sys

import cv2


repo_root = Path(sys.argv[1]).resolve()
published_root = Path(sys.argv[2]).resolve()
stage4_root = Path(sys.argv[3]).resolve()
reproduction_report_path = Path(sys.argv[4]).resolve()
report_path = Path(sys.argv[5]).resolve()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


checks = []


def check(name, passed, details=None):
    row = {"name": name, "passed": bool(passed)}
    if details is not None:
        row["details"] = details
    checks.append(row)
    print(f"{'PASS' if passed else 'FAIL'} {name}")


final = load_json(published_root / "stage4_final_manifest.json")
execution = load_json(published_root / "execution_manifest.json")
metrics = load_json(published_root / "metrics_report.json")
tracks = load_json(published_root / "centroid_tracks.json")
reproduction = load_json(reproduction_report_path)

scope = final.get("scope", {})
check(
    "frozen_scope",
    scope.get("accepted_states") == 3
    and scope.get("simulator_references") == 9
    and scope.get("unique_bwm_outputs") == 15
    and scope.get("base_outputs") == 9
    and scope.get("matched_seed_extras") == 6
    and scope.get("wan22_run") is False
    and scope.get("full_evaluation_run") is False
    and scope.get("bootstrap_run") is False,
    scope,
)

selection = final.get("selection", {})
provenance = final.get("provenance", {})
check(
    "frozen_selection_and_provenance",
    selection.get("base_generation_seed") == 42
    and selection.get("matched_generation_seeds") == [42, 43, 44]
    and selection.get("matched_state_id") == "adjust_bottle_seed_000_lift_00"
    and provenance.get("project_commit")
    == "82b3c33a61ca77ec3fc29aed35902305e90ff913"
    and provenance.get("bwm_commit")
    == "44acfd1b06f35f365f02f7bb2fc5da6beafcd6bc"
    and provenance.get("bwm_checkpoint_sha256")
    == "75f863b9474d6e74934db45bb85728fef0adece3d123c667b78349bdade9c7f3",
    {"selection": selection, "provenance": provenance},
)

source_rows = final.get("uncommitted_code", {}).get("files", [])
source_failures = []
for row in source_rows:
    path = repo_root / row["path"]
    if not path.is_file():
        source_failures.append({"path": row["path"], "error": "missing"})
        continue
    actual = sha256_file(path)
    if actual != row["sha256"] or path.stat().st_size != row["size_bytes"]:
        source_failures.append(
            {
                "path": row["path"],
                "expected_sha256": row["sha256"],
                "actual_sha256": actual,
                "expected_size_bytes": row["size_bytes"],
                "actual_size_bytes": path.stat().st_size,
            }
        )
check(
    "frozen_stage4_source_files",
    len(source_rows) == 13 and not source_failures,
    {"expected_files": 13, "checked_files": len(source_rows), "failures": source_failures},
)

original_root = Path(final["artifacts"]["execution_manifest"]["path"]).parent
artifact_failures = []
verified_artifacts = []
for name, row in sorted(final.get("artifacts", {}).items()):
    original_path = Path(row["path"])
    if name == "reproduction_report":
        path = reproduction_report_path
    else:
        try:
            path = stage4_root / original_path.relative_to(original_root)
        except ValueError:
            artifact_failures.append(
                {"name": name, "error": "path_outside_stage4_root", "path": str(original_path)}
            )
            continue
    if not path.is_file():
        artifact_failures.append({"name": name, "error": "missing", "path": str(path)})
        continue
    actual = sha256_file(path)
    if actual != row["sha256"]:
        artifact_failures.append(
            {
                "name": name,
                "error": "sha256_mismatch",
                "path": str(path),
                "expected": row["sha256"],
                "actual": actual,
            }
        )
    else:
        verified_artifacts.append(name)

remote_final = stage4_root / "final_attempt_03/stage4_final_manifest.json"
if not remote_final.is_file():
    artifact_failures.append(
        {"name": "stage4_final_manifest", "error": "missing", "path": str(remote_final)}
    )
elif sha256_file(remote_final) != sha256_file(published_root / "stage4_final_manifest.json"):
    artifact_failures.append(
        {"name": "stage4_final_manifest", "error": "published_copy_mismatch"}
    )
else:
    verified_artifacts.append("stage4_final_manifest")

check(
    "preserved_manifest_artifacts",
    len(verified_artifacts) == 12 and not artifact_failures,
    {"verified": verified_artifacts, "failures": artifact_failures},
)

published_mirrors = {
    "execution_manifest.json": stage4_root / "execution_manifest.json",
    "metrics_report.json": stage4_root / "metrics/attempt_01/metrics_report.json",
    "centroid_tracks.json": stage4_root / "metrics/attempt_01/centroid_tracks.json",
    "SUMMARY.md": stage4_root / "final_attempt_03/short_results_summary.md",
}
mirror_failures = []
for local_name, preserved_path in published_mirrors.items():
    local_path = published_root / local_name
    if not preserved_path.is_file() or sha256_file(local_path) != sha256_file(preserved_path):
        mirror_failures.append(
            {"published": str(local_path), "preserved": str(preserved_path)}
        )
check("published_copies_match_preserved_files", not mirror_failures, mirror_failures)

runs = execution.get("runs", [])
run_ids = [row.get("run", {}).get("run_id") for row in runs]
base_count = sum(row.get("run", {}).get("set_kind") == "base" for row in runs)
extra_count = sum(
    row.get("run", {}).get("set_kind") == "matched_seed_extra" for row in runs
)
check(
    "execution_plan_exact_15",
    execution.get("status") == "all_15_unique_bwm_outputs_complete"
    and len(runs) == 15
    and len(set(run_ids)) == 15
    and base_count == 9
    and extra_count == 6
    and all(row.get("attempt") == 1 for row in runs),
    {
        "runs": len(runs),
        "unique_run_ids": len(set(run_ids)),
        "base": base_count,
        "matched_seed_extra": extra_count,
    },
)

expected_branches = {"A", "A_prime", "A0"}
expected_tasks = {"adjust_bottle", "stack_blocks_two", "move_can_pot"}
base_pairs = {
    (row["run"]["task"], row["run"]["branch"], row["run"]["generation_seed"])
    for row in runs
    if row["run"]["set_kind"] == "base"
}
matched_rows = [
    row["run"] for row in runs if row["run"]["state_id"] == "adjust_bottle_seed_000_lift_00"
]
check(
    "branch_and_seed_contract",
    base_pairs
    == {(task, branch, 42) for task in expected_tasks for branch in expected_branches}
    and len(matched_rows) == 9
    and {row["branch"] for row in matched_rows} == expected_branches
    and {row["generation_seed"] for row in matched_rows} == {42, 43, 44},
    {"base_pairs": len(base_pairs), "matched_rows": len(matched_rows)},
)

final_by_id = {row["run"]["run_id"]: row for row in final.get("outputs", [])}
execution_by_id = {row["run"]["run_id"]: row for row in runs}
manifest_mismatches = []
for run_id, row in execution_by_id.items():
    packaged = final_by_id.get(run_id)
    if packaged is None:
        manifest_mismatches.append({"run_id": run_id, "error": "missing_from_final"})
        continue
    for key in ("run", "attempt", "input_hashes", "log_sha256"):
        if packaged.get(key) != row.get(key):
            manifest_mismatches.append({"run_id": run_id, "field": key})
    packaged_output = packaged.get("output", {})
    execution_output = row.get("output", {})
    for key in ("path", "size_bytes", "sha256", "frame_count", "shape", "fps"):
        if packaged_output.get(key) != execution_output.get(key):
            manifest_mismatches.append({"run_id": run_id, "field": f"output.{key}"})
check(
    "execution_matches_final_manifest",
    len(final_by_id) == 15 and not manifest_mismatches,
    manifest_mismatches,
)

video_failures = []
output_hashes = []
for index, row in enumerate(sorted(runs, key=lambda value: value["run"]["run_id"]), 1):
    run_id = row["run"]["run_id"]
    recorded = row["output"]
    try:
        relative = Path(recorded["path"]).relative_to(original_root)
        path = stage4_root / relative
    except ValueError:
        video_failures.append({"run_id": run_id, "error": "path_outside_stage4_root"})
        continue
    if not path.is_file():
        video_failures.append({"run_id": run_id, "error": "missing", "path": str(path)})
        continue
    actual_hash = sha256_file(path)
    output_hashes.append(actual_hash)
    if actual_hash != recorded["sha256"] or path.stat().st_size != recorded["size_bytes"]:
        video_failures.append({"run_id": run_id, "error": "file_evidence_mismatch"})
        continue
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        video_failures.append({"run_id": run_id, "error": "opencv_open_failed"})
        continue
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = 0
    shapes = set()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_count += 1
        shapes.add(tuple(frame.shape))
    capture.release()
    if frame_count != 141 or shapes != {(672, 896, 3)} or abs(fps - 24.0) > 1e-6:
        video_failures.append(
            {
                "run_id": run_id,
                "error": "decode_contract_mismatch",
                "frame_count": frame_count,
                "shapes": [list(shape) for shape in sorted(shapes)],
                "fps": fps,
            }
        )
    print(f"decoded {index}/15 {run_id}")
check(
    "fifteen_output_files",
    len(output_hashes) == 15 and len(set(output_hashes)) == 15 and not video_failures,
    {
        "files": len(output_hashes),
        "unique_sha256": len(set(output_hashes)),
        "failures": video_failures,
    },
)

track_rows = tracks.get("runs", {})
check(
    "fifteen_complete_tracks",
    len(track_rows) == 15
    and set(track_rows) == set(run_ids)
    and all(row.get("complete") is True for row in track_rows.values())
    and final.get("tracking", {}).get("complete_tracks") == 15
    and final.get("tracking", {}).get("failed_tracks") == 0,
    {"tracks": len(track_rows)},
)

metric_scope = metrics.get("scope", {})
check(
    "published_provisional_metrics",
    metrics.get("status") == "complete_provisional_smoke_test_metrics"
    and metrics.get("metric_status") == "provisional_three_state_smoke_test_only"
    and metric_scope.get("unique_outputs") == 15
    and metric_scope.get("base_outputs") == 9
    and metric_scope.get("matched_seed_extras") == 6
    and metric_scope.get("generated_tracks_complete") == 15
    and metrics.get("preservation_distance", {}).get("final_temporal_lpips") is False,
    metric_scope,
)

gate_path = stage4_root / "protocol/stage4_pre_inference_gate.json"
gate = load_json(gate_path)
gate_checks = gate.get("checks", {})
check(
    "original_pre_inference_gate",
    gate.get("overall_pass") is True
    and len(gate_checks) == 12
    and all(row.get("passed") is True for row in gate_checks.values())
    and execution.get("gate_report_sha256") == sha256_file(gate_path),
    {"checks": len(gate_checks), "sha256": sha256_file(gate_path)},
)

gate_revalidation = reproduction.get("gate_revalidation", {})
check(
    "packaging_reproduction_report",
    reproduction.get("overall_pass") is True
    and gate_revalidation.get("check_count") == 12
    and gate_revalidation.get("passed_check_count") == 11
    and gate_revalidation.get("expected_nonrepeatable_check") == "no_pre_gate_bwm_outputs"
    and gate_revalidation.get("execution_manifest_records_same_gate_sha256") is True,
    gate_revalidation,
)

overall_pass = all(row["passed"] for row in checks)
report = {
    "schema_version": "1.0.0",
    "stage": "stage4_completed_artifact_verification",
    "overall_pass": overall_pass,
    "inference_rerun": False,
    "gpu_required": False,
    "stage4_root": str(stage4_root),
    "published_final_manifest_sha256": sha256_file(
        published_root / "stage4_final_manifest.json"
    ),
    "checks": checks,
}
report_path.write_text(
    json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
if not overall_pass:
    raise SystemExit("Stage 4 artifact verification failed")
print(f"Stage 4 artifact verification PASSED: {len(checks)} checks")
PY

FINISHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

"${PYTHON_BIN}" - \
  "${VERIFICATION_REPORT}" \
  "${OUTPUT_DIR}/reproduction_summary.json" \
  "${STARTED_AT}" \
  "${FINISHED_AT}" \
  "${PROJECT_COMMIT}" \
  "${PROJECT_CLEAN}" \
  "${PYTHON_VERSION}" \
  "${SKIP_TESTS}" <<'PY'
import json
from pathlib import Path
import sys

(
    report_path,
    summary_path,
    started_at,
    finished_at,
    project_commit,
    project_clean,
    python_version,
    skip_tests,
) = sys.argv[1:]

report = json.loads(Path(report_path).read_text(encoding="utf-8"))
checks = report.get("checks", [])
if report.get("overall_pass") is not True or len(checks) != 13:
    raise SystemExit(
        f"verification report is not the expected pass: "
        f"overall_pass={report.get('overall_pass')!r}, checks={len(checks)}"
    )

summary = {
    "stage": "stage4_completed_artifact_verification",
    "status": "passed",
    "started_at": started_at,
    "finished_at": finished_at,
    "project_commit": project_commit,
    "project_clean": project_clean == "true",
    "python_version": python_version,
    "stage4_tests_run": skip_tests == "0",
    "inference_rerun": False,
    "gpu_required": False,
    "required_checks_passed": len(checks),
    "verification_report": str(Path(report_path).resolve()),
}
Path(summary_path).write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
PY

(
  cd -- "${OUTPUT_DIR}"
  sha256sum \
    command.txt \
    packages.txt \
    preflight.txt \
    pytest.log \
    reproduction_summary.json \
    stage4_verification_report.json \
    verification.log >SHA256SUMS
)

printf '\nStage 4 reproduction verification PASSED\n'
printf 'Evidence directory: %s\n' "${OUTPUT_DIR}"
printf 'Verification report: %s\n' "${VERIFICATION_REPORT}"
