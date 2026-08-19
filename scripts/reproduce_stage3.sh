#!/usr/bin/env bash
set -Eeuo pipefail

export LC_ALL=C
export PYTHONDONTWRITEBYTECODE=1

PINNED_ROBOTWIN_COMMIT="cffb78057724c6899fbae7b71ec4cfb249fbc225"
PINNED_STAGE3_MANIFEST_SHA256="281c26b9b1695504245ca989eb66bc51f2af9619b87e18235277e68ef03bb965"
PINNED_STAT_SHA256="77bd14fad80f855a28bb6767e379aac44660a1a588568ed0a2f8f2806a68c06c"
PINNED_VULKAN_ICD_SHA256="1877c805c66d2b6161374b5d33a9c9a1d8444336e0a9bca0d6d2e826a3ae9dac"
PINNED_SAPIEN_URDF_SHA256="c29bce4ac34d37d5c60e9c1abf5b86b7406eedb3d944427023f33f4ae9dc3734"
PINNED_MPLIB_PLANNER_SHA256="23c51d083ce1892e5fbd0e1473df432d1c33609e50bfac8bdf9e8bfcf6c2cf3c"
PINNED_GPU="NVIDIA GeForce RTX 3080 Ti"
PINNED_DRIVER="580.76.05"

DEFAULT_PYTHON="/root/autodl-tmp/stage3/envs/robotwin-venv/bin/python"
DEFAULT_ROBOTWIN_ROOT="/root/autodl-tmp/stage3/upstreams/RoboTwin"
DEFAULT_STAT_JSON="/root/autodl-tmp/stage1/upstreams/boundless-world-model/demo/stat.json"
DEFAULT_OUTPUT_PARENT="/root/autodl-tmp/stage3/artifacts"
DEFAULT_MIN_FREE_GIB=8

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${STAGE3_PYTHON:-${DEFAULT_PYTHON}}"
ROBOTWIN_ROOT="${STAGE3_ROBOTWIN_ROOT:-${DEFAULT_ROBOTWIN_ROOT}}"
STAT_JSON="${STAGE3_STAT_JSON:-${DEFAULT_STAT_JSON}}"
OUTPUT_DIR=""
MIN_FREE_GIB="${STAGE3_MIN_FREE_GIB:-${DEFAULT_MIN_FREE_GIB}}"
SKIP_TESTS=0
ALLOW_DIRTY=0

usage() {
  cat <<'EOF'
Usage: bash scripts/reproduce_stage3.sh [options]

Reproduce the complete simulator-only Stage 3 workflow: the five-repeat
reproducibility gate, frozen accepted-state screening and nine independent
A/A_prime/A0 references. This command never runs BWM or Wan2.2.

Options:
  --python PATH          Pinned Stage 3 Python 3.10 interpreter
  --robotwin-root PATH   Pinned RoboTwin checkout with extracted assets
  --stat-json PATH       BWM stat.json used for EEF14 normalisation
  --output-dir PATH      New empty result directory (default: timestamped)
  --min-free-gib N       Required free space before starting (default: 8)
  --skip-tests           Skip the Stage 3-specific pytest preflight
  --allow-dirty          Permit a dirty project checkout (development only)
  -h, --help             Show this help

Environment equivalents:
  STAGE3_PYTHON, STAGE3_ROBOTWIN_ROOT, STAGE3_STAT_JSON,
  STAGE3_MIN_FREE_GIB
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
    --robotwin-root)
      require_value "$1" "${2:-}"
      ROBOTWIN_ROOT="$2"
      shift 2
      ;;
    --stat-json)
      require_value "$1" "${2:-}"
      STAT_JSON="$2"
      shift 2
      ;;
    --output-dir)
      require_value "$1" "${2:-}"
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --min-free-gib)
      require_value "$1" "${2:-}"
      MIN_FREE_GIB="$2"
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

[[ "${MIN_FREE_GIB}" =~ ^[0-9]+$ ]] || fail "--min-free-gib must be a non-negative integer"
((MIN_FREE_GIB >= DEFAULT_MIN_FREE_GIB)) || \
  fail "--min-free-gib cannot be lower than the 8 GiB safety floor"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -d "${ROBOTWIN_ROOT}/.git" || -f "${ROBOTWIN_ROOT}/.git" ]] || \
  fail "RoboTwin root is not a Git checkout: ${ROBOTWIN_ROOT}"
[[ -d "${ROBOTWIN_ROOT}/assets" ]] || fail "RoboTwin assets are missing: ${ROBOTWIN_ROOT}/assets"
[[ -f "${STAT_JSON}" ]] || fail "normalisation stat.json is missing: ${STAT_JSON}"

PYTHON_BIN="$(cd -- "$(dirname -- "${PYTHON_BIN}")" && pwd)/$(basename -- "${PYTHON_BIN}")"
ROBOTWIN_ROOT="$(cd -- "${ROBOTWIN_ROOT}" && pwd)"
STAT_JSON="$(cd -- "$(dirname -- "${STAT_JSON}")" && pwd)/$(basename -- "${STAT_JSON}")"

if [[ -z "${OUTPUT_DIR}" ]]; then
  OUTPUT_DIR="${DEFAULT_OUTPUT_PARENT}/stage3_reproduction_$(date -u +%Y%m%dT%H%M%SZ)_$$"
fi
OUTPUT_DIR="$(readlink -m -- "${OUTPUT_DIR}")"

case "${OUTPUT_DIR}/" in
  "${REPO_ROOT}/"*)
    fail "output must be outside the repository: ${OUTPUT_DIR}"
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

${PYTHON_BIN} -c \
  'import h5py, imageio, numpy, PIL, pytest, sapien, torch, transforms3d, yaml' || \
  fail "Python dependencies are incomplete; restore the pinned Stage 3 environment"

ROBOTWIN_COMMIT="$(git -C "${ROBOTWIN_ROOT}" rev-parse HEAD)"
[[ "${ROBOTWIN_COMMIT}" == "${PINNED_ROBOTWIN_COMMIT}" ]] || \
  fail "RoboTwin commit mismatch: expected ${PINNED_ROBOTWIN_COMMIT}, found ${ROBOTWIN_COMMIT}"

check_sha256() {
  local expected="$1"
  local path="$2"
  [[ -f "${path}" ]] || fail "required input is missing: ${path}"
  local actual
  actual="$(sha256sum -- "${path}" | awk '{print $1}')"
  [[ "${actual}" == "${expected}" ]] || \
    fail "SHA256 mismatch for ${path}: expected ${expected}, found ${actual}"
}

PUBLISHED_MANIFEST="${REPO_ROOT}/artifacts/smoke_test/stage3/stage3_manifest.json"
check_sha256 "${PINNED_STAGE3_MANIFEST_SHA256}" "${PUBLISHED_MANIFEST}"
check_sha256 "${PINNED_STAT_SHA256}" "${STAT_JSON}"

${PYTHON_BIN} - "${REPO_ROOT}" "${PUBLISHED_MANIFEST}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
for relative, expected in manifest["project_source_sha256"].items():
    path = root / relative
    if not path.is_file():
        raise SystemExit(f"missing frozen Stage 3 source: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(
            f"frozen Stage 3 source drift: {relative}: expected {expected}, found {actual}"
        )
PY

VULKAN_ICD="/etc/vulkan/icd.d/my_nvidia_icd.json"
CUDA_HOME="/usr/local/cuda-12.8"
check_sha256 "${PINNED_VULKAN_ICD_SHA256}" "${VULKAN_ICD}"
[[ -x "${CUDA_HOME}/bin/nvcc" ]] || fail "pinned CUDA toolkit is missing: ${CUDA_HOME}"

${PYTHON_BIN} - "${PINNED_SAPIEN_URDF_SHA256}" "${PINNED_MPLIB_PLANNER_SHA256}" <<'PY'
import hashlib
import importlib.util
import sys
from pathlib import Path

for module, expected in (
    ("sapien.wrapper.urdf_loader", sys.argv[1]),
    ("mplib.planner", sys.argv[2]),
):
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise SystemExit(f"patched runtime module is missing: {module}")
    path = Path(spec.origin)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(
            f"patched runtime hash mismatch for {path}: expected {expected}, found {actual}"
        )
PY

command -v nvidia-smi >/dev/null || fail "nvidia-smi is unavailable"
GPU_RECORD="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -n 1)"
GPU_NAME="${GPU_RECORD%, *}"
GPU_DRIVER="${GPU_RECORD##*, }"
[[ "${GPU_NAME}" == "${PINNED_GPU}" ]] || \
  fail "GPU mismatch: expected ${PINNED_GPU}, found ${GPU_NAME}"
[[ "${GPU_DRIVER}" == "${PINNED_DRIVER}" ]] || \
  fail "driver mismatch: expected ${PINNED_DRIVER}, found ${GPU_DRIVER}"

command -v vulkaninfo >/dev/null || fail "vulkaninfo is unavailable"
timeout 30 vulkaninfo --summary >/dev/null || fail "Vulkan preflight failed or timed out"

OUTPUT_PARENT="$(dirname -- "${OUTPUT_DIR}")"
mkdir -p -- "${OUTPUT_PARENT}"
FREE_KIB="$(df -Pk -- "${OUTPUT_PARENT}" | awk 'NR==2 {print $4}')"
REQUIRED_KIB="$((MIN_FREE_GIB * 1024 * 1024))"
((FREE_KIB >= REQUIRED_KIB)) || fail \
  "insufficient free disk: need at least ${MIN_FREE_GIB} GiB before starting"

mkdir -p -- "${OUTPUT_DIR}"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

on_error() {
  local exit_code=$?
  if [[ -d "${OUTPUT_DIR}" ]]; then
    {
      printf 'status=failed\n'
      printf 'exit_code=%s\n' "${exit_code}"
      printf 'failed_at=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      printf 'last_command=%s\n' "${BASH_COMMAND}"
    } >"${OUTPUT_DIR}/reproduction_failure.txt"
  fi
  exit "${exit_code}"
}
trap on_error ERR

{
  printf 'stage=stage3_simulator_references\n'
  printf 'started_at=%s\n' "${STARTED_AT}"
  printf 'project_root=%s\n' "${REPO_ROOT}"
  printf 'project_commit=%s\n' "${PROJECT_COMMIT}"
  printf 'project_clean=%s\n' "${PROJECT_CLEAN}"
  printf 'python=%s\n' "${PYTHON_BIN}"
  printf 'python_version=%s\n' "${PYTHON_VERSION}"
  printf 'robotwin_root=%s\n' "${ROBOTWIN_ROOT}"
  printf 'robotwin_commit=%s\n' "${ROBOTWIN_COMMIT}"
  printf 'stat_json=%s\n' "${STAT_JSON}"
  printf 'gpu=%s\n' "${GPU_NAME}"
  printf 'driver=%s\n' "${GPU_DRIVER}"
  printf 'vulkan_icd=%s\n' "${VULKAN_ICD}"
  printf 'cuda_home=%s\n' "${CUDA_HOME}"
  printf 'free_kib_before_run=%s\n' "${FREE_KIB}"
} >"${OUTPUT_DIR}/preflight.txt"

${PYTHON_BIN} -m pip freeze --all >"${OUTPUT_DIR}/packages.txt"
nvidia-smi -q >"${OUTPUT_DIR}/nvidia-smi.txt"
timeout 30 vulkaninfo --summary >"${OUTPUT_DIR}/vulkan-summary.txt"

{
  printf 'bash scripts/reproduce_stage3.sh'
  printf ' --python %q' "${PYTHON_BIN}"
  printf ' --robotwin-root %q' "${ROBOTWIN_ROOT}"
  printf ' --stat-json %q' "${STAT_JSON}"
  printf ' --output-dir %q' "${OUTPUT_DIR}"
  printf ' --min-free-gib %q' "${MIN_FREE_GIB}"
  ((SKIP_TESTS == 1)) && printf ' --skip-tests'
  ((ALLOW_DIRTY == 1)) && printf ' --allow-dirty'
  printf '\n'
} >"${OUTPUT_DIR}/command.txt"

cd -- "${REPO_ROOT}"

if ((SKIP_TESTS == 0)); then
  "${PYTHON_BIN}" -m pytest -q -p no:cacheprovider \
    tests/test_robotwin_sidecar_adapter.py \
    tests/test_simulator_sidecar.py \
    tests/test_stage3_execution.py \
    tests/test_stage3_reference.py \
    tests/test_stage3_reproducibility.py \
    tests/test_stage3_screening.py \
    tests/test_stage3_workflow.py 2>&1 | tee "${OUTPUT_DIR}/pytest.log"
else
  printf 'Stage 3-specific tests skipped by explicit request.\n' \
    | tee "${OUTPUT_DIR}/pytest.log"
fi

run_phase() {
  local phase="$1"
  "${PYTHON_BIN}" scripts/run_stage3_workflow.py "${phase}" \
    --artifact-root "${OUTPUT_DIR}" \
    --robotwin-root "${ROBOTWIN_ROOT}" \
    --python "${PYTHON_BIN}" \
    --stat-json "${STAT_JSON}" 2>&1 | tee "${OUTPUT_DIR}/${phase}.log"
}

run_phase gate

${PYTHON_BIN} - "${OUTPUT_DIR}/reproducibility_gate.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
tasks = report.get("tasks", {})
if report.get("passed") is not True or len(tasks) != 3:
    raise SystemExit("Stage 3 reproducibility gate did not pass 3/3 tasks")
if any(item.get("passed") is not True or len(item.get("processes", [])) != 5 for item in tasks.values()):
    raise SystemExit("Stage 3 reproducibility gate did not pass all 15 repeats")
PY

run_phase screen
run_phase generate

FINISHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

${PYTHON_BIN} - \
  "${OUTPUT_DIR}" \
  "${REPO_ROOT}/artifacts/smoke_test/stage3/accepted_states.json" \
  "${OUTPUT_DIR}/reproduction_summary.json" \
  "${STARTED_AT}" "${FINISHED_AT}" "${PROJECT_COMMIT}" "${PROJECT_CLEAN}" \
  "${ROBOTWIN_COMMIT}" "${PYTHON_VERSION}" "${SKIP_TESTS}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

(
    output_root,
    published_accepted_path,
    summary_path,
    started_at,
    finished_at,
    project_commit,
    project_clean,
    robotwin_commit,
    python_version,
    skip_tests,
) = sys.argv[1:]

root = Path(output_root)
gate_path = root / "reproducibility_gate.json"
accepted_path = root / "accepted_states.json"
manifest_path = root / "stage3_manifest.json"

gate = json.loads(gate_path.read_text(encoding="utf-8"))
accepted = json.loads(accepted_path.read_text(encoding="utf-8"))
published = json.loads(Path(published_accepted_path).read_text(encoding="utf-8"))
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

tasks = {"adjust_bottle", "stack_blocks_two", "move_can_pot"}
if gate.get("passed") is not True or set(gate.get("tasks", {})) != tasks:
    raise SystemExit("final gate verification failed")
if any(item.get("passed") is not True for item in gate["tasks"].values()):
    raise SystemExit("one or more reproducibility tasks failed")
if accepted.get("status") != "accepted_simulator_states_frozen":
    raise SystemExit("accepted-state screening did not complete")
if set(accepted.get("accepted", {})) != tasks:
    raise SystemExit("screening did not produce exactly three accepted states")

def selection(report):
    return {
        task: (
            int(record["seed"]),
            record["candidate_id"],
            record["A"],
            record["A_prime"],
        )
        for task, record in report["accepted"].items()
    }

if selection(accepted) != selection(published):
    raise SystemExit("reproduced accepted states differ from the published frozen selection")
if manifest.get("status") != "stage3_references_complete_waiting_stage4_approval":
    raise SystemExit("Stage 3 final manifest status is incomplete")
references = manifest.get("references", [])
if manifest.get("reference_count") != 9 or len(references) != 9:
    raise SystemExit("Stage 3 did not produce exactly nine references")
if len({item["reference_id"] for item in references}) != 9:
    raise SystemExit("Stage 3 reference identifiers are not unique")
if any(int(item.get("effective_frames", -1)) != 141 for item in references):
    raise SystemExit("one or more references violates the 141-frame contract")

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

summary = {
    "stage": "stage3_simulator_references",
    "status": "passed",
    "started_at": started_at,
    "finished_at": finished_at,
    "project_commit": project_commit,
    "project_clean": project_clean == "true",
    "robotwin_commit": robotwin_commit,
    "python_version": python_version,
    "stage3_tests_run": skip_tests == "0",
    "reproducibility_tasks_passed": 3,
    "independent_repeats_passed": 15,
    "accepted_states": selection(accepted),
    "accepted_states_match_published": True,
    "reference_count": 9,
    "effective_frames_per_reference": 141,
    "reproducibility_gate_sha256": sha256(gate_path),
    "accepted_states_sha256": sha256(accepted_path),
    "stage3_manifest_sha256": sha256(manifest_path),
    "artifact_root": str(root.resolve()),
}
Path(summary_path).write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY

(
  cd -- "${OUTPUT_DIR}"
  sha256sum \
    accepted_states.json \
    command.txt \
    gate.log \
    nvidia-smi.txt \
    packages.txt \
    preflight.txt \
    pytest.log \
    reproducibility_gate.json \
    reproduction_summary.json \
    screen.log \
    stage3_manifest.json \
    generate.log \
    vulkan-summary.txt >SHA256SUMS
)

trap - ERR
printf '\nStage 3 reproduction PASSED\n'
printf 'Evidence directory: %s\n' "${OUTPUT_DIR}"
printf 'Final manifest: %s\n' "${OUTPUT_DIR}/stage3_manifest.json"
