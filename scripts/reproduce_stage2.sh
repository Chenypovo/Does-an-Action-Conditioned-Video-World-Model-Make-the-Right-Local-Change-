#!/usr/bin/env bash
set -Eeuo pipefail

export LC_ALL=C
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

PINNED_BWM_COMMIT="44acfd1b06f35f365f02f7bb2fc5da6beafcd6bc"
DEFAULT_PYTHON="/root/autodl-tmp/stage1/envs/bwm/bin/python"
DEFAULT_FIXTURE_DIR="/root/autodl-tmp/stage2/fixtures"
DEFAULT_BWM_ROOT="/root/autodl-tmp/stage1/upstreams/boundless-world-model"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${STAGE2_PYTHON:-${DEFAULT_PYTHON}}"
FIXTURE_DIR="${STAGE2_FIXTURE_DIR:-${DEFAULT_FIXTURE_DIR}}"
BWM_ROOT="${STAGE2_BWM_ROOT:-${DEFAULT_BWM_ROOT}}"
OUTPUT_DIR=""
SKIP_TESTS=0
ALLOW_DIRTY=0

usage() {
  cat <<'EOF'
Usage: bash scripts/reproduce_stage2.sh [options]

Reproduce the CPU-only Stage 2 conversion and alignment gate.

Options:
  --python PATH        Python 3.10 interpreter with .[audit,test] installed
  --fixture-dir PATH   Directory containing episode40/41/42.hdf5
  --bwm-root PATH      Pinned boundless-world-model checkout
  --output-dir PATH    New result directory (default: timestamped under /tmp)
  --skip-tests         Skip the 47 Stage 2-specific pytest cases
  --allow-dirty        Permit a dirty project checkout (development only)
  -h, --help           Show this help

Environment equivalents:
  STAGE2_PYTHON, STAGE2_FIXTURE_DIR, STAGE2_BWM_ROOT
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
    --fixture-dir)
      require_value "$1" "${2:-}"
      FIXTURE_DIR="$2"
      shift 2
      ;;
    --bwm-root)
      require_value "$1" "${2:-}"
      BWM_ROOT="$2"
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
[[ -d "${FIXTURE_DIR}" ]] || fail "fixture directory is missing: ${FIXTURE_DIR}"
[[ -d "${BWM_ROOT}/.git" || -f "${BWM_ROOT}/.git" ]] || \
  fail "BWM root is not a Git checkout: ${BWM_ROOT}"

PYTHON_BIN="$(cd -- "$(dirname -- "${PYTHON_BIN}")" && pwd)/$(basename -- "${PYTHON_BIN}")"
FIXTURE_DIR="$(cd -- "${FIXTURE_DIR}" && pwd)"
BWM_ROOT="$(cd -- "${BWM_ROOT}" && pwd)"

if [[ -z "${OUTPUT_DIR}" ]]; then
  OUTPUT_DIR="/tmp/stage2-reproduction-$(date -u +%Y%m%dT%H%M%SZ)-$$"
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
  'import h5py, imageio, numpy, pyarrow, PIL, pytest, transforms3d, yaml' || \
  fail "Python dependencies are incomplete; install -e '.[audit,test]'"

BWM_COMMIT="$(git -C "${BWM_ROOT}" rev-parse HEAD)"
[[ "${BWM_COMMIT}" == "${PINNED_BWM_COMMIT}" ]] || \
  fail "BWM commit mismatch: expected ${PINNED_BWM_COMMIT}, found ${BWM_COMMIT}"

check_sha256() {
  local expected="$1"
  local path="$2"
  [[ -f "${path}" ]] || fail "required input is missing: ${path}"
  local actual
  actual="$(sha256sum -- "${path}" | awk '{print $1}')"
  [[ "${actual}" == "${expected}" ]] || \
    fail "SHA256 mismatch for ${path}: expected ${expected}, found ${actual}"
}

check_sha256 "5d776a13e619eb1c323e70e50d4318f8619ba562f6701bbdbf2dc6130e836236" \
  "${REPO_ROOT}/configs/smoke_test.yaml"
check_sha256 "b2f6440ad6ab0f9d34f93a68731aeda59ce79dba3fe6a275d03f930dcd86e813" \
  "${REPO_ROOT}/pyproject.toml"
check_sha256 "541ffa4b210d812389396554481571355dab6ad11cbd18f840b3f6aa8f67ef73" \
  "${REPO_ROOT}/scripts/validate_stage2_gate.py"
check_sha256 "92ebc0a66d78834e8c66d3eb33590be38a684d8678bb3ac803c87622ca184964" \
  "${REPO_ROOT}/src/bwm_smoke/__init__.py"
check_sha256 "f2e191082915b2a0d67bc7ca1756a7e28044106ba3ed79baa39e8f394cb8c47b" \
  "${REPO_ROOT}/src/bwm_smoke/alignment.py"
check_sha256 "62b873541544e13ab78965b776dbfd3cae2de1c26f1c25a6e2722825453ebcc1" \
  "${REPO_ROOT}/src/bwm_smoke/conversion.py"
check_sha256 "4f28ae9996139ec889474b953c310355b02deee3b3fb325e1b846be997ffad30" \
  "${REPO_ROOT}/src/bwm_smoke/history.py"
check_sha256 "f0b911eeb5e54b69679062f022dab937bb45f3a9d148a523f392d02d02262064" \
  "${REPO_ROOT}/src/bwm_smoke/rollout.py"
check_sha256 "daed9c48edd5f345b733ef96bee8215958d4f606d05842616f9c14b6a54b58ba" \
  "${REPO_ROOT}/tests/test_alignment.py"
check_sha256 "e4e717d75980cc34e29f18077fb5adb9d7008404aa2d612a03456de164255abb" \
  "${REPO_ROOT}/tests/test_conversion.py"
check_sha256 "24a221193dd5a21f9f3e336b08c22dc6b5f621660fc5a20f9bf28e1e3721d1dc" \
  "${REPO_ROOT}/tests/test_history.py"
check_sha256 "bf9fc873bef350640c8e78699f4a3b8a514fc24d33e2e013183324315b3ef188" \
  "${REPO_ROOT}/tests/test_rollout.py"

check_sha256 "a872ec1d6dc3b3b29a9ec707dbb968582e2d01eada2c7f37faef0a4c73722c12" \
  "${FIXTURE_DIR}/episode40.hdf5"
check_sha256 "3724e586fdd07da0754c0848f850b00bc7f8575c51a20a855c1fdd67b4cbe70c" \
  "${FIXTURE_DIR}/episode41.hdf5"
check_sha256 "97e4c841b6eaded301725c9100ce6d3b821d6746024c523e60f8760ea2768619" \
  "${FIXTURE_DIR}/episode42.hdf5"

check_sha256 "9444fb238e9e17784f29ca4f0b03f8c127a54d2dbe3a5816c3c15e80f0d358e7" \
  "${BWM_ROOT}/demo/adjust_bottle/videos/chunk-000/episode_000040.mp4"
check_sha256 "b144b5e0a8269ac83cf0d0e450a70f33969d8f2ba4a68e45ea7f436abe391406" \
  "${BWM_ROOT}/demo/adjust_bottle/videos/chunk-000/episode_000041.mp4"
check_sha256 "da297c185879151db54c58b3503919f9ca5a3216f79ab91c0d02b9b2ed1ae49f" \
  "${BWM_ROOT}/demo/adjust_bottle/videos/chunk-000/episode_000042.mp4"

check_sha256 "529eee997f345a0b4321e48689027a442821480909c37177111623ffee36627b" \
  "${BWM_ROOT}/demo/adjust_bottle/data/chunk-000/episode_000040.parquet"
check_sha256 "d867e122475614a54cacadf67f64676b7e430a4e94db19e98c81be47ff548a80" \
  "${BWM_ROOT}/demo/adjust_bottle/data/chunk-000/episode_000041.parquet"
check_sha256 "4e68a20c3c1cb9302d52bdf6e421bc0fc31c30259fec1f05a512201ec878dfa1" \
  "${BWM_ROOT}/demo/adjust_bottle/data/chunk-000/episode_000042.parquet"
check_sha256 "77bd14fad80f855a28bb6767e379aac44660a1a588568ed0a2f8f2806a68c06c" \
  "${BWM_ROOT}/demo/stat.json"

mkdir -p -- "${OUTPUT_DIR}"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

{
  printf 'stage=stage2_eef_conversion_alignment\n'
  printf 'started_at=%s\n' "${STARTED_AT}"
  printf 'project_root=%s\n' "${REPO_ROOT}"
  printf 'project_commit=%s\n' "${PROJECT_COMMIT}"
  printf 'project_clean=%s\n' "${PROJECT_CLEAN}"
  printf 'python=%s\n' "${PYTHON_BIN}"
  printf 'python_version=%s\n' "${PYTHON_VERSION}"
  printf 'fixture_dir=%s\n' "${FIXTURE_DIR}"
  printf 'bwm_root=%s\n' "${BWM_ROOT}"
  printf 'bwm_commit=%s\n' "${BWM_COMMIT}"
  printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES}"
} >"${OUTPUT_DIR}/preflight.txt"

"${PYTHON_BIN}" -m pip freeze --all >"${OUTPUT_DIR}/packages.txt"

{
  printf 'bash scripts/reproduce_stage2.sh'
  printf ' --python %q' "${PYTHON_BIN}"
  printf ' --fixture-dir %q' "${FIXTURE_DIR}"
  printf ' --bwm-root %q' "${BWM_ROOT}"
  printf ' --output-dir %q' "${OUTPUT_DIR}"
  ((SKIP_TESTS == 1)) && printf ' --skip-tests'
  ((ALLOW_DIRTY == 1)) && printf ' --allow-dirty'
  printf '\n'
} >"${OUTPUT_DIR}/command.txt"

cd -- "${REPO_ROOT}"

if ((SKIP_TESTS == 0)); then
  "${PYTHON_BIN}" -m pytest -q -p no:cacheprovider \
    tests/test_alignment.py \
    tests/test_conversion.py \
    tests/test_history.py \
    tests/test_rollout.py 2>&1 | tee "${OUTPUT_DIR}/pytest.log"
else
  printf 'Stage 2-specific tests skipped by explicit request.\n' \
    | tee "${OUTPUT_DIR}/pytest.log"
fi

REPORT_PATH="${OUTPUT_DIR}/stage2_gate_report.json"
"${PYTHON_BIN}" scripts/validate_stage2_gate.py \
  --robotwin-fixture-dir "${FIXTURE_DIR}" \
  --bwm-root "${BWM_ROOT}" \
  --output "${REPORT_PATH}" 2>&1 | tee "${OUTPUT_DIR}/gate.log"

FINISHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

"${PYTHON_BIN}" - "${REPORT_PATH}" "${OUTPUT_DIR}/reproduction_summary.json" \
  "${STARTED_AT}" "${FINISHED_AT}" "${PROJECT_COMMIT}" "${PROJECT_CLEAN}" \
  "${BWM_COMMIT}" "${PYTHON_VERSION}" "${SKIP_TESTS}" <<'PY'
import json
import sys
from pathlib import Path

(
    report_path,
    summary_path,
    started_at,
    finished_at,
    project_commit,
    project_clean,
    bwm_commit,
    python_version,
    skip_tests,
) = sys.argv[1:]

report = json.loads(Path(report_path).read_text(encoding="utf-8"))
check_count = len(report.get("checks", []))
if report.get("overall_pass") is not True or check_count != 122:
    raise SystemExit(
        f"gate report is not the expected pass: "
        f"overall_pass={report.get('overall_pass')!r}, checks={check_count}"
    )

summary = {
    "stage": "stage2_eef_conversion_alignment",
    "status": "passed",
    "started_at": started_at,
    "finished_at": finished_at,
    "project_commit": project_commit,
    "project_clean": project_clean == "true",
    "bwm_commit": bwm_commit,
    "python_version": python_version,
    "stage2_tests_run": skip_tests == "0",
    "gate_overall_pass": True,
    "required_checks_passed": check_count,
    "gate_report": str(Path(report_path).resolve()),
}
Path(summary_path).write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY

(
  cd -- "${OUTPUT_DIR}"
  sha256sum \
    command.txt \
    gate.log \
    packages.txt \
    preflight.txt \
    pytest.log \
    reproduction_summary.json \
    stage2_gate_report.json >SHA256SUMS
)

printf '\nStage 2 reproduction PASSED\n'
printf 'Evidence directory: %s\n' "${OUTPUT_DIR}"
printf 'Gate report: %s\n' "${REPORT_PATH}"
