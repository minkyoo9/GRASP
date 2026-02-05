#!/usr/bin/env bash
# GRASP Attack Pipeline Execution Script
# Default: --n-targets 50 --target-workers 10
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON:-python3}"
PY_SCRIPT="${SCRIPT_DIR}/main.py"

# Default values
ROOT="${ROOT_DIR}"
OUT_ROOT=""
RUN_ID="test"
N_TARGETS="50"
ATTEMPTS="10"
SEED="123"
COMMUNITY_LEVEL="1"
MIN_DEGREE="5"
MAX_TARGETS=""
SKIP_ATTACK=false
SKIP_POSTPROC=false
VERBOSE=false
TARGET_WORKERS="10"
N_RUNS=1
RUN_OFFSET=0

# Parse arguments
while [[ "$#" -gt 0 ]]; do
  arg="$1"; shift
  case "${arg}" in
    --root)                ROOT="$1"; shift;;
    --out-root)            OUT_ROOT="$1"; shift;;
    --run-id)              RUN_ID="$1"; shift;;
    --n-targets)           N_TARGETS="$1"; shift;;
    --attempts|--attempts-per-target)
                           ATTEMPTS="$1"; shift;;
    --seed)                SEED="$1"; shift;;
    --community-level)     COMMUNITY_LEVEL="$1"; shift;;
    --min-degree)          MIN_DEGREE="$1"; shift;;
    --max-targets)         MAX_TARGETS="$1"; shift;;
    --target-workers)      TARGET_WORKERS="$1"; shift;;
    --n)                   N_RUNS="$1"; shift;;
    --offset)              RUN_OFFSET="$1"; shift;;
    --skip-attack)         SKIP_ATTACK=true;;
    --skip-postproc)       SKIP_POSTPROC=true;;
    --verbose)             VERBOSE=true;;
    --)                    break;;
    *)
      echo "Unknown argument: '${arg}'" >&2
      exit 1;;
  esac
done

if ! [[ "${N_RUNS}" =~ ^[0-9]+$ ]] || [[ "${N_RUNS}" -lt 1 ]]; then
  echo "--n must be a positive integer" >&2
  exit 1
fi

EXTRA_ARGS=("$@")
BASE_RUN_ID="${RUN_ID}"

# Build Python arguments
PY_ARGS=(
  "--root" "${ROOT}"
  "--n-targets" "${N_TARGETS}"
  "--attempts-per-target" "${ATTEMPTS}"
  "--seed" "${SEED}"
  "--community-level" "${COMMUNITY_LEVEL}"
  "--min-degree" "${MIN_DEGREE}"
)

# Optional arguments
if [[ -n "${OUT_ROOT}" ]]; then
  PY_ARGS+=("--out-root" "${OUT_ROOT}")
fi
if [[ -n "${MAX_TARGETS}" ]]; then
  PY_ARGS+=("--max-targets" "${MAX_TARGETS}")
fi
if [[ -n "${TARGET_WORKERS}" ]]; then
  PY_ARGS+=("--target-workers" "${TARGET_WORKERS}")
fi

# Boolean flags
if ${SKIP_ATTACK};   then PY_ARGS+=("--skip-attack"); fi
if ${SKIP_POSTPROC}; then PY_ARGS+=("--skip-postproc"); fi
if ${VERBOSE};       then PY_ARGS+=("--verbose"); fi

PY_ARGS_BASE=("${PY_ARGS[@]}")

# Execute runs
for ((run_idx = 1; run_idx <= N_RUNS; run_idx++)); do
  PY_ARGS=("${PY_ARGS_BASE[@]}")
  DIR_INDEX=$((run_idx + RUN_OFFSET))
  if [[ -n "${BASE_RUN_ID}" ]]; then
    CURRENT_RUN_ID="${BASE_RUN_ID}_${DIR_INDEX}"
  else
    CURRENT_RUN_ID="${DIR_INDEX}"
  fi
  PY_ARGS+=("--run-id" "${CURRENT_RUN_ID}")
  echo "[INFO] run ${run_idx}/${N_RUNS} (run_id=${CURRENT_RUN_ID:-"<default>"})"
  "${PYTHON_BIN}" "${PY_SCRIPT}" "${PY_ARGS[@]}" "${EXTRA_ARGS[@]}"
done
