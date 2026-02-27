#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPREAD_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET="softgym"           # softgym | root
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="spread"
MODE="all"                 # build | verify | all
RUN_PLAN=0
RUN_GRANULAR_PLAN=0
PLAN_ARGS=()
BUILD_DIR=""

usage() {
  cat <<'EOF'
Usage:
  ./scripts/pyflex_oneclick.sh [options] [-- <plan overrides...>]

Options:
  --target <softgym|root>      PyFleX source location (default: softgym)
  --conda-root <path>          Conda root path (default: $CONDA_ROOT or ~/miniconda3)
  --conda-env <name>           Conda env name (default: spread)
  --mode <build|verify|all>    Action mode (default: all)
  --build-dir <path>           Build directory path (default: bindings/build_$USER)
  --run-plan                   Run plan.py after successful verify
  --run-granular-plan          Run granular_plan.py after successful verify
  -h, --help                   Show this help

Examples:
  ./scripts/pyflex_oneclick.sh
  ./scripts/pyflex_oneclick.sh --target softgym --conda-env spread-docker
  ./scripts/pyflex_oneclick.sh --run-plan -- model_name=2025-11-03/granular_dinov2 n_evals=1 planner=mpc_cem goal_source=random_state env=granular_env
EOF
}

log() {
  printf '\n[pyflex-oneclick] %s\n' "$*"
}

die() {
  printf '\n[pyflex-oneclick][ERROR] %s\n' "$*" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      TARGET="${2:-}"
      shift 2
      ;;
    --conda-root)
      CONDA_ROOT="${2:-}"
      shift 2
      ;;
    --conda-env)
      CONDA_ENV="${2:-}"
      shift 2
      ;;
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --build-dir)
      BUILD_DIR="${2:-}"
      shift 2
      ;;
    --run-plan)
      RUN_PLAN=1
      shift
      ;;
    --run-granular-plan)
      RUN_GRANULAR_PLAN=1
      shift
      ;;
    --)
      shift
      PLAN_ARGS=("$@")
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1"
      ;;
  esac
done

[[ "$TARGET" == "root" || "$TARGET" == "softgym" ]] || die "--target must be root or softgym"
[[ "$MODE" == "build" || "$MODE" == "verify" || "$MODE" == "all" ]] || die "--mode must be build, verify, or all"

if [[ "$TARGET" == "root" ]]; then
  PYFLEXROOT="${SPREAD_ROOT}/PyFleX"
else
  PYFLEXROOT="${SPREAD_ROOT}/softgym/PyFleX"
fi

if [[ -z "$BUILD_DIR" ]]; then
  PYFLEX_BUILD_DIR="${PYFLEXROOT}/bindings/build_${USER}"
else
  PYFLEX_BUILD_DIR="$BUILD_DIR"
fi
SDL_LIB_DIR="${PYFLEXROOT}/external/SDL2-2.0.4/lib/x64"

[[ -d "$PYFLEXROOT/bindings" ]] || die "PyFleX bindings dir not found: $PYFLEXROOT/bindings"
[[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]] || die "conda.sh not found at ${CONDA_ROOT}/etc/profile.d/conda.sh"

# shellcheck disable=SC1090
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
# Some conda deactivate hooks reference unset backup vars; temporarily disable nounset.
set +u
if [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
  conda activate "$CONDA_ENV" || die "Failed to activate conda env: $CONDA_ENV"
fi
set -u

export PYFLEXROOT
export PYTHONPATH="${PYFLEX_BUILD_DIR}"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${SDL_LIB_DIR}:${LD_LIBRARY_PATH:-}"
if [[ -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 ]]; then
  export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libcuda.so.1${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export EGL_DEVICE_ID="${EGL_DEVICE_ID:-0}"

build_pyflex() {
  log "Building PyFleX from: $PYFLEXROOT"
  mkdir -p "${PYFLEX_BUILD_DIR}"
  cd "${PYFLEX_BUILD_DIR}"
  rm -rf ./*

  local pybind11_cmake
  local py_ver
  py_ver="$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")"
  pybind11_cmake="$(python -c "import pybind11; print(pybind11.get_cmake_dir())" 2>/dev/null || true)"
  if [[ -n "$pybind11_cmake" ]]; then
    cmake -Dpybind11_DIR="$pybind11_cmake" -DPYBIND11_PYTHON_VERSION="$py_ver" "${PYFLEXROOT}/bindings"
  else
    cmake -DPYBIND11_PYTHON_VERSION="$py_ver" "${PYFLEXROOT}/bindings"
  fi
  make -j"$(nproc)"
  log "Build complete under: ${PYFLEX_BUILD_DIR} (py_ver=${py_ver})"
}

verify_pyflex() {
  log "Verifying pyflex import + init + clean"
  cd "$SPREAD_ROOT"
  python - <<'PY'
import pyflex

print("pyflex.__file__:", pyflex.__file__)
print("pyflex.init doc:", pyflex.init.__doc__)
print("pyflex.set_scene doc:", pyflex.set_scene.__doc__)

init_doc = pyflex.init.__doc__ or ""
try:
    if "arg0: bool" in init_doc:
        # Safer default in headless verify: do not force EGL rendering.
        pyflex.init(True, False, 224, 224)
    else:
        pyflex.init()
except Exception as e:
    print("VERIFY_FAIL init exception:", repr(e))
    raise

if hasattr(pyflex, "clean"):
    pyflex.clean()
print("VERIFY_OK")
PY
}

run_plan_py() {
  log "Running plan.py"
  cd "$SPREAD_ROOT"
  if [[ ${#PLAN_ARGS[@]} -eq 0 ]]; then
    PLAN_ARGS=(
      "model_name=2025-11-03/granular_dinov2"
      "n_evals=1"
      "planner=mpc_cem"
      "goal_source=random_state"
      "env=granular_env"
    )
  fi
  python plan.py "${PLAN_ARGS[@]}"
}

run_granular_plan_py() {
  log "Running granular_plan.py"
  cd "$SPREAD_ROOT"
  if [[ ${#PLAN_ARGS[@]} -eq 0 ]]; then
    PLAN_ARGS=("env=granular" "n_evals=1")
  fi
  python granular_plan.py "${PLAN_ARGS[@]}"
}

log "Config target=${TARGET} mode=${MODE} conda_env=${CONDA_ENV}"
log "PYFLEXROOT=${PYFLEXROOT}"

case "$MODE" in
  build)
    build_pyflex
    ;;
  verify)
    verify_pyflex
    ;;
  all)
    build_pyflex
    verify_pyflex
    ;;
esac

if [[ "$RUN_PLAN" -eq 1 ]]; then
  run_plan_py
fi

if [[ "$RUN_GRANULAR_PLAN" -eq 1 ]]; then
  run_granular_plan_py
fi

log "Done"
