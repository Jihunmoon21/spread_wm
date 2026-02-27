#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/logs"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/granular_${TS}.log"
PID_FILE="${LOG_DIR}/granular_${TS}.pid"

mkdir -p "${LOG_DIR}"

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate spread

cd "${ROOT_DIR}"
unset PYTHONPATH
source "${ROOT_DIR}/scripts/pyflex_env.sh" softgym
unset FLEX_ALLOW_GRANULAR_GL

ulimit -c unlimited || true
export PYTHONFAULTHANDLER=1
export WANDB_MODE=disabled

CMD=(
  python -u plan.py
  env=granular_env
  n_evals=1
  +environment.object_name=granular
  "$@"
)

echo "[safe-run] log: ${LOG_FILE}"
echo "[safe-run] cmd: ${CMD[*]}"

nohup "${CMD[@]}" >"${LOG_FILE}" 2>&1 &
echo $! > "${PID_FILE}"

echo "[safe-run] started pid=$(cat "${PID_FILE}")"
echo "[safe-run] tail -f ${LOG_FILE}"
