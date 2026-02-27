#!/usr/bin/env bash

# Keep strict mode when executed directly, but do not mutate caller shell options
# when sourced (common usage: `source scripts/pyflex_env.sh softgym`).
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  set -euo pipefail
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPREAD_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET="${1:-softgym}" # softgym | root
BUILD_PREF="${2:-stable}" # stable | user
if [[ "$TARGET" == "softgym" ]]; then
  PYFLEXROOT="${SPREAD_ROOT}/softgym/PyFleX"
  OTHER_PYFLEXROOT="${SPREAD_ROOT}/PyFleX"
elif [[ "$TARGET" == "root" ]]; then
  PYFLEXROOT="${SPREAD_ROOT}/PyFleX"
  OTHER_PYFLEXROOT="${SPREAD_ROOT}/softgym/PyFleX"
else
  echo "[pyflex-env][ERROR] target must be 'softgym' or 'root'" >&2
  return 1 2>/dev/null || exit 1
fi

BUILD_DIR=""
if [[ "$BUILD_PREF" == "user" ]]; then
  if [[ -d "${PYFLEXROOT}/bindings/build_${USER}" ]]; then
    BUILD_DIR="${PYFLEXROOT}/bindings/build_${USER}"
  elif [[ -d "${PYFLEXROOT}/bindings/build" ]]; then
    BUILD_DIR="${PYFLEXROOT}/bindings/build"
  fi
elif [[ "$BUILD_PREF" == "stable" ]]; then
  if [[ -d "${PYFLEXROOT}/bindings/build" ]]; then
    BUILD_DIR="${PYFLEXROOT}/bindings/build"
  elif [[ -d "${PYFLEXROOT}/bindings/build_${USER}" ]]; then
    BUILD_DIR="${PYFLEXROOT}/bindings/build_${USER}"
  fi
else
  echo "[pyflex-env][ERROR] build preference must be 'stable' or 'user'" >&2
  return 1 2>/dev/null || exit 1
fi
if [[ -z "${BUILD_DIR}" ]]; then
  echo "[pyflex-env][ERROR] no build dir found under ${PYFLEXROOT}/bindings" >&2
  return 1 2>/dev/null || exit 1
fi

SDL_LIB_DIR="${PYFLEXROOT}/external/SDL2-2.0.4/lib/x64"

clean_colon_list() {
  local input="${1:-}"
  shift || true
  local -a drop_prefixes=("$@")
  local -a parts
  local -a kept
  local part
  local drop
  IFS=':' read -r -a parts <<< "${input}"
  for part in "${parts[@]}"; do
    [[ -z "${part}" ]] && continue
    drop=0
    for pref in "${drop_prefixes[@]}"; do
      [[ -z "${pref}" ]] && continue
      if [[ "${part}" == "${pref}" || "${part}" == "${pref}/"* ]]; then
        drop=1
        break
      fi
    done
    [[ "${drop}" -eq 0 ]] && kept+=("${part}")
  done
  (IFS=':'; echo "${kept[*]}")
}

DROP_BUILD_USER="${OTHER_PYFLEXROOT}/bindings/build_${USER}"
DROP_BUILD="${OTHER_PYFLEXROOT}/bindings/build"
DROP_SDL="${OTHER_PYFLEXROOT}/external/SDL2-2.0.4/lib/x64"

PYTHONPATH_CLEAN="$(clean_colon_list "${PYTHONPATH:-}" "${DROP_BUILD_USER}" "${DROP_BUILD}")"
LD_LIBRARY_PATH_CLEAN="$(clean_colon_list "${LD_LIBRARY_PATH:-}" "${DROP_BUILD_USER}" "${DROP_BUILD}" "${DROP_SDL}")"
export PYFLEXROOT
export PYTHONPATH="${BUILD_DIR}${PYTHONPATH_CLEAN:+:${PYTHONPATH_CLEAN}}"
# Keep bundled SDL first to avoid ABI mismatch with system SDL.
export LD_LIBRARY_PATH="${SDL_LIB_DIR}:${BUILD_DIR}:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH_CLEAN:+:${LD_LIBRARY_PATH_CLEAN}}"
if [[ -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 ]]; then
  export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libcuda.so.1${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export EGL_DEVICE_ID="${EGL_DEVICE_ID:-0}"
if [[ "${BUILD_PREF}" == "user" ]]; then
  export PYFLEX_PREFER_USER_BUILD=1
else
  unset PYFLEX_PREFER_USER_BUILD
fi

# Safety default: clear runtime render override knobs unless explicitly kept.
# This avoids accidental headless+render GL crashes from stale shell env.
if [[ "${KEEP_FLEX_OVERRIDES:-0}" != "1" ]]; then
  unset FLEX_ALLOW_RUNTIME_RENDER_OVERRIDE
  unset FLEX_ALLOW_GRANULAR_GL
  unset FLEX_HEADLESS
  unset FLEX_RENDER
  unset FLEX_FORCE_GRANULAR_SAFE
  unset FLEX_SKIP_PYFLEX_CLEAN
fi

echo "[pyflex-env] target=${TARGET}"
echo "[pyflex-env] build_pref=${BUILD_PREF}"
echo "[pyflex-env] PYTHONPATH head=${BUILD_DIR}"
