#!/usr/bin/env bash
# Helper to package and push phong-3d Kaggle kernels (handles KGAT_ tokens cleanly).
# Usage:
#   bash phong-3d/kernel/run_kaggle.sh build-all [kaggle_user]
#   bash phong-3d/kernel/run_kaggle.sh push photos [kaggle_user]
#   bash phong-3d/kernel/run_kaggle.sh push others-try [kaggle_user]
#   bash phong-3d/kernel/run_kaggle.sh push others-full [kaggle_user]
#   bash phong-3d/kernel/run_kaggle.sh push glass-try [kaggle_user]
#   bash phong-3d/kernel/run_kaggle.sh push glass-full [kaggle_user]
#   bash phong-3d/kernel/run_kaggle.sh pull <slug> <out_dir>
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${REPO_ROOT}/do-sau/.venv/bin/python"
KAGGLE_BIN="${REPO_ROOT}/do-sau/.venv/bin/kaggle"
BUILD="${REPO_ROOT}/phong-3d/kernel/build.py"
WORK="/tmp/phong_3d_kaggle"

run_kaggle() {
  if [[ -n "${KAGGLE_KEY:-}" && "${KAGGLE_KEY}" == KGAT_* ]]; then
    KAGGLE_API_TOKEN="${KAGGLE_KEY}" KAGGLE_KEY="" "${KAGGLE_BIN}" "$@"
  else
    "${KAGGLE_BIN}" "$@"
  fi
}

CMD="${1:-build-all}"
OWNER="${3:-${KAGGLE_USERNAME:-kinhmaymo}}"

case "${CMD}" in
  build-all)
    OWNER="${2:-${KAGGLE_USERNAME:-kinhmaymo}}"
    mkdir -p "${WORK}"
    "${PY}" "${BUILD}" photos "${WORK}/photos" "${OWNER}/phong-3d-photos"
    "${PY}" "${BUILD}" others "${WORK}/others-try" "${OWNER}/phong-3d-others-try" try "from=${OWNER}/phong-3d-photos"
    "${PY}" "${BUILD}" others "${WORK}/others-full" "${OWNER}/phong-3d-others-full" "from=${OWNER}/phong-3d-photos"
    "${PY}" "${BUILD}" glass_train "${WORK}/glass-try" "${OWNER}/do-sau-glass-train-try" try
    "${PY}" "${BUILD}" glass_train "${WORK}/glass-full" "${OWNER}/do-sau-glass-train-full"
    echo "Packaged kernels into ${WORK}/ for owner=${OWNER}:"
    ls -la "${WORK}"
    ;;
  push)
    TARGET="${2:?Specify target: photos|others-try|others-full|glass-try|glass-full}"
    mkdir -p "${WORK}"
    case "${TARGET}" in
      photos)
        "${PY}" "${BUILD}" photos "${WORK}/photos" "${OWNER}/phong-3d-photos"
        run_kaggle kernels push -p "${WORK}/photos"
        ;;
      others-try)
        "${PY}" "${BUILD}" others "${WORK}/others-try" "${OWNER}/phong-3d-others-try" try "from=${OWNER}/phong-3d-photos"
        run_kaggle kernels push -p "${WORK}/others-try" --accelerator NvidiaTeslaT4
        ;;
      others-full)
        "${PY}" "${BUILD}" others "${WORK}/others-full" "${OWNER}/phong-3d-others-full" "from=${OWNER}/phong-3d-photos"
        run_kaggle kernels push -p "${WORK}/others-full" --accelerator NvidiaTeslaT4
        ;;
      glass-try)
        "${PY}" "${BUILD}" glass_train "${WORK}/glass-try" "${OWNER}/do-sau-glass-train-try" try
        run_kaggle kernels push -p "${WORK}/glass-try" --accelerator NvidiaTeslaT4
        ;;
      glass-full)
        "${PY}" "${BUILD}" glass_train "${WORK}/glass-full" "${OWNER}/do-sau-glass-train-full"
        run_kaggle kernels push -p "${WORK}/glass-full" --accelerator NvidiaTeslaT4
        ;;
      *)
        echo "Unknown push target: ${TARGET}" >&2
        exit 1
        ;;
    esac
    ;;
  pull)
    SLUG="${2:?Specify owner/slug}"
    OUT_DIR="${3:-/tmp/kaggle_out}"
    mkdir -p "${OUT_DIR}"
    run_kaggle kernels status "${SLUG}"
    run_kaggle kernels output "${SLUG}" -p "${OUT_DIR}"
    ;;
  *)
    echo "Usage: $0 {build-all|push <target>|pull <slug> <out_dir>}" >&2
    exit 1
    ;;
esac
