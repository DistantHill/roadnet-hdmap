#!/usr/bin/env bash
# Helper script to manually create a dedicated virtual environment on Linux.
#
# Python 3.11 is used by default for broad Linux wheel compatibility with open3d & torch.
# Usage:
#   bash scripts/create_dedicated_venv.sh            # default: uv + Python 3.11
#   bash scripts/create_dedicated_venv.sh 3.12       # override Python version
#   ENV_TOOL=mamba bash scripts/create_dedicated_venv.sh

set -euo pipefail

PY_VER="${1:-3.11}"
ENV_TOOL="${ENV_TOOL:-uv}"
ENV_NAME="${ENV_NAME:-crowdsourced-map}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
MAMBA_BIN="${MAMBA_BIN:-$(command -v mamba || true)}"

cd "${PROJECT_ROOT}"
echo "Project root: ${PROJECT_ROOT}"

case "${ENV_TOOL}" in
  uv)
    if [[ ! -x "${UV_BIN}" ]]; then
      UV_BIN="$(command -v uv)"
    fi
    "${UV_BIN}" venv --python "${PY_VER}" .venv
    "${UV_BIN}" pip install --python .venv/bin/python -r requirements.txt
    "${UV_BIN}" pip install --python .venv/bin/python -e . --no-deps
    echo
    echo "Done! Activate with: source .venv/bin/activate"
    ;;
  mamba|conda)
    if [[ ! -x "${MAMBA_BIN}" ]]; then
      MAMBA_BIN="$(command -v "${ENV_TOOL}")"
    fi
    "${MAMBA_BIN}" create -n "${ENV_NAME}" "python=${PY_VER}" -y
    "${MAMBA_BIN}" run -n "${ENV_NAME}" pip install -r requirements.txt
    "${MAMBA_BIN}" run -n "${ENV_NAME}" pip install -e . --no-deps
    echo
    echo "Done! Activate with: ${ENV_TOOL} activate ${ENV_NAME}"
    ;;
  *)
    echo "Unsupported ENV_TOOL=${ENV_TOOL}. Use uv, mamba, or conda." >&2
    exit 1
    ;;
esac
