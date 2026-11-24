#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/../.venv}"
PYTHON_BIN="$VENV_DIR/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python not found: $PYTHON_BIN" >&2
  exit 2
fi

NVIDIA_ROOT="$VENV_DIR/lib/python3.11/site-packages/nvidia"
if [[ ! -d "$NVIDIA_ROOT" ]]; then
  echo "NVIDIA runtime packages not found under: $NVIDIA_ROOT" >&2
  exit 2
fi

NVIDIA_LIBRARY_PATH="$(find "$NVIDIA_ROOT" -mindepth 2 -maxdepth 2 -type d -name lib -print | sort | paste -sd: -)"
if [[ -z "$NVIDIA_LIBRARY_PATH" ]]; then
  echo "No NVIDIA library directories found under: $NVIDIA_ROOT" >&2
  exit 2
fi

export LD_LIBRARY_PATH="$NVIDIA_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TF_DETERMINISTIC_OPS="${TF_DETERMINISTIC_OPS:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

cd "$PROJECT_DIR"
exec "$PYTHON_BIN" "$@"

