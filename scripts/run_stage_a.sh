#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p runs

PIPELINE_LOG="runs/A_STAGE_PIPELINE.log"
STATUS_FILE="runs/A_STAGE_STATUS.txt"
exec > >(tee -a "$PIPELINE_LOG") 2>&1

run_one() {
  local run_name="$1"
  local optimizer="$2"
  local run_dir="runs/$run_name"
  local resume_args=()

  if [[ -f "$run_dir/COMPLETED.json" ]]; then
    echo "$(date --iso-8601=seconds) SKIP already complete: $run_name"
    return 0
  fi
  if [[ -d "$run_dir" ]]; then
    if [[ -d "$run_dir/training_backup" ]]; then
      resume_args=(--resume)
      echo "$(date --iso-8601=seconds) RESUME: $run_name"
    else
      echo "$(date --iso-8601=seconds) STOP: existing non-resumable directory $run_dir" >&2
      return 2
    fi
  fi

  printf '%s\n' "$run_name" > "$STATUS_FILE"
  echo "$(date --iso-8601=seconds) START: $run_name optimizer=$optimizer"
  ./scripts/run_gpu.sh train.py \
    --protocol reproduction \
    --optimizer "$optimizer" \
    --learning-rate 0.001 \
    --seed 42 \
    --epochs 50 \
    --batch-size 30 \
    --run-name "$run_name" \
    "${resume_args[@]}"
  echo "$(date --iso-8601=seconds) COMPLETE: $run_name"
}

echo "$(date --iso-8601=seconds) Stage A pipeline launched"
run_one A1-adam-seed42 adam
run_one A2-sgd-seed42 sgd
run_one A3-rmsprop-seed42 rmsprop
printf '%s\n' "ALL_COMPLETE" > "$STATUS_FILE"
echo "$(date --iso-8601=seconds) Stage A pipeline complete"

