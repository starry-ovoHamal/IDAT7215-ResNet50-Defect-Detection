#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p runs

PIPELINE_LOG="runs/B_STAGE_PIPELINE.log"
STATUS_FILE="runs/B_STAGE_STATUS.txt"
exec > >(tee -a "$PIPELINE_LOG") 2>&1

run_one() {
  local run_name="$1"
  local seed="$2"
  shift 2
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
  echo "$(date --iso-8601=seconds) START: $run_name seed=$seed"
  ./scripts/run_gpu.sh train.py \
    --protocol official_frozen \
    --optimizer adam \
    --learning-rate 0.001 \
    --seed "$seed" \
    --epochs 50 \
    --batch-size 30 \
    --run-name "$run_name" \
    "${resume_args[@]}" \
    "$@"
  echo "$(date --iso-8601=seconds) COMPLETE: $run_name"
}

echo "$(date --iso-8601=seconds) Stage B pipeline launched"
run_one B1-official-frozen-seed42 42 --initial-weights runs/A1-adam-seed42/initial.weights.h5
run_one B2-official-frozen-seed43 43
run_one B3-official-frozen-seed44 44
printf '%s\n' "ALL_COMPLETE" > "$STATUS_FILE"
echo "$(date --iso-8601=seconds) Stage B pipeline complete"

