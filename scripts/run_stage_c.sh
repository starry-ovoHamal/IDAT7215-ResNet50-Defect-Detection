#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p runs

PIPELINE_LOG="runs/C_STAGE_PIPELINE.log"
STATUS_FILE="runs/C_STAGE_STATUS.txt"
exec > >(tee -a "$PIPELINE_LOG") 2>&1

run_one() {
  local run_name="$1"
  local protocol="$2"
  local seed="$3"
  local start_weights="$4"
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
  echo "$(date --iso-8601=seconds) START: $run_name protocol=$protocol seed=$seed"
  ./scripts/run_gpu.sh train.py \
    --protocol "$protocol" \
    --optimizer adam \
    --learning-rate 0.00001 \
    --seed "$seed" \
    --epochs 10 \
    --batch-size 30 \
    --run-name "$run_name" \
    --initial-weights "$start_weights" \
    "${resume_args[@]}"
  echo "$(date --iso-8601=seconds) COMPLETE: $run_name"
}

echo "$(date --iso-8601=seconds) Stage C pipeline launched"
run_one C0-frozen-seed42 official_frozen 42 runs/B1-official-frozen-seed42/best-val-loss.weights.h5
run_one C1-partial-seed42 partial 42 runs/B1-official-frozen-seed42/best-val-loss.weights.h5
run_one C0-frozen-seed43 official_frozen 43 runs/B2-official-frozen-seed43/best-val-loss.weights.h5
run_one C1-partial-seed43 partial 43 runs/B2-official-frozen-seed43/best-val-loss.weights.h5
run_one C0-frozen-seed44 official_frozen 44 runs/B3-official-frozen-seed44/best-val-loss.weights.h5
run_one C1-partial-seed44 partial 44 runs/B3-official-frozen-seed44/best-val-loss.weights.h5
printf '%s\n' "ALL_COMPLETE" > "$STATUS_FILE"
echo "$(date --iso-8601=seconds) Stage C pipeline complete"

