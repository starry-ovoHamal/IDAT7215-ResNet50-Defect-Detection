#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
STAGE_ROOT="runs/study_three"
mkdir -p "$STAGE_ROOT"

PIPELINE_LOG="$STAGE_ROOT/PIPELINE.log"
STATUS_FILE="$STAGE_ROOT/STATUS.txt"
exec > >(tee -a "$PIPELINE_LOG") 2>&1

run_one() {
  local short_name="$1"
  local protocol="$2"
  local optimizer="$3"
  local learning_rate="$4"
  local seed="$5"
  local epochs="$6"
  local start_weights="${7:-}"
  local run_name="study_three/$short_name"
  local run_dir="runs/$run_name"
  local resume_args=()
  local initial_args=()

  if [[ -f "$run_dir/COMPLETED.json" ]]; then
    echo "$(date --iso-8601=seconds) SKIP already complete: $short_name"
    return 0
  fi
  if [[ -d "$run_dir" ]]; then
    if [[ -d "$run_dir/training_backup" ]]; then
      resume_args=(--resume)
      echo "$(date --iso-8601=seconds) RESUME: $short_name"
    else
      echo "$(date --iso-8601=seconds) STOP: existing non-resumable directory $run_dir" >&2
      return 2
    fi
  fi
  if [[ -n "$start_weights" ]]; then
    if [[ ! -f "$start_weights" ]]; then
      echo "$(date --iso-8601=seconds) STOP: missing initial weights $start_weights" >&2
      return 2
    fi
    initial_args=(--initial-weights "$start_weights")
  fi

  printf '%s\n' "$short_name" > "$STATUS_FILE"
  echo "$(date --iso-8601=seconds) START: $short_name protocol=$protocol optimizer=$optimizer seed=$seed"
  ./scripts/run_gpu.sh train.py \
    --study three \
    --protocol "$protocol" \
    --optimizer "$optimizer" \
    --learning-rate "$learning_rate" \
    --seed "$seed" \
    --epochs "$epochs" \
    --batch-size 30 \
    --run-name "$run_name" \
    "${initial_args[@]}" \
    "${resume_args[@]}"
  echo "$(date --iso-8601=seconds) COMPLETE: $short_name"
}

echo "$(date --iso-8601=seconds) Study Three 12-run pipeline launched"

run_one S3-A1-adam-seed42 reproduction adam 0.001 42 50
SEED42_INITIAL="runs/study_three/S3-A1-adam-seed42/initial.weights.h5"
run_one S3-A2-sgd-seed42 reproduction sgd 0.001 42 50 "$SEED42_INITIAL"
run_one S3-A3-rmsprop-seed42 reproduction rmsprop 0.001 42 50 "$SEED42_INITIAL"
run_one S3-B1-official-frozen-seed42 official_frozen adam 0.001 42 50 "$SEED42_INITIAL"
run_one S3-B2-official-frozen-seed43 official_frozen adam 0.001 43 50
run_one S3-B3-official-frozen-seed44 official_frozen adam 0.001 44 50

run_one S3-C0-frozen-seed42 official_frozen adam 0.00001 42 10 runs/study_three/S3-B1-official-frozen-seed42/best-val-loss.weights.h5
run_one S3-C1-partial-seed42 partial adam 0.00001 42 10 runs/study_three/S3-B1-official-frozen-seed42/best-val-loss.weights.h5
run_one S3-C0-frozen-seed43 official_frozen adam 0.00001 43 10 runs/study_three/S3-B2-official-frozen-seed43/best-val-loss.weights.h5
run_one S3-C1-partial-seed43 partial adam 0.00001 43 10 runs/study_three/S3-B2-official-frozen-seed43/best-val-loss.weights.h5
run_one S3-C0-frozen-seed44 official_frozen adam 0.00001 44 10 runs/study_three/S3-B3-official-frozen-seed44/best-val-loss.weights.h5
run_one S3-C1-partial-seed44 partial adam 0.00001 44 10 runs/study_three/S3-B3-official-frozen-seed44/best-val-loss.weights.h5

printf '%s\n' "ALL_COMPLETE" > "$STATUS_FILE"
echo "$(date --iso-8601=seconds) Study Three pipeline complete"
