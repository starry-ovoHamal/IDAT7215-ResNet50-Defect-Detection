#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
previous=""
while tmux has-session -t resnet50-studytwo 2>/dev/null; do
  status="$(cat runs/study_two/STATUS.txt 2>/dev/null || echo STARTING)"
  completed="$(find runs/study_two -mindepth 2 -maxdepth 2 -name COMPLETED.json | wc -l)"
  state="$status|$completed"
  if [[ "$state" != "$previous" ]]; then
    printf '%s status=%s completed=%s\n' "$(date --iso-8601=seconds)" "$status" "$completed"
    previous="$state"
  fi
  sleep 30
done
status="$(cat runs/study_two/STATUS.txt 2>/dev/null || echo NO_STATUS)"
completed="$(find runs/study_two -mindepth 2 -maxdepth 2 -name COMPLETED.json | wc -l)"
printf '%s session-ended status=%s completed=%s\n' "$(date --iso-8601=seconds)" "$status" "$completed"
