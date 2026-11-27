#!/usr/bin/env bash
set -euo pipefail

SESSION="resnet50-studythree"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session already exists: $SESSION" >&2
  exit 2
fi
mkdir -p "$PROJECT/runs/study_three"
if find "$PROJECT/runs/study_three" -mindepth 1 -maxdepth 1 -type d | grep -q .; then
  echo "Formal run directories already exist; use the resume-capable pipeline directly." >&2
  find "$PROJECT/runs/study_three" -mindepth 1 -maxdepth 1 -type d -print >&2
  exit 2
fi

tmux new-session -d -s "$SESSION" \
  "cd '$PROJECT' && exec ./scripts/run_study_three.sh"
echo "$SESSION"
