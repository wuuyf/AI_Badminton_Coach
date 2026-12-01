#!/usr/bin/env bash
# Main task (intent + zones): baselines, then the multi-task GRU ablation (3 inputs x 3 seeds).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m badminton_coach.intent_eval --baselines
for f in type type+loc type+loc+player; do
  echo "=== GRU-MT features: $f ==="
  python -m badminton_coach.multitask --features "$f" --seeds 42 43 44
done
