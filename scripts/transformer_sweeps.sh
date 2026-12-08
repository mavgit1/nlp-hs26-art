#!/usr/bin/env bash
# Project 2 sweeps on validation (seed 0). Finished runs are skipped, so the queue can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python scripts/train_transformer.py --skip-done --tags sweep "$@"; }
SCRATCH=(--pretrained false --epochs 10)
PRE=(--pretrained true --epochs 4)

# peak learning rate, exponential steps; models alternate so both report early
SCRATCH_LR=(1e-4 3e-5 3e-4 1e-5)
PRE_LR=(1e-5 3e-5 3e-6 1e-4)
for i in 0 1 2 3; do
  run "${PRE[@]}" --lr "${PRE_LR[$i]}"
  run "${SCRATCH[@]}" --lr "${SCRATCH_LR[$i]}"
done
