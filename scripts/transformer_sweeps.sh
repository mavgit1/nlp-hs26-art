#!/usr/bin/env bash
# Project 2 sweeps on validation (seed 0). Finished runs are skipped, so the queue can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python scripts/train_transformer.py --skip-done --tags sweep "$@"; }
SCRATCH=(--pretrained false --epochs 10)
PRE=(--pretrained true --epochs 4)

# peak learning rate, exponential steps
for lr in 1e-4 3e-5 3e-4 1e-5; do run "${SCRATCH[@]}" --lr $lr; done
for lr in 1e-5 3e-5 3e-6 1e-4; do run "${PRE[@]}" --lr $lr; done
