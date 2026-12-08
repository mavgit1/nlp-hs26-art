#!/usr/bin/env bash
# Project 2 sweeps on validation (seed 0). Finished runs are skipped, so the queue can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python scripts/train_transformer.py --skip-done --tags sweep "$@"; }
SCRATCH=(--pretrained false --epochs 10)
PRE=(--pretrained true --epochs 4)

# peak learning rate, exponential steps; models alternate so both report early
run "${PRE[@]}" --lr 1e-5
run "${SCRATCH[@]}" --lr 1e-4  # never trains: loss stays at ln 2, so nothing higher is tried
run "${PRE[@]}" --lr 3e-5
run "${SCRATCH[@]}" --lr 3e-5
run "${PRE[@]}" --lr 3e-6
run "${SCRATCH[@]}" --lr 1e-5
run "${PRE[@]}" --lr 1e-4
