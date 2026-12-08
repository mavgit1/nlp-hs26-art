#!/usr/bin/env bash
# Project 2: one-factor comparisons on validation at the best sweep rate (3e-5 for both models, seed 0).
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python scripts/train_transformer.py --skip-done --tags sweep ablation "$@"; }
SCRATCH=(--pretrained false --epochs 10)
PRE=(--pretrained true --epochs 4)

# input layout: story order instead of context + answer
run "${SCRATCH[@]}" --lr 3e-5 --layout story
run "${PRE[@]}" --lr 3e-5 --layout story
# batch size 128, the largest that fits in memory; also one rate step higher
for lr in 3e-5 1e-4; do run "${PRE[@]}" --lr $lr --batch-size 128; done
for lr in 3e-5 1e-4; do run "${SCRATCH[@]}" --lr $lr --batch-size 128; done
