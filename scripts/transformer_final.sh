#!/usr/bin/env bash
# Project 2 final runs: best validation config per model, three seeds, plus hypothesis-only baselines.
# Test is not evaluated here: scripts/evaluate.py does that once, after all choices are frozen.
# Seed 0 of both final configs already ran in transformer_ablations.sh and is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python scripts/train_transformer.py --skip-done --eval train validation "$@"; }
SCRATCH=(--pretrained false --epochs 10 --lr 3e-5 --layout story)
PRE=(--pretrained true --epochs 4 --lr 3e-5 --layout story)

for s in 0 1 2; do
  run --tags final "${PRE[@]}" --seed $s
  run --tags final "${SCRATCH[@]}" --seed $s
done
for s in 0 1 2; do
  run --tags baseline "${PRE[@]}" --hyp-only true --seed $s
  run --tags baseline "${SCRATCH[@]}" --hyp-only true --seed $s
done
# is the layout difference larger than the spread over seeds? context layout, two more seeds
for s in 1 2; do run --tags sweep ablation --pretrained true --epochs 4 --lr 3e-5 --seed $s; done
