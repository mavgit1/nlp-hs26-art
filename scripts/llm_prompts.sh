#!/usr/bin/env bash
# Project 2, model 3: prompt variants on validation. Finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python scripts/llm_eval.py --skip-done --tags sweep "$@"; }

# 1) wording of the instruction, zero-shot (4-bit weights fit beside a training run)
for i in plain middle careful; do run --bits 4 --instruction $i; done
