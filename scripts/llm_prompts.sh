#!/usr/bin/env bash
# Project 2, model 3: prompt variants on validation. Finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { uv run python scripts/llm_eval.py --skip-done --tags sweep "$@"; }

# 1) wording of the instruction, zero-shot (4-bit weights fit beside a training run)
for i in plain middle careful; do run --bits 4 --instruction $i; done

# 2) the choice prompts prefer the second position (plain: 71 % of answers). Judge each hypothesis alone
#    instead, zero-shot and with two solved train examples (shown with their Yes and their No hypothesis)
run --bits 4 --mode each
run --bits 4 --mode each --shots 2
