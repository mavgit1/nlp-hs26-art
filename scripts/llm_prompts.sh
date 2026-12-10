#!/usr/bin/env bash
# Project 2, model 3: prompt variants on validation. Finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
# a failing variant (e.g. out of memory) must not stop the ones after it
run() { uv run python scripts/llm_eval.py --skip-done --tags sweep "$@" || echo "FAILED: $*"; }

# 1) wording of the instruction, zero-shot (4-bit weights fit beside a training run)
for i in plain middle careful; do run --bits 4 --instruction $i; done

# 2) the choice prompts prefer the second position (plain: 71 % of answers). Judge each hypothesis alone
#    instead, zero-shot and with two solved train examples (shown with their Yes and their No hypothesis)
run --bits 4 --mode each
run --bits 4 --mode each --shots 2 --batch-size 8

# 3) plain is the best wording (64.5 % against 55.9 % and 58.1 %). Remove its position bias by asking
#    in both orders, and try solved train examples (even numbers, so both answers appear equally often)
run --bits 4 --instruction plain --both-orders true
for k in 2 4; do run --bits 4 --instruction plain --shots $k --batch-size 8; done

# 4) weight precision: the best prompt so far (each, zero-shot: 79.7 %) with 8-bit instead of 4-bit weights
run --bits 8 --mode each

# 5) reasoning in text before the answer (plain wording, zero-shot)
run --bits 4 --instruction plain --cot true --batch-size 8

# 6) asking in both orders is the best prompt so far (83.9 %). Compare its weight precision too, and check
#    whether solved examples help once the order is averaged out (asked once, the model copies the last
#    example's answer: 99.5 % of answers are "2", accuracy 49.7 %)
run --bits 8 --instruction plain --both-orders true
run --bits 4 --instruction plain --both-orders true --shots 2 --batch-size 8
