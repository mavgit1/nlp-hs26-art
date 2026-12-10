#!/usr/bin/env bash
# Project 2: the single test evaluation, run once after every choice was fixed on validation.
#   models 1 and 2 with their hypothesis-only baselines: best-validation-loss checkpoints of
#     scripts/transformer_final.sh (story layout, peak rate 3e-5, batch 32, seeds 0-2)
#   model 3: plain instruction, zero-shot, asked in both orders, 8-bit weights
#     (validation: 83.9 %, loss 0.420; see scripts/llm_prompts.sh for the variants it was chosen from)
# Usage: final_test.sh trained | llm
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  trained)
    for ck in artifacts/checkpoints/{pretrained,scratch}-roberta-base-{story,hyponly}-lr3e-05-e*-s[012].pt; do
      uv run python scripts/evaluate.py "$ck" --split test --log-wandb
    done ;;
  llm)  # train is a fixed sample of 1 000 train examples
    LLM=(--bits 8 --instruction plain --both-orders true --splits train,validation,test)
    uv run python scripts/llm_eval.py --tags final "${LLM[@]}"
    uv run python scripts/llm_eval.py --tags baseline "${LLM[@]}" --hyp-only true ;;
  *) echo "usage: $0 trained|llm"; exit 1 ;;
esac
