#!/usr/bin/env bash
# Follow-up runs on a rented GPU, after the final evaluation. Finished runs are skipped.
# Usage: gpu_queue.sh check | rewrite | llms | select | rewrite2 | controls
set -euo pipefail
cd "$(dirname "$0")/.."
D=followup/data
train() { uv run python scripts/train_transformer.py --skip-done --tags followup --pretrained true --epochs 4 \
          --lr 3e-5 --layout story "$@"; }
llm() { uv run python scripts/llm_eval.py --skip-done --tags followup --followup true --bits 16 --instruction plain \
        --both-orders true --splits validation,test --batch-size 64 "$@" || echo "FAILED: $*"; }
case "${1:-}" in
  check)  # same recipe and seed as the final model 2 run on the course GPU: validation loss 0.304, accuracy 87.7 %
    train --seed 0 --no-wandb ;;
  rewrite)  # model 2 on the same 5 000 train pairs, as written and rewritten to read like test pairs
    for s in 0 1 2; do for kind in original rewritten; do for hyp in false true; do
      train --seed $s --hyp-only $hyp --train-data $D/train_5000_$kind.jsonl --val-data $D/val_500_$kind.jsonl \
            --eval $D/val_500_original.jsonl $D/val_500_rewritten.jsonl $D/test_eval.jsonl
    done; done; done ;;
  llms)  # the frozen prompt of model 3 on other models, weights in 16 bit
    llm --checkpoint swiss-ai/Apertus-8B-Instruct-2509
    llm --checkpoint Qwen/Qwen3.5-9B
    llm --checkpoint Qwen/Qwen3.8-27B ;;
  select)  # second attempt: keep the hardest of three candidates per story; build the control subsets
    uv run python followup/adversary.py select
    uv run python followup/adversary.py subsets ;;
  rewrite2)  # model 2 on the same 5 000 stories with the selected candidate pairs
    for s in 0 1 2; do for hyp in false true; do
      train --seed $s --hyp-only $hyp --train-data $D/train_5000_v2.jsonl --val-data $D/val_500_v2.jsonl \
            --eval $D/val_500_original.jsonl $D/val_500_v2.jsonl $D/test_eval.jsonl
    done; done ;;
  controls)  # no generated text: train pairs as written, chosen by edit size or by a hypothesis-only model
    for s in 0 1 2; do for name in large_edits small_edits hard_5000; do for hyp in false true; do
      train --seed $s --hyp-only $hyp --train-data $D/train_$name.jsonl --eval validation $D/test_eval.jsonl
    done; done; done ;;
  *) echo "usage: $0 check|rewrite|llms|select|rewrite2|controls"; exit 1 ;;
esac
