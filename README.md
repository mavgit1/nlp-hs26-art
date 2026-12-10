# NLP HS26: abductive reasoning (ART) with three generations of models

Abductive commonsense reasoning (ART): given two observations O1 and O2, pick the more
plausible of two hypotheses for what happened in between. Dataset:
[amarfurt/art-nlp-hs26](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)
(train 16 801, validation 1 000, test 1 532 examples). Metric: accuracy.

This repository holds both course projects. Project 2 comes first; Project 1 is [below](#project-1-word-embeddings-and-rnns).
My expected test accuracies are in [EXPECTATIONS.md](EXPECTATIONS.md), committed before the first run of each project.

# Project 2: Transformers

Three models:

1. **Randomly initialised Transformer.** The `roberta-base` architecture (12 layers, hidden
   size 768, 12 heads, feed-forward 3072, dropout 0.1, 124.6M parameters), trained on ART only.
2. **Pretrained Transformer.** `FacebookAI/roberta-base` with identical model hyperparameters,
   finetuned on ART. Only the pooler and the classifier are newly initialised.
3. **LLM, prompted.** `swiss-ai/Apertus-8B-Instruct-2509` (8.05B parameters), 8-bit weights,
   no weights changed.

Models 1 and 2 give one score per hypothesis (`AutoModelForMultipleChoice`); a softmax over
the two scores is trained with cross-entropy. The LLM is asked which hypothesis is better and
its answer is read from the next-token scores of "1" and "2".

## Results

Accuracy in %. Models 1 and 2: mean ± std over 3 seeds, best-validation-loss checkpoint.
The LLM is deterministic (one run); its train column is a fixed sample of 1 000 train examples.
Test was evaluated once, after every choice was fixed on validation (commit "Freeze all choices").

| Model | Train | Validation | Test | Expected test |
|---|---|---|---|---|
| 1: random init | 79.1 ± 3.3 | 66.1 ± 0.5 | **54.0 ± 0.9** | 52 (50–56) |
| 2: pretrained, finetuned | 95.6 ± 2.0 | 88.3 ± 1.0 | **64.8 ± 1.3** | 68 (62–75) |
| 3: LLM, prompted | 83.9 | 83.9 | **71.2** | 80 (70–88) |
| Project 1, model 1: averaged GloVe | – | 73.6 ± 0.7 | 53.5 ± 0.4 | 53 |
| Project 1, model 2: bi-GRU | – | 74.0 ± 0.8 | 54.5 ± 0.6 | 57 |

The same models when they see only the two hypotheses, without O1 and O2:

| Model | Validation | Test | Gain from the observations on test |
|---|---|---|---|
| 1: random init, hypothesis only | 67.4 ± 0.7 | 53.3 ± 1.0 | +0.7 |
| 2: pretrained, hypothesis only | 77.7 ± 1.0 | 58.1 ± 0.7 | +6.7 |
| 3: LLM, hypothesis only | 66.0 | 55.7 | +15.5 |

Further observations (`notebooks/03_results_p2.ipynb`):

- Validation to test: model 1 loses 12.1 points, model 2 23.5, the LLM 12.7.
- Test loss of model 2 is 0.91 to 1.18 (validation: 0.30).
- On validation (seed 0), model 2 and the LLM give the same answer on 81.6% of the examples.
  All three models are right on 536 of 1 000 and all three are wrong on 27.
- By edit type on validation, model 2 is ahead of the LLM in every group; the largest
  difference is in time and quantity edits (80.0% against 64.0%, n = 50).
- By edit size on test, the LLM is between 70.6% and 74.2% in all four buckets.

### Choices made on validation

Learning rate, one sweep per model (seed 0, exponential steps, best validation loss):

| Peak learning rate | Model 1: loss / acc | Model 2: loss / acc |
|---|---|---|
| 3e-6 | – | 0.340 / 86.6 |
| 1e-5 | 0.610 / 64.7 | 0.332 / 87.0 |
| **3e-5** | **0.606 / 65.1** | **0.331 / 88.4** |
| 1e-4 | 0.693 / 54.6 (does not train) | 0.399 / 82.2 |

- **Input layout:** `<s> O1 </s></s> H </s> O2 </s>` (story order) instead of
  `<s> O1 O2 </s></s> H </s>`. Model 2 over 3 seeds: validation loss 0.303 ± 0.009
  against 0.329 ± 0.003. Model 1: 0.607 against 0.606 (no difference).
- **Batch size 32.** Batch 128 with the same rate: 0.318 for model 2 on one seed, 0.611 for model 1.
  The difference for model 2 is about 1.5 times the seed spread; I kept 32.
- **Epochs:** 10 for model 1 and 4 for model 2; the best checkpoint is from epoch 2 or 3 (model 1)
  and 1 or 2 (model 2). Training loss keeps falling after that while validation loss rises.

LLM prompts, zero-shot unless stated, validation, 4-bit weights unless stated:

| Prompt | Acc | Loss | Answers with first position |
|---|---|---|---|
| Both hypotheses shown, plain wording | 64.5 | 0.655 | 29% |
| – "middle" wording | 55.9 | 0.681 | 12% |
| – "careful" wording | 58.1 | 0.712 | 88% |
| – plain, reasoning in text first | 64.9 | – | 78% |
| – plain, 2 solved examples | 49.7 | 1.099 | 0.5% |
| – plain, 4 solved examples | 49.2 | 0.890 | 0.2% |
| Each hypothesis alone, Yes or No | 79.7 | 0.519 | 56% |
| – 2 solved examples | 75.7 | 0.516 | 54% |
| – 8-bit weights | 66.8 | 0.610 | 54% |
| Plain, asked in both orders and averaged | 83.9 | 0.501 | 54% |
| – 2 solved examples | 76.6 | 0.606 | 54% |
| **– 8-bit weights (final)** | **83.9** | **0.420** | 53% |

Asked once, the model prefers a position whatever the content, and with solved examples it
repeats the answer of the last example. Asking in both orders and averaging the two
log-probabilities cannot prefer a position by construction (tested in `tests/test_llm.py`).

## Interpretation

- **Pretraining is what makes the Transformer work here.** With identical architecture and
  data, random initialisation ends at the level of the Project 1 models and of its own
  hypothesis-only baseline: it fits surface patterns of the train hypotheses and ignores
  the observations. 16 801 examples are too few to learn language from scratch.
- **Validation flatters trained models.** Validation pairs are small edits written like the
  train pairs; test is the original ART dev set, whose pairs were filtered to be hard for BERT.
  The LLM was never trained on ART and still loses 12.7 points, so test pairs are harder in
  themselves. Model 2 loses 23.5 points: roughly the other half of its drop comes from
  patterns that hold in train and validation but not in test. Its hypothesis-only baseline
  (77.7% on validation, 58.1% on test) shows the same thing.
- **The LLM reasons most from the story.** It gains 15.5 points from seeing O1 and O2,
  model 2 gains 6.7, model 1 nothing. It is the best model on test although it is behind
  model 2 on validation.
- **The prompt format mattered more than its wording.** Removing the position bias was worth
  19 points; three wordings differed by 9 points, mostly through their bias. Solved examples
  and written-out reasoning did not help this model.
- **Limits.** The LLM is one model with one prompt family, 8-bit weights and no finetuning.
  The ART dev set is public, so the LLM may have seen our test split in pretraining; I cannot
  rule that out. Layout and batch size were compared on validation only. The LLM result at
  the low end of my expected range suggests I overestimated an 8B model.

## Take-aways

On this small dataset pretraining decides whether a Transformer learns the task at all, and a
prompted 8B LLM that never saw the training data beats the finetuned model on test.
Validation accuracy was a poor guide: it ranked the finetuned model first and overstated it by
23 points, so the hypothesis-only baseline and the held-out test split were needed to see what the
models use. For the LLM, how the answer is collected (both orders, scores instead of text)
mattered more than how the question is worded.

Experiment tracking (W&B project `marvin-huber-hochschule-luzern/nlp-hs26-art-p2`), saved views:
[final models](https://forge.coreweave.com/wandb/marvin-huber-hochschule-luzern/nlp-hs26-art-p2?nw=ql2dyraeaxt) and
[sweeps and prompts](https://forge.coreweave.com/wandb/marvin-huber-hochschule-luzern/nlp-hs26-art-p2?nw=ufrta86vi7x).

## Follow-up after the final evaluation

These runs were made after the three models were frozen and evaluated. They change nothing
above; they test two explanations offered in the interpretation. Analysis in
`notebooks/04_followup.ipynb`, runs under the W&B tag `followup`
([saved view](https://forge.coreweave.com/wandb/marvin-huber-hochschule-luzern/nlp-hs26-art-p2?nw=quvt28lzrrw)).

### A. The same prompt on other LLMs

The frozen prompt of model 3, unchanged, on the same model with 16-bit weights, on two Qwen
models and on Claude Fable 5.2. Accuracy in %; validation is a fixed subset of 500 examples.
The Claude API returns no scores, so Fable is asked once and its answer is read as text.

| Model | Val, asked once | Val, both orders | Test, asked once | Test, both orders |
|---|---|---|---|---|
| Apertus 8B, 8-bit (model 3) | 78.2 | 83.6 | 65.4 | 71.2 |
| Apertus 8B, 16-bit | 89.2 | 91.6 | 74.7 | 77.5 |
| Qwen3.5 9B, 16-bit | 92.8 | 95.4 | 81.8 | 83.6 |
| Qwen3.8 27B, 16-bit | 95.4 | 96.2 | 86.4 | 87.2 |
| Claude Fable 5.2 (API) | 98.6 | – | 91.9 | – |

![Test accuracy of five LLMs with the frozen prompt](results/figures/followup_llms.png)

- **8-bit weights cost model 3 about 6 points on test** (71.2% against 77.5%), and most of
  its position preference: asked once, the 16-bit model names the first hypothesis in 50% of
  its answers, the 8-bit model in 37%. The position bias I reported is largely an effect of
  the quantized weights, not of the model.
- **8-bit results are not stable per example.** The same 8-bit setup on another GPU gives the
  same accuracy (71.3%) but the same prediction on only 83% of the test examples, and 69.0% at
  another batch size. With 16-bit weights two batch sizes agree on 98%.
- **Asking in both orders helps less the stronger the model is**: 5.8 points for the 8-bit
  model, 2.8 at 16 bit, 1.8 for Qwen 9B, 0.8 for Qwen 27B.
- **Model family and size both matter.** At about the same size, Qwen 9B is 6 points above
  Apertus on test; three times the size adds another 3.6.
- **Every LLM loses 7 to 14 points from validation to test**, Fable included (98.6% to 91.9%,
  at the 91.4% reported for humans in the ART paper). Test pairs are harder in themselves.
  As for model 3, these models may have seen the public ART dev set in pretraining.

### B. Rewriting the training data in the style of test (test-informed on purpose)

Hypothesis: model 2 drops on test because test pairs are written differently (two separately
written sentences instead of a small edit). This experiment looks at test inputs, so its test
numbers are a diagnostic and not a result of the project. Claude Opus 5.5 saw 100 validation
and 100 test items without labels, described the difference, and rewrote both hypotheses of
5 000 train pairs and 500 validation pairs accordingly. Model 2 was then trained with the
same recipe on these 5 000 pairs as written and as rewritten (3 seeds) and evaluated on the
1 432 test examples that Claude had not seen.

| Trained on (5 000 pairs) | Input | Val 500, as written | Val 500, rewritten | Test 1 432 |
|---|---|---|---|---|
| pairs as written | O1, H, O2 | 89.3 ± 1.0 | 82.1 ± 1.2 | 63.5 ± 0.9 |
| rewritten pairs | O1, H, O2 | 74.9 ± 1.3 | 95.8 ± 0.6 | 57.2 ± 0.3 |
| pairs as written | hypothesis only | 74.9 ± 2.0 | 60.7 ± 1.3 | 56.5 ± 0.5 |
| rewritten pairs | hypothesis only | 48.1 ± 2.7 | 90.8 ± 0.7 | 51.1 ± 0.7 |

![Model 2 trained on pairs as written and on rewritten pairs](results/figures/followup_rewrite.png)

- **The hypothesis is not supported**: training on rewritten pairs lowers test accuracy by
  6 points.
- **The rewrite created a stronger shortcut than the one it replaced.** Without the
  observations, 90.8% of the rewritten validation pairs can be solved (pairs as written:
  74.9%). The implausible sentences Claude wrote are recognisable on their own, and that
  pattern does not exist in test (51.1%).
- **Style alone does not make test hard.** A model trained on the pairs as written still
  reaches 82.1% on rewritten pairs but 63.5% on test. The ART authors filtered the test pairs
  to be hard for a BERT model; a description of how they are written does not reproduce that.
- Limits: one rewrite with one prompt, not tuned; rewritten hypotheses are longer than test
  hypotheses (12.6 against 8.6 words); 5 000 of the 16 801 train pairs. I read 50 rewritten
  pairs: in all of them the plausible hypothesis was still the better one.

Cost: about 15 USD for the Claude API (batch) and under 1 USD for 27 minutes on a rented
RTX PRO 6000 (96 GB).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run pytest
```

W&B logging needs `wandb login` (or pass `--no-wandb`). Models 1 and 2 were trained on one
NVIDIA A16 (15 GB) in full precision, about 9 minutes per epoch. The LLM needs a CUDA GPU
with about 12 GB and Linux (`bitsandbytes`). The optional edit-type labelling of Project 1
needs `ANTHROPIC_API_KEY` in `.env`.

## Reproduce

1. Learning-rate sweeps and one-factor comparisons (validation, seed 0):
   `scripts/transformer_sweeps.sh`, `scripts/transformer_ablations.sh`
2. Final models and hypothesis-only baselines, 3 seeds each: `scripts/transformer_final.sh`
3. LLM prompt comparison on validation: `scripts/llm_prompts.sh`
4. Test, once: `scripts/final_test.sh trained` and `scripts/final_test.sh llm`
5. Export runs and build the W&B views: `uv run python scripts/collect_runs.py --project nlp-hs26-art-p2`,
   `scripts/workspace_views_p2.py`
6. Results and error analysis: `notebooks/03_results_p2.ipynb`
7. Follow-up (needs an `ANTHROPIC_API_KEY` for the first two lines and a GPU with 80 GB for the
   27B model): `followup/claude_eval.py submit` then `collect`; `followup/rewrite.py describe`,
   `submit`, `collect` (or `build`, which rebuilds the data files from the saved
   `followup/data/rewrites.json` without the API); `followup/gpu_queue.sh rewrite` and `llms`;
   `notebooks/04_followup.ipynb`

A single run: `uv run python scripts/train_transformer.py --pretrained true --lr 3e-5 --layout story`
or `uv run python scripts/llm_eval.py --bits 8 --both-orders true` (every field of the config
dataclass is a flag).

Training of models 1 and 2: AdamW (weight decay 0.01), batch 32, one-cycle schedule (linear
warm-up over the first 10% of steps from peak/100, then linear decay), new weights of model 2
at 10 times the rate of the pretrained ones, gradient clipping at 1.0, no early stopping, the
checkpoint with the best validation loss is kept. Tokenizer: the pretrained byte-level BPE of
`roberta-base` for both models, no truncation (longest input: 66 tokens).

## Code

- `src/art_nlp/data.py`: dataset loading (labels as 0/1)
- `src/art_nlp/transformer.py`: config, input layouts, models 1 and 2, schedule, training
- `src/art_nlp/llm.py`: prompts, solved examples, answer scoring and parsing, evaluation
- `src/art_nlp/training.py`: training loop shared by both projects
- `src/art_nlp/evaluation.py`: predictions of a saved checkpoint on a split
- `src/art_nlp/cli.py`, `views.py`: command-line flags and W&B logging, W&B view helpers
- `src/art_nlp/followup.py`, `followup/`: fixed samples, prompts and scripts of the follow-up
- `tests/`: 47 tests, among them: both models have the same architecture, inputs are never
  truncated silently, the LLM scores do not depend on padding or on hypothesis order

# Project 1: word embeddings and RNNs

Two models on frozen GloVe 840B embeddings:

1. averaged word embeddings + 2-layer ReLU classifier
2. 2-layer bidirectional GRU + 2-layer ReLU classifier

## Results

Mean ± std over 3 seeds. Test was evaluated once, after all choices were made on validation.

| Model | Validation acc | Test acc | Expected |
|---|---|---|---|
| 1: averaged embeddings, score per hypothesis, interaction features | 73.6 ± 0.7 | **53.5 ± 0.4** | 53 |
| 2: 2-layer bi-GRU over O1 `<sep>` H `<sep>` O2 | 74.0 ± 0.8 | **54.5 ± 0.6** | 57 |
| Baseline: hypothesis only (model 1 without O1, O2) | 69.3 ± 0.2 | 52.2 ± 0.4 | – |

- The course test split is exactly the original ART dev set; train and validation come
  from the original train split (`results/split_origin.csv`). Validation pairs are
  minimal edits (median 4 differing words), test pairs are not (median 13), so
  validation accuracy does not transfer to test.
- The hypothesis-only baseline reaches 69% on validation: most of the signal is
  in hypothesis artifacts, not in reasoning about O1 and O2.
- Model 2 beats model 1 on negation and outcome edits, but not on entity swaps
  (`notebooks/02_results.ipynb`).
- Ablations (`scripts/ablation_runs.sh`): hidden size, dropout and batch size around the
  final configs change validation loss little or for the worse. fastText helps model 1
  (75.3 ± 0.6 val acc) but makes the RNN worse and unstable (one of three seeds never
  learned); both models must share embeddings, so GloVe stays. The runner-up RNN config
  scores the same over 3 seeds (73.7 ± 0.9), so the seed-0 selection is not biased.

Experiment tracking (W&B): saved views *Project 1: final models* and *Project 1: sweeps*
in `marvin-huber-hochschule-luzern/nlp-hs26-art-p1`.

## Reproduce

1. Explore the data: `notebooks/01_exploration.ipynb`
2. Download the pretrained embeddings into `~/.cache/nlp-hs26-art/embeddings`
   (or set `ART_EMBEDDINGS`); URLs are in `src/art_nlp/embeddings.py`.
3. Compare embedding coverage: `uv run python scripts/embedding_coverage.py`
   (writes `results/embedding_coverage.csv`)
4. Cache the chosen embedding matrix (GloVe 840B, cased, contractions split:
   best token coverage, keeps `n't` and punctuation):
   `uv run python scripts/build_embeddings.py --embedding glove`
5. Sweeps: `uv run wandb sweep sweeps/<name>.yaml`, then `uv run wandb agent <id>`
   (`bag_score`, `bag_concat`, `rnn_base`, `rnn_tune`)
6. Final runs, 3 seeds each: `scripts/final_runs.sh`; ablations: `scripts/ablation_runs.sh`
   (needs `build_embeddings.py --embedding fasttext --no-split` first)
7. Evaluate (test only once):
   `uv run python scripts/evaluate.py artifacts/checkpoints/<run>.pt --split test`
8. Export runs and build the W&B views: `scripts/collect_runs.py`, `scripts/workspace_views.py`
9. Label validation edit types (Claude API): `scripts/label_edit_types.py`
10. Results and error analysis: `notebooks/02_results.ipynb`

Training: AdamW (weight decay 0.01), cross-entropy over the two hypothesis scores,
gradient clipping at 1.0, early stopping on validation loss (patience 3), best
checkpoint kept (trainable weights only).

## Code

- `src/art_nlp/data.py`: dataset loading (labels as 0/1)
- `src/art_nlp/text.py`: tokenizer, vocabulary
- `src/art_nlp/embeddings.py`: pretrained vector loading, frozen embedding matrix
- `src/art_nlp/batching.py`: padding and story sequences
- `src/art_nlp/models.py`: both models
- `src/art_nlp/training.py`: config, training loop, evaluation, checkpoints

# Sources

- Dataset: [amarfurt/art-nlp-hs26](https://huggingface.co/datasets/amarfurt/art-nlp-hs26),
  a deduplicated fork of [allenai/art](https://huggingface.co/datasets/allenai/art).
  Bhagavatula et al. (2020), *Abductive Commonsense Reasoning*, ICLR
  ([arXiv:1908.05739](https://arxiv.org/abs/1908.05739)).
- Model 2 and the architecture of model 1: [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base),
  MIT license. Liu et al. (2019), *RoBERTa: A Robustly Optimized BERT Pretraining Approach*
  ([arXiv:1907.11692](https://arxiv.org/abs/1907.11692)). To the best of my knowledge it was not
  trained on ART: it was pretrained with masked language modelling only, and its paper
  (July 2019) predates the ART paper (August 2019).
- Model 3: [swiss-ai/Apertus-8B-Instruct-2509](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509),
  Apache-2.0 license, by EPFL, ETH Zurich and CSCS. Loaded in 8 bit with `bitsandbytes`.
- Follow-up only: [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and
  [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache-2.0 license, text part
  only; Claude Fable 5.2 and Claude Opus 5.5 through the Claude API (Anthropic).
- Libraries: PyTorch, Hugging Face `transformers` and `datasets`, Weights & Biases. The models
  are used through the library classes (`AutoModelForMultipleChoice`, `AutoModelForCausalLM`,
  `OneCycleLR`); no code was copied from other repositories.
- The training recipe for model 2 (one-cycle schedule, 10% warm-up, higher rate for new
  weights) and reading an LLM's answer from next-token scores follow the course material
  (A. Marfurt, NLP HS26).
- GloVe: Pennington et al. (2014), *GloVe: Global Vectors for Word Representation*
  (used in Project 1); fastText (Mikolov et al., 2018) and word2vec (Mikolov et al., 2013) were
  only compared for coverage.

# Tools

Claude Code (Anthropic) was used for:

- extensive assistance in writing the code
- running and monitoring the experiments on a fixed schedule, for example restarting a queue
  after an out-of-memory error
- evaluating options and researching available technologies
- drafting text documents

In Project 1, validation edit types were labelled with the Claude API (Claude Opus 5.5), for
error analysis only; Project 2 reuses these labels. In the follow-up of Project 2, the Claude
API was used as a model under test (Claude Fable 5.2) and to rewrite training pairs
(Claude Opus 5.5).

# Author and license

Marvin Huber, Lucerne University of Applied Sciences and Arts (HSLU), course
NLP (I.BA_NLP.H2601), autumn semester 2026. Single-person course project.

Code under the [MIT license](LICENSE).
