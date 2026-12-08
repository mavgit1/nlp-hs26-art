# Expectations

## Project 1: word embeddings and RNN

Written on 29.10.2026, before any model was trained.
Metric: accuracy on the test split (1532 examples, about 51% label 1).

| Model | Expected best test accuracy | Plausible range |
|---|---|---|
| 1: frozen word embeddings + 2-layer ReLU classifier | **53%** | 50–56% |
| 2: frozen word embeddings + 2-layer LSTM/GRU + 2-layer ReLU classifier | **57%** | 52–62% |

### Reasoning

- In train and validation, h1 and h2 differ in only about 4 words (median).
  Averaged embeddings of the two hypotheses are therefore almost identical,
  so model 1 sees little signal. Close to chance, with a small gain from lexical cues.
- The pairs were filtered so that BERT could not solve them, and the task needs
  commonsense about what happens between O1 and O2. Neither model has that knowledge.
- Model 2 sees word order and can relate the hypothesis to the observations
  (e.g. negation, who does what). The ART paper reports ESIM+ELMo at around 58%,
  a stronger RNN baseline than mine, so I expect to stay at or below that.
- Test hypothesis pairs differ more (about 13 words) than in validation, so
  validation accuracy may over- or underestimate test accuracy.

## Project 2: Transformers

Written on 08.12.2026, before any Project 2 model was trained or prompted.
Metric: accuracy on the test split, as above.

| Model | Expected best test accuracy | Plausible range |
|---|---|---|
| 1: randomly initialised Transformer (`roberta-base` architecture) | **52%** | 50–56% |
| 2: pretrained Transformer (`roberta-base`), finetuned | **68%** | 62–75% |
| 3: LLM with 8B parameters (`Apertus-8B-Instruct-2509`), prompted | **80%** | 70–88% |

### Reasoning

- Model 1 starts with no knowledge of language. 16 801 examples cannot teach
  commonsense to 125M random weights. Like my Project 1 models (53.5% and 54.5%
  on test), it can learn the artifacts of the edited train hypotheses, which do not
  transfer to test. It even lacks the pretrained word vectors those models had, so
  I expect it at or below them.
- Model 2 has the same architecture, so any gain comes from pretraining. The ART
  paper reports 68.9% for finetuned BERT-large, trained on about ten times more pairs
  than our train split. The pairs were filtered against BERT, not RoBERTa, which helps
  `roberta-base`; the smaller model and the smaller train set work against it.
  I expect the two effects to roughly cancel.
- Model 3 is not trained on ART pairs, so it cannot pick up the train artifacts. Choosing
  the more plausible of two short story continuations is close to what an instruction-tuned
  LLM does well. Humans reach 91.4% in the paper. An 8B model, quantized to 8 bit and
  prompted without finetuning, should stay clearly below that.
- The public ART dev set is our test split, so the LLM may have seen it during
  pretraining. That would raise its score, and I cannot rule it out.
- Validation pairs are minimal edits and test pairs are not (Project 1). I expect
  models 1 and 2 to score higher on validation than on test, and the LLM to show a
  much smaller gap.
