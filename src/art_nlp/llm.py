"""Project 2, model 3: an instruction-tuned LLM picks a hypothesis from a prompt. Nothing is trained."""
import csv
import math
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .data import Example, load_split
from .evaluation import PREDICTIONS

# Fixed system message: the model's default one contains today's date, which would change the prompt daily.
SYSTEM = "You are a helpful assistant."
INSTRUCTIONS = {
    "plain": "Which hypothesis better explains what happened between the beginning and the ending?",
    "middle": "One of the two sentences is the missing middle of this story. Which one fits better?",
    "careful": ("Choose the more plausible explanation of what happened in between. "
                "It has to follow from the beginning and lead to the ending."),
}
HYP_ONLY = "Which of the two sentences describes the more plausible event?"
EACH = "Is the middle sentence a plausible explanation of how the story gets from its beginning to its ending?"
EACH_HYP_ONLY = "Does this sentence describe a plausible event?"
ANSWERS = ("1", "2")
VERDICTS = ("Yes", "No")
TRAIN_SAMPLE = 1000  # train is only measured, so a fixed sample is enough


@dataclass
class Config:
    checkpoint: str = "swiss-ai/Apertus-8B-Instruct-2509"
    bits: int = 8  # weight precision: 8 or 4 (quantized), 16 (not quantized)
    mode: str = "choice"  # choice: show both hypotheses, answer 1 or 2 | each: judge one at a time, Yes or No
    instruction: str = "plain"  # choice only: key of INSTRUCTIONS
    both_orders: bool = False  # choice only: average the scores over both orders of the hypotheses
    shots: int = 0  # solved train examples shown before the question
    cot: bool = False  # reason in text first, then answer
    hyp_only: bool = False  # probe: hide the observations
    swap: bool = False  # probe: show the two hypotheses in reverse order
    splits: str = "validation"  # comma-separated: train, validation, test
    seed: int = 0  # choice of the few-shot examples
    batch_size: int = 16
    max_new_tokens: int = 256  # cot only
    limit: int = 0  # >0: only the first N examples per split (sanity checks)
    followup: bool = False  # run after the final evaluation: other models with the frozen prompt

    def run_name(self) -> str:
        probe = ("-hyponly" if self.hyp_only else "") + ("-swap" if self.swap else "")
        prompt = "each" if self.mode == "each" else self.instruction + ("-both" if self.both_orders else "")
        return (f"llm-{self.checkpoint.split('/')[-1]}-{self.bits}bit-{prompt}-{self.shots}shot"
                f"{'-cot' if self.cot else ''}{probe}-s{self.seed}")

    def group(self) -> str:
        if self.followup:  # one group per model, so each gets its own bar
            return f"Follow-up LLM: {self.checkpoint.split('/')[-1]}, {self.bits}-bit"
        return "Model 3: LLM, prompted" + (", hypothesis only" if self.hyp_only else "")


def question(ex: Example, cfg: Config) -> str:
    """The user message for one example."""
    h1, h2 = ex.hyps[::-1] if cfg.swap else ex.hyps
    story = "" if cfg.hyp_only else f"Beginning: {ex.obs1}\nEnding: {ex.obs2}\n\n"
    task = HYP_ONLY if cfg.hyp_only else INSTRUCTIONS[cfg.instruction]
    reply = ("Explain your reasoning in at most three sentences. Then end with 'Answer: 1' or 'Answer: 2'."
             if cfg.cot else "Answer with 1 or 2 only.")
    return f"{story}{task}\n1: {h1}\n2: {h2}\n\n{reply}"


def shown_label(ex: Example, cfg: Config) -> int:
    """Position (0 or 1) of the plausible hypothesis as shown in the prompt."""
    return 1 - ex.label if cfg.swap else ex.label


def pick_shots(train: list[Example], k: int, seed: int) -> list[int]:
    """Indices of k train examples, labels alternating so neither answer dominates."""
    order = random.Random(seed).sample(range(len(train)), len(train))
    picked, want = [], seed % 2
    for i in order:
        if len(picked) == k:
            break
        if train[i].label == want:
            picked.append(i)
            want = 1 - want
    return picked


def messages(ex: Example, shots: list[Example], cfg: Config) -> list[dict]:
    """Solved examples keep their order under swap: only the question asked is shown the other way round."""
    chat, fixed = [{"role": "system", "content": SYSTEM}], replace(cfg, swap=False)
    for shot in shots:
        chat += [{"role": "user", "content": question(shot, fixed)},
                 {"role": "assistant", "content": ANSWERS[shown_label(shot, fixed)]}]
    return chat + [{"role": "user", "content": question(ex, cfg)}]


def statement(ex: Example, hyp: str, cfg: Config) -> str:
    """The user message that asks about one hypothesis on its own."""
    if cfg.hyp_only:
        return f"Sentence: {hyp}\n\n{EACH_HYP_ONLY}\nAnswer with Yes or No only."
    return f"Beginning: {ex.obs1}\nMiddle: {hyp}\nEnding: {ex.obs2}\n\n{EACH}\nAnswer with Yes or No only."


def messages_each(ex: Example, hyp: str, shots: list[Example], cfg: Config) -> list[dict]:
    """Each solved example is shown twice: with its plausible (Yes) and its implausible (No) hypothesis."""
    chat = [{"role": "system", "content": SYSTEM}]
    for n, shot in enumerate(shots):
        pairs = [(shot.hyps[shot.label], "Yes"), (shot.hyps[1 - shot.label], "No")]
        for h, verdict in pairs[::-1] if n % 2 else pairs:
            chat += [{"role": "user", "content": statement(shot, h, cfg)}, {"role": "assistant", "content": verdict}]
    return chat + [{"role": "user", "content": statement(ex, hyp, cfg)}]


def parse_answer(text: str) -> int:
    """Position named by the last 'Answer: 1|2' in generated text; -1 if there is none."""
    found = re.findall(r"Answer:\s*([12])", text)
    return int(found[-1]) - 1 if found else -1


def answer_ids(tok, answers=ANSWERS) -> list[int]:
    ids = [tok.encode(a, add_special_tokens=False) for a in answers]
    assert all(len(i) == 1 for i in ids), "each answer must be a single token"
    return [i[0] for i in ids]


def load_model(cfg: Config):
    tok = AutoTokenizer.from_pretrained(cfg.checkpoint, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quant = {8: BitsAndBytesConfig(load_in_8bit=True), 4: BitsAndBytesConfig(load_in_4bit=True)}.get(cfg.bits)
    model = AutoModelForCausalLM.from_pretrained(cfg.checkpoint, quantization_config=quant, dtype=torch.bfloat16,
                                                 device_map="auto")
    return model.eval(), tok


@torch.no_grad()
def score(model, tok, prompts: list[str], batch_size: int, answers=ANSWERS) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-token logits of the two answers [N, 2], and their share of the probability mass [N]."""
    ids, logits, mass = answer_ids(tok, answers), [], []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        last = model(**enc).logits[:, -1].float()  # left padding: the last position is the answer slot
        logits.append(last[:, ids].cpu())
        mass.append(last.softmax(-1)[:, ids].sum(-1).cpu())
    return torch.cat(logits), torch.cat(mass)


@torch.no_grad()
def generate(model, tok, prompts: list[str], batch_size: int, max_new_tokens: int) -> list[str]:
    """Greedy continuations of the prompts."""
    texts = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        texts += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return texts


def split_examples(split: str, shot_ids: list[int], limit: int = 0) -> list[Example]:
    data = load_split(split)
    if split == "train":  # fixed sample without the few-shot examples
        rest = [i for i in range(len(data)) if i not in set(shot_ids)]
        data = [data[i] for i in sorted(random.Random(0).sample(rest, TRAIN_SAMPLE))]
    return data[:limit or None]


def render(tok, chat: list[dict]) -> str:
    """The chat in the model's own markup, ready for the answer. Models with a thinking mode answer directly."""
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def hypothesis_scores(model, tok, data: list[Example], shots: list[Example], cfg: Config):
    """Scores [N, 2] of the hypotheses in the order shown, answer-token mass, one example prompt,
    and the scores of the first pass alone (both_orders only, else None)."""
    if cfg.mode == "each":  # Yes minus No, for each hypothesis alone
        prompts = [render(tok, messages_each(ex, h, shots, cfg)) for ex in data for h in ex.hyps]
        logits, mass = score(model, tok, prompts, cfg.batch_size, VERDICTS)
        scores = (logits[:, 0] - logits[:, 1]).view(len(data), 2)
        return (scores.flip(1) if cfg.swap else scores), mass, prompts[0], None
    prompts = [render(tok, messages(ex, shots, cfg)) for ex in data]
    scores, mass = score(model, tok, prompts, cfg.batch_size)
    once = None
    if cfg.both_orders:  # the same question with the hypotheses exchanged; average the log-probabilities
        other = replace(cfg, swap=not cfg.swap)
        flipped, _ = score(model, tok, [render(tok, messages(ex, shots, other)) for ex in data], cfg.batch_size)
        once, scores = scores, (scores.log_softmax(-1) + flipped.log_softmax(-1).flip(1)) / 2
    return scores, mass, prompts[0], once


def evaluate(cfg: Config, run=None) -> dict:
    """Accuracy and loss of one prompt variant on cfg.splits; saves per-example predictions."""
    assert not (cfg.cot and (cfg.shots or cfg.mode == "each" or cfg.both_orders)), "cot: zero-shot choice only"
    model, tok = load_model(cfg)
    train = load_split("train")
    shot_ids = pick_shots(train, cfg.shots, cfg.seed)
    shots = [train[i] for i in shot_ids]
    result = {}
    for split in cfg.splits.split(","):
        data = split_examples(split, shot_ids, cfg.limit)
        gold = torch.tensor([shown_label(ex, cfg) for ex in data])
        if cfg.cot:
            prompts = [render(tok, messages(ex, shots, cfg)) for ex in data]
            texts, example = generate(model, tok, prompts, cfg.batch_size, cfg.max_new_tokens), prompts[0]
            pred = torch.tensor([parse_answer(t) for t in texts])
            prob = torch.full((len(data),), math.nan)
            metrics = {"invalid": (pred < 0).float().mean().item()}  # unparsable answers count as wrong
        else:
            logits, mass, example, once = hypothesis_scores(model, tok, data, shots, cfg)
            pred, prob, texts = logits.argmax(-1), logits.softmax(-1)[:, 1], [""] * len(data)
            metrics = {"loss": F.cross_entropy(logits, gold).item(), "answer_mass": mass.mean().item()}
            if once is not None:  # what asking once would have given, at no extra cost
                texts = [f"once:{p:.4f}" for p in once.softmax(-1)[:, 1].tolist()]
                metrics |= {"acc_once": (once.argmax(-1) == gold).float().mean().item(),
                            "picks_first_once": (once.argmax(-1) == 0).float().mean().item()}
        metrics["acc"] = (pred == gold).float().mean().item()
        metrics["picks_first"] = (pred == 0).float().mean().item()  # position bias if far from 0.5
        result |= {f"{split}_eval/{k}": v for k, v in metrics.items()}
        save_predictions(PREDICTIONS / f"{cfg.run_name()}-{split}.csv", gold, prob, pred, texts, run)
        print(split, {k: round(v, 4) for k, v in metrics.items()}, flush=True)
    if "validation_eval/acc" in result:  # same summary keys as the trained models, for one ordering
        result |= {"val/acc": result["validation_eval/acc"], "val/loss": result.get("validation_eval/loss", math.nan)}
    if run:
        run.summary.update({**result, "prompt_example": example,
                            **{f"best/{k}": v for k, v in result.items() if k.startswith("val/")}})
    return {**result, "epoch": 0}


def save_predictions(path: Path, gold, prob, pred, texts, run=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "label", "prob_h2", "pred", "text"])
        for i, row in enumerate(zip(gold.tolist(), prob.tolist(), pred.tolist(), texts)):
            w.writerow([i, row[0], f"{row[1]:.4f}", row[2], row[3]])
    if run:
        run.save(str(path), policy="now")
